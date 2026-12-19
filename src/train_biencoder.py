"""Fine-tune the bi-encoder with in-batch negatives (MultipleNegativesRanking-style loss).

Pair = (5 reviews joined, gold item text). Other items in the batch are negatives.
With --hn_file (from mine_negatives.py) each query also gets one hard negative item per step
(randomly picked from its mined list, seeded); all 2*batch items are candidates for every query.
train_gold is split 18000 / 2000 (seed 42); the 2000 hold-out is evaluated against the
FULL 50k catalog every epoch (Recall@10). Epoch 0 = pretrained model on the same hold-out,
so the baseline and fine-tuned scores are directly comparable.

Usage:
  python src/train_biencoder.py --debug                      # tiny CPU smoke test
  python src/train_biencoder.py --epochs 3 --batch 64        # real run on GPU
  python src/train_biencoder.py --run ft_hn_bm25 --hn_file hardneg/bm25.json   # + hard negatives
  python src/train_biencoder.py --resume                     # continue from last epoch
  python src/train_biencoder.py --run ft_cat03 --cat_weight 0.3 --epochs 4   # + category multi-task
  python src/train_biencoder.py --run final --full --epochs 3                # all 20000 pairs, no hold-out
  python src/train_biencoder.py --run ft_gnn --gnn                           # + item graph GCN (PinSage-style)
--gnn (lectures 12-15, PinSage): item graph = same-store items + kNN items (built from the model's item
embeddings). Item representation = norm(f(item) + W . mean(cached embeddings of sampled neighbours)), W starts
at zero and is trained jointly with the encoder; the neighbour cache is re-encoded after every epoch.
W and the neighbour lists are saved as gnn.pt in every epoch folder; dense.item_embeddings applies them.
--full trains on all 20000 train_gold pairs (no val2000, no evaluation) with settings chosen on val2000
before; every epoch is saved and the last one is the final model.
With --cat_weight w > 0 (lecture 11: MtBERT / TaxoIndex, lecture 7: multi-task learning) a label-embedding
category head (P2c: logits = scale * norm(Proj(x)) . norm(E)^T, E initialised from the encoded category
names) is trained jointly: loss = retrieval loss + w * (CE(query category) + CE(gold item category)) / 2.
The head is only used for training; retrieval still uses the encoder embeddings.
Use the result:
  python src/dense.py --model checkpoints/<run>/epoch<N> --mode concat --fp16   # test CSV
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, "src")
from common import (pick_pseudo_top, set_review_budget, set_item_aug, join_reviews, review_texts, DATA, SEED, item_text, load_json, query_text, recall_at_k,
                    setup_hf_cache, split_train)
from dense import encode, topk
from utils import set_seed

setup_hf_cache()


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/contriever-msmarco")
    ap.add_argument("--run", default="ft_inbatch", help="checkpoints/<run>/")
    ap.add_argument("--out_dir", default="checkpoints")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64, help="also = number of in-batch candidates")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.06, help="warmup ratio")
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--scale", type=float, default=20.0, help="cosine scale (=1/temperature 0.05)")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16",
                    help="mixed precision for training (CUDA only)")
    ap.add_argument("--no_grad_ckpt", action="store_true", help="disable gradient checkpointing")
    ap.add_argument("--val_size", type=int, default=2000)
    ap.add_argument("--eval_batch", type=int, default=64)
    ap.add_argument("--log_every", type=int, default=100, help="print the loss every N steps")
    ap.add_argument("--hn_file", default=None, help="hard negatives json from mine_negatives.py")
    ap.add_argument("--cat_weight", type=float, default=0.0, help="category multi-task loss weight (0 = off)")
    ap.add_argument("--cat_lr", type=float, default=1e-3, help="learning rate of the category head")
    ap.add_argument("--cat_gradnorm", action="store_true",
                    help="lecture 7 GradNorm-style balancing: category weight = cat_weight * r_cat / r_retrieval "
                         "(r = current loss / initial loss), clipped to [0.01, --cat_max]")
    ap.add_argument("--cat_max", type=float, default=0.3)
    ap.add_argument("--cat_head", choices=["labelemb", "gcn"], default="labelemb",
                    help="category head: P2c label embedding, or P5b Label GCN over the taxonomy")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--full", action="store_true", help="train on all 20000 pairs, no hold-out evaluation")
    ap.add_argument("--q_aug", action="store_true",
                    help="query augmentation, re-drawn every epoch: half the queries = all 5 reviews in a random "
                         "order, half = a random subset of 2-4 reviews (lecture 6: same answer for perturbed input)")
    ap.add_argument("--cat_batch", type=int, default=0,
                    help="build batches from chunks of N same-category pairs (0 = random batches): in-batch negatives "
                         "then include other products of the same category (lectures 10-11)")
    ap.add_argument("--pseudo_file", default=None, help="graph_rerank.py --pseudo_out file (self-training, lecture 6)")
    ap.add_argument("--pseudo_top", type=float, default=0.4, help="use the most confident fraction of test queries")
    ap.add_argument("--pseudo_min_prec", type=float, default=0.0,
                    help="> 0: choose --pseudo_top as the largest fraction with this val top-1 precision")
    ap.add_argument("--gnn", action="store_true", help="item-graph GCN layer trained jointly (PinSage-style)")
    ap.add_argument("--gnn_knn", type=int, default=10)
    ap.add_argument("--gnn_store_k", type=int, default=5)
    ap.add_argument("--gnn_sample", type=int, default=5, help="neighbours sampled per item per step")
    ap.add_argument("--gnn_lr", type=float, default=1e-4)
    ap.add_argument("--aug_file", default=None, help="llm_logs/item_aug.json: add GPT-4o mini item text")
    ap.add_argument("--review_budget", type=int, default=0,
                    help="cap the 5 joined reviews at ~N words, shared fairly (0 = off; 350 ~ 512 tokens)")
    ap.add_argument("--debug", action="store_true", help="500 pairs, 2 steps, tiny catalog")
    return ap.parse_args()


class CategoryHead(torch.nn.Module):
    """P2c label-embedding classifier: scale * norm(Proj(x)) . norm(E')^T over the 500 leaf categories.
    With A (P5b): E' = E + GCN(E) over the taxonomy graph (leaves sharing a parent are linked)."""

    def __init__(self, label_emb, A=None):
        super().__init__()
        d = label_emb.shape[1]
        self.proj = torch.nn.Linear(d, d)
        self.E = torch.nn.Parameter(torch.tensor(label_emb, dtype=torch.float32))
        self.scale = torch.nn.Parameter(torch.tensor(10.0))
        self.A = A
        if A is not None:
            self.W1, self.W2 = torch.nn.Linear(d, d), torch.nn.Linear(d, d)
            torch.nn.init.zeros_(self.W2.weight); torch.nn.init.zeros_(self.W2.bias)

    def labels(self):
        if self.A is None:
            return self.E
        return self.E + self.W2(self.A @ F.relu(self.W1(self.A @ self.E)))

    def forward(self, x):
        return self.scale * F.normalize(self.proj(x), dim=-1) @ F.normalize(self.labels(), dim=-1).T


class ItemGNN(torch.nn.Module):
    """One GCN-style layer over a fixed item graph: z_i = norm(f(i) + W . mean_{j in N(i)} cache_j)."""

    def __init__(self, ids, nbrs, cache, d):
        super().__init__()
        self.ids, self.pos = ids, {i: n for n, i in enumerate(ids)}
        self.nbrs = nbrs                      # list of neighbour index arrays (into ids)
        self.cache = torch.tensor(cache)      # raw item embeddings of the current model (CPU)
        self.W = torch.nn.Linear(d, d, bias=False)
        torch.nn.init.zeros_(self.W.weight)

    def neighbour_mean(self, item_ids, rng, sample):
        out = []
        for i in item_ids:
            nb = self.nbrs[self.pos[i]]
            if len(nb) > sample:
                nb = nb[rng.choice(len(nb), sample, replace=False)]
            out.append(self.cache[nb].mean(0) if len(nb) else torch.zeros(self.cache.shape[1]))
        return torch.stack(out)

    def forward(self, f, item_ids, rng, sample):
        m = self.neighbour_mean(item_ids, rng, sample).to(f.device)
        return F.normalize(f + self.W(m), dim=-1)

    def apply_all(self, E, item_ids):
        """All neighbours (no sampling) for evaluation; E rows follow item_ids."""
        with torch.no_grad():
            M = torch.stack([self.cache[self.nbrs[self.pos[i]]].mean(0) if len(self.nbrs[self.pos[i]])
                             else torch.zeros(self.cache.shape[1]) for i in item_ids])
            Z = torch.tensor(E) + M @ self.W.weight.detach().cpu().T
        return F.normalize(Z, dim=-1).numpy()

    def save(self, path):
        torch.save({"W": self.W.weight.detach().cpu(), "ids": self.ids,
                    "nbrs": [n.tolist() for n in self.nbrs]}, path)


def build_item_graph(E, catalog, knn, store_k):
    """Neighbour lists: kNN by embedding + nearest same-store items (gnn_item.build_graph)."""
    from gnn_item import build_graph
    src, dst = build_graph(E, [it.get("store") for it in catalog], knn, store_k)
    src, dst = src.cpu().numpy(), dst.cpu().numpy()
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    bounds = np.searchsorted(src, np.arange(len(E) + 1))
    return [dst[bounds[i]:bounds[i + 1]] for i in range(len(E))]


def evaluate(model, texts, item_ids, queries, golds, args, device, head=None, val_cat=None, gnn=None):
    """Recall@10 of the hold-out queries against the whole catalog (+ query category acc if a head is given)."""
    t0 = time.time()
    model.eval()
    use_amp = device == "cuda"
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
        E = encode(model, texts, args.eval_batch, progress=False)
        Q = encode(model, queries, args.eval_batch, progress=False)
    if device == "cuda":
        torch.cuda.empty_cache()
    model.train()
    evaluate.E = E  # raw item embeddings (the GNN neighbour cache when the eval catalog is the full catalog)
    if gnn is not None:
        E = gnn.apply_all(E, item_ids)
    r = recall_at_k(topk(Q, E, item_ids), golds)
    print(f"eval: {len(item_ids)} items + {len(queries)} queries encoded in {time.time() - t0:.0f}s", flush=True)
    if head is not None:
        with torch.no_grad():
            pred = head(torch.tensor(Q, device=device)).argmax(1).cpu().numpy()
        evaluate.cat_acc = round(float((pred == np.array(val_cat)).mean()), 4)
    return r


def main():
    args = get_args()
    set_review_budget(args.review_budget)
    set_item_aug(args.aug_file)
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_on = device == "cuda" and args.amp != "none"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    max_steps = 0
    if args.debug:
        args.epochs, args.batch, args.max_len, args.val_size, max_steps = 2, 8, 128, 100, 2

    catalog = load_json(f"{DATA}/catalog.json")
    by_id = {it["item_id"]: it for it in catalog}
    train = load_json(f"{DATA}/train_gold.json")
    if args.debug:
        train = train[:500]
    tr_idx, va_idx = split_train(len(train), val_size=args.val_size)
    if args.full:  # final model: the hold-out joins the training data
        tr_idx, va_idx = sorted(tr_idx + va_idx), []

    hn = load_json(args.hn_file)["negatives"] if args.hn_file else {}
    paths = [l.strip() for l in open(f"{DATA}/category_taxonomy.txt", encoding="utf-8") if l.strip()]
    cid = {p: i for i, p in enumerate(paths)}
    # (query text, gold item text, gold item id, hard negative ids, category) for the 18000 training queries
    pairs = [(query_text(train[i]), item_text(by_id[train[i]["item_id"]]), train[i]["item_id"],
              hn.get(train[i]["query_id"], []), cid[train[i]["category_path"]]) for i in tr_idx]
    val_cat = [cid[train[i]["category_path"]] for i in va_idx]
    n_pseudo = 0
    if args.pseudo_file:  # self-training: confident test predictions join the training pairs (lecture 6, P2c)
        ps = load_json(args.pseudo_file)
        args.pseudo_top = pick_pseudo_top(ps, args.pseudo_top, args.pseudo_min_prec)
        th = ps["val_table"][str(round(args.pseudo_top, 2))]["threshold"] if str(round(args.pseudo_top, 2)) in \
            ps["val_table"] else np.quantile([m for _, m in ps["test"].values()], 1 - args.pseudo_top)
        tq = {x["query_id"]: x for x in load_json(f"{DATA}/test_queries.json")}
        for qid, (iid, m) in ps["test"].items():
            if m >= th and iid in by_id:
                pairs.append((query_text(tq[qid]), item_text(by_id[iid]), iid, [], -1))
                n_pseudo += 1
        print(f"pseudo-labels: +{n_pseudo} test pairs (top {args.pseudo_top:.0%} by margin, threshold {th:.4f}); "
              f"val precision at this level {ps['val_table'].get(str(round(args.pseudo_top, 2)), {}).get('val_precision')}")
    if args.hn_file:
        print(f"hard negatives: {args.hn_file} | queries with negatives "
              f"{sum(bool(p[3]) for p in pairs)}/{len(pairs)}")
    val_q = [query_text(train[i]) for i in va_idx]
    val_gold = [train[i]["item_id"] for i in va_idx]

    eval_catalog = catalog
    if args.debug:  # keep the gold items of the hold-out + 500 others
        gold = set(val_gold)
        eval_catalog = [it for it in catalog if it["item_id"] in gold]
        eval_catalog += [it for it in catalog if it["item_id"] not in gold][:500]
    eval_texts = [item_text(it) for it in eval_catalog]
    eval_ids = [it["item_id"] for it in eval_catalog]
    print(f"train pairs={len(pairs)} val={len(va_idx)} eval catalog={len(eval_ids)} device={device} "
          f"amp={args.amp if amp_on else 'none'} batch={args.batch} lr={args.lr} max_len={args.max_len}")

    run_dir = os.path.join(args.out_dir, args.run)
    os.makedirs(run_dir, exist_ok=True)
    state_path = os.path.join(run_dir, "state.pt")
    state = None
    if args.resume and os.path.exists(state_path):
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        print(f"resuming after epoch {state['epoch']} from {state['last_model']}")

    from sentence_transformers import SentenceTransformer
    from transformers import get_linear_schedule_with_warmup
    model = SentenceTransformer(state["last_model"] if state else args.model, device=device)
    model.max_seq_length = args.max_len
    if not args.no_grad_ckpt:
        model[0].auto_model.gradient_checkpointing_enable()
    model.train()

    head = None
    if args.cat_weight > 0:
        label_emb = model.encode([p.replace(" > ", ", ") for p in paths], batch_size=64,
                                 normalize_embeddings=True, convert_to_numpy=True)
        A_tax = None
        if args.cat_head == "gcn":  # P5b: normalized taxonomy adjacency (siblings + self loops)
            parent = [" > ".join(p.split(" > ")[:-1]) for p in paths]
            M = np.array([[1.0 if a == b else 0.0 for b in parent] for a in parent], dtype=np.float32)
            d = M.sum(1)
            A_tax = torch.tensor(M / np.sqrt(d)[:, None] / np.sqrt(d)[None, :], device=device)
        head = CategoryHead(label_emb, A_tax).to(device)
        if state and "head" in state:
            head.load_state_dict(state["head"])
        model.train()
        print(f"category multi-task: weight {args.cat_weight}{' (GradNorm-style, max ' + str(args.cat_max) + ')' if args.cat_gradnorm else ''}, "
              f"head {args.cat_head}, {len(paths)} categories, head lr {args.cat_lr}")
    gn = {"init": None, "ema": None, "w": args.cat_weight, "hist": []}  # GradNorm-style state (lecture 7 p34-37)

    gnn = None
    if args.gnn:
        full_ids = [it["item_id"] for it in catalog]
        t_g = time.time()
        with torch.no_grad():
            cache = encode(model, [item_text(it) for it in catalog], args.eval_batch, progress=False)
        nbrs = build_item_graph(cache, catalog, args.gnn_knn, args.gnn_store_k)
        gnn = ItemGNN(full_ids, nbrs, cache, cache.shape[1]).to(device)
        gnn.cache = gnn.cache.cpu()
        if state and "gnn_W" in state:
            gnn.W.weight.data.copy_(state["gnn_W"])
        model.train()
        print(f"item GNN: {len(full_ids)} items, mean degree {np.mean([len(n) for n in nbrs]):.1f}, "
              f"sample {args.gnn_sample}, built in {time.time() - t_g:.0f}s")

    steps_per_epoch = len(pairs) // args.batch
    total_steps = steps_per_epoch * args.epochs
    groups = [{"params": model.parameters(), "lr": args.lr}]
    if head is not None:
        groups.append({"params": head.parameters(), "lr": args.cat_lr})
    if gnn is not None:
        groups.append({"params": gnn.W.parameters(), "lr": args.gnn_lr})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * args.warmup), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_on and args.amp == "fp16")
    start_epoch, best, best_epoch = 0, -1.0, 0
    if state:
        opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        start_epoch, best, best_epoch = state["epoch"], state["best"], state["best_epoch"]

    def log(row):
        method = f"finetune_hardneg({os.path.basename(args.hn_file)})" if args.hn_file else "finetune_inbatch"
        if args.gnn:
            method += "+item_gnn"
        if args.q_aug:
            method += "+q_aug"
        if args.cat_batch:
            method += f"+cat_batch({args.cat_batch})"
        if args.pseudo_file:
            method += f"+pseudo({args.pseudo_top})"
        if args.cat_weight > 0:
            method += f"+category_mtl({args.cat_weight}{',gradnorm' if args.cat_gradnorm else ''},{args.cat_head})"
            if args.cat_gradnorm and gn["hist"]:
                row["cat_weight_mean"] = round(float(np.mean(gn["hist"][-steps_per_epoch:])), 4)
            if hasattr(evaluate, "cat_acc"):
                row["val_query_cat_acc"] = evaluate.cat_acc
        row.update({"method": method, "model": args.model, "run": args.run, "lr": args.lr,
                    "batch": args.batch, "max_len": args.max_len, "review_budget": args.review_budget,
                    "eval": "none (--full, 20000 pairs)" if args.full else f"val{len(va_idx)} (full catalog)"})
        print(json.dumps(row))
        if not args.debug:
            os.makedirs("results", exist_ok=True)
            with open("results/runs.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    if start_epoch == 0 and not args.full:  # pretrained baseline on the same hold-out
        r0 = evaluate(model, eval_texts, eval_ids, val_q, val_gold, args, device, head, val_cat, gnn)
        best, best_epoch = r0, 0
        log({"epoch": 0, "recall@10": round(r0, 4)})

    prep = getattr(model, "preprocess", None) or model.tokenize  # `tokenize` is deprecated in newer versions

    def embed(texts):
        feats = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in prep(texts).items()}
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_on):
            out = model(feats)["sentence_embedding"]
        return F.normalize(out.float(), dim=-1)

    labels = torch.arange(args.batch, device=device)
    for ep in range(start_epoch + 1, args.epochs + 1):
        # evaluate() and model.save() both leave the model in eval mode; in eval mode gradient
        # checkpointing and dropout are off, which ran out of GPU memory at the start of epoch 2.
        model.train()
        if args.q_aug:  # new query views for this epoch (val/test queries are never augmented)
            qr = np.random.RandomState(SEED + 1000 + ep)
            new = []
            for n, p in enumerate(pairs):
                if n >= len(tr_idx):  # pseudo-labeled test pairs: keep the full query
                    new.append(p)
                    continue
                revs = review_texts(train[tr_idx[n]])
                order = qr.permutation(len(revs))
                if qr.rand() >= 0.5 and len(revs) > 2:
                    order = order[:qr.randint(2, min(4, len(revs) - 1) + 1)]
                new.append((join_reviews([revs[o] for o in order]),) + tuple(p[1:]))
            pairs = new
        g = torch.Generator().manual_seed(SEED + ep)
        rng = np.random.RandomState(SEED + ep)  # which hard negative each query gets this epoch
        if args.cat_batch:  # chunks of same-category pairs, chunk order shuffled
            cr = np.random.RandomState(SEED + 2000 + ep)
            by_cat = {}
            for n, p in enumerate(pairs):
                by_cat.setdefault(p[4] if p[4] >= 0 else -1 - cr.randint(1000), []).append(n)  # pseudo: random groups
            chunks = []
            for members in by_cat.values():
                members = [members[k] for k in cr.permutation(len(members))]
                chunks += [members[k:k + args.cat_batch] for k in range(0, len(members), args.cat_batch)]
            order = [n for c in (chunks[k] for k in cr.permutation(len(chunks))) for n in c]
            loader = DataLoader([pairs[n] for n in order], batch_size=args.batch, shuffle=False, drop_last=True,
                                collate_fn=lambda b: [list(col) for col in zip(*b)])
        else:
            loader = DataLoader(pairs, batch_size=args.batch, shuffle=True, drop_last=True, generator=g,
                                collate_fn=lambda b: [list(col) for col in zip(*b)])
        t0, losses = time.time(), []
        for step, (q, d, gold_ids, neg_lists, cats) in enumerate(loader, 1):
            doc_ids = list(gold_ids)
            docs = list(d)
            for negs in neg_lists:
                if negs:
                    nid = negs[rng.randint(len(negs))]
                    doc_ids.append(nid)
                    docs.append(item_text(by_id[nid]))
            if step == 1:  # cheap guard against training in eval mode (see model.train() above)
                assert model.training, "model is in eval mode at the start of an epoch"
            qe, de = embed(q), embed(docs)
            if gnn is not None:  # gold + hard negative items get their graph neighbourhood
                de = gnn(de, doc_ids, rng, args.gnn_sample)
            scores = qe @ de.T * args.scale
            # a sampled negative can be another query's gold item: hide such duplicates of the gold
            dup = torch.tensor([[did == gid and c != r for c, did in enumerate(doc_ids)]
                                for r, gid in enumerate(gold_ids)], device=device)
            scores = scores.masked_fill(dup, float("-inf"))
            loss = F.cross_entropy(scores, labels)
            if head is not None:  # query and gold item share the gold category
                y = torch.tensor(cats, device=device)
                cat_loss = 0.5 * (F.cross_entropy(head(qe), y, ignore_index=-1) +
                                  F.cross_entropy(head(de[:len(gold_ids)]), y, ignore_index=-1))
                w_cat = args.cat_weight
                if args.cat_gradnorm:
                    cur = np.array([loss.item(), cat_loss.item()])
                    gn["ema"] = cur if gn["ema"] is None else 0.9 * gn["ema"] + 0.1 * cur
                    if gn["init"] is None and step >= 20:
                        gn["init"] = gn["ema"].copy()
                    if gn["init"] is not None:  # relative training rates r_i = L_i(t) / L_i(0)
                        r = gn["ema"] / gn["init"]
                        gn["w"] = float(np.clip(args.cat_weight * r[1] / max(r[0], 1e-6), 0.01, args.cat_max))
                    w_cat = gn["w"]
                    gn["hist"].append(w_cat)
                loss = loss + w_cat * cat_loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + (list(head.parameters()) if head else []), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
            if step % args.log_every == 0 or step == steps_per_epoch:
                print(f"epoch {ep} step {step}/{steps_per_epoch} loss {np.mean(losses[-args.log_every:]):.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if max_steps and step >= max_steps:
                break
        rec = evaluate(model, eval_texts, eval_ids, val_q, val_gold, args, device, head, val_cat, gnn) \
            if not args.full else float(ep)  # --full: no hold-out, the last epoch wins
        if rec > best:
            best, best_epoch = rec, ep
        ep_dir = os.path.join(run_dir, f"epoch{ep}")
        model.save(ep_dir)
        if gnn is not None:
            # refresh the neighbour cache with the new encoder (re-use the eval encoding when it is the full catalog)
            if not args.full and len(eval_ids) == len(catalog):
                gnn.cache = torch.tensor(evaluate.E)
            else:
                with torch.no_grad():
                    gnn.cache = torch.tensor(encode(model, [item_text(it) for it in catalog], args.eval_batch,
                                                    progress=False))
                model.train()
            gnn.save(os.path.join(ep_dir, "gnn.pt"))
        torch.save({"epoch": ep, "last_model": ep_dir, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "best": best, "best_epoch": best_epoch,
                    **({"head": head.state_dict()} if head is not None else {}),
                    **({"gnn_W": gnn.W.weight.detach().cpu()} if gnn is not None else {})}, state_path)
        log({"epoch": ep, "train_loss": round(float(np.mean(losses)), 4),
             "recall@10": None if args.full else round(rec, 4), "seconds": round(time.time() - t0)})

    if args.full:
        print(f"full-data training done; final checkpoint: {run_dir}/epoch{best_epoch}")
        return
    print(f"best epoch {best_epoch} (val Recall@10 {best:.4f}); checkpoint: "
          f"{run_dir}/epoch{best_epoch}" + (" (epoch 0 = pretrained, nothing to save)" if best_epoch == 0 else ""))


if __name__ == "__main__":
    main()
