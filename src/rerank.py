"""Multi-stage ranking (lecture 11, P4b): hybrid retrieval -> cross-encoder reranking.

Stage 1  candidates : BM25 + fine-tuned bi-encoder, per-query min-max score fusion (BM25 weight
                      --w_bm25, chosen on val2000 by hybrid.py), top --k_rerank items per query.
Stage 2  reranker   : cross-encoder (query = 5 reviews, document = item text) scores every candidate.
                      --train fine-tunes it first on the 18000 training queries with a list-wise
                      loss over groups {gold + --n_neg negatives sampled from the stage-1 top list}
                      (localized contrastive estimation, Gao et al. ECIR'21; lecture 10 list-wise).
Final score: z(cross-encoder) + alpha * z(hybrid), alpha chosen on val2000 (alpha = 0 -> CE only).

Usage:
  python src/rerank.py --fp16 --no_test                     # zero-shot cross-encoder, val only
  python src/rerank.py --fp16 --train                       # fine-tune, val table, test CSV
  python src/rerank.py --debug --train                      # small smoke test
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "src")
from common import (pick_pseudo_top, set_review_budget, set_item_aug, DATA, SEED, item_text, load_json, query_text, recall_at_k, setup_hf_cache,
                    split_train, write_submission)
from utils import set_seed

setup_hf_cache()
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default="checkpoints/ft_inbatch/epoch3")
    ap.add_argument("--ce", default="cross-encoder/ms-marco-electra-base")
    ap.add_argument("--retriever2", default=None, help="second bi-encoder (ensemble candidates)")
    ap.add_argument("--w2", type=float, default=0.5, help="share of the second bi-encoder (from hybrid.py)")
    ap.add_argument("--w_bm25", type=float, default=0.1)
    ap.add_argument("--k_ret", type=int, default=100, help="top-k of each retriever before fusion")
    ap.add_argument("--k_rerank", type=int, default=50, help="candidates scored by the cross-encoder")
    ap.add_argument("--max_len", type=int, default=384, help="cross-encoder input length (pair)")
    ap.add_argument("--ret_max_len", type=int, default=512)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--score_batch", type=int, default=128)
    ap.add_argument("--train", action="store_true", help="fine-tune the cross-encoder first")
    ap.add_argument("--n_neg", type=int, default=7)
    ap.add_argument("--q_per_step", type=int, default=4, help="queries per step (x (1+n_neg) pairs)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_train", type=int, default=0, help="use only this many training queries (0 = all)")
    ap.add_argument("--run", default="ce_electra")
    ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--ce_review_budget", type=int, default=200,
                    help="review word budget of the cross-encoder query (the pair must fit --max_len)")
    ap.add_argument("--cat_input", action="store_true",
                    help="prefix each item text with its PREDICTED category (lecture 11 p30; P2c classifier, "
                         "trained on the training items only, so val items never see their gold category)")
    ap.add_argument("--graph", action="store_true",
                    help="query-item graph propagation on the reranked scores (val+test pool), tuned on val")
    ap.add_argument("--pseudo_out", default=None,
                    help="write test pseudo-labels (top-1 item + margin of the final score) for self-training (lecture 6)")
    ap.add_argument("--pseudo_file", default=None,
                    help="--pseudo_out file: confident test queries join the cross-encoder training groups")
    ap.add_argument("--pseudo_top", type=float, default=0.2, help="most confident fraction of test queries to use")
    ap.add_argument("--pseudo_min_prec", type=float, default=0.0,
                    help="> 0: choose --pseudo_top as the largest fraction with this val top-1 precision")
    ap.add_argument("--nb", action="store_true",
                    help="train-review neighbour channel: a query also scores the gold item of each similar "
                         "TRAINING query (same product, other reviews); val simulates it by splitting reviews")
    ap.add_argument("--w_nb", type=float, default=-1.0, help="weight of the neighbour list (-1 = choose on val)")
    ap.add_argument("--nb_k", type=int, default=100, help="similar training queries per query")
    ap.add_argument("--nb_tau", type=float, default=-1.0,
                    help="neighbour score = clip((cos - tau) / (1 - tau), 0, 1), so a query with no close training "
                         "query gets no neighbour votes (-1 = choose with --w_nb on val)")
    ap.add_argument("--nb_frac", type=float, default=0.5,
                    help="share of val queries whose reviews 4-5 join the searchable review sets (0.5 = as many "
                         "queries with a matching review set as without, so the weights must serve both)")
    ap.add_argument("--nb_time", action="store_true",
                    help="neighbour score also rewards training queries written at a similar time: "
                         "cos + w_time * exp(-|median review time gap| / sigma days)")
    ap.add_argument("--w_time", type=float, default=-1.0, help="time weight (-1 = choose on val)")
    ap.add_argument("--nb_sigma", type=float, default=-1.0, help="time scale in days (-1 = choose on val)")
    ap.add_argument("--nb_model", default=None,
                    help="separate review<->review encoder for the neighbour channel (train_qq.py checkpoint)")
    ap.add_argument("--full_ce", action="store_true",
                    help="final run: train the cross-encoder on all 20000 training queries (val included); "
                         "use with fixed --alpha / --graph_setting / --w_nb / --nb_tau from an earlier run")
    ap.add_argument("--alpha", type=float, default=-1.0, help="fixed hybrid weight (-1 = choose on val)")
    ap.add_argument("--graph_setting", default="", help="fixed graph propagation 'T,iters,beta' (empty = choose on val)")
    ap.add_argument("--out", default="outputs/rerank_submission.csv")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--aug_file", default=None, help="llm_logs/item_aug.json: add GPT-4o mini item text")
    ap.add_argument("--review_budget", type=int, default=0,
                    help="cap the 5 joined reviews at ~N words, shared fairly (0 = off; 350 ~ 512 tokens)")
    return ap.parse_args()


# ---------------------------------------------------------------- stage 1: hybrid candidates
DAY_MS = 86400 * 1000.0


def med_time(reviews):
    """Median review timestamp (ms) of a list of reviews (0 if there is none)."""
    t = [r.get("timestamp", 0) for r in reviews if isinstance(r, dict) and r.get("timestamp")]
    return float(np.median(t)) if t else 0.0


def nb_lists(args, instances, Q, nb):
    """Neighbour channel: cosine of each query to the training queries (query encoder on both sides);
    every training query votes for its gold item. nb = (corpus query texts, their gold catalog positions, tag)."""
    from dense import encode
    texts, gold, tag, ctime = nb
    enc = stage1.R.dense[0][0]
    if args.nb_model:  # own review<->review encoder: queries and training queries both go through it
        if not hasattr(nb_lists, "M"):
            from dense import load_model
            nb_lists.M = load_model(args.nb_model, args.ret_max_len, args.fp16)
        enc = nb_lists.M
        Q = encode(enc, [query_text(x) for x in instances], stage1.R.batch, progress=False)
    if getattr(nb_lists, "tag", None) != tag:
        nb_lists.C = encode(enc, texts, stage1.R.batch, progress=False)
        nb_lists.tag = tag
    C, k = nb_lists.C, min(args.nb_k, len(texts))
    from common import topk_from_scores
    qtime = np.array([med_time(x["reviews"]) for x in instances])
    I, S, G = [], [], []
    for s in range(0, len(Q), 1000):
        i, v = topk_from_scores(Q[s:s + 1000] @ C.T, k)
        I.append(np.asarray(gold)[i]); S.append(v)
        G.append(np.abs(qtime[s:s + 1000, None] - np.asarray(ctime)[i]) / DAY_MS)  # time gap in days
    return np.vstack(I), np.vstack(S), np.vstack(G)


def stage1(args, catalog, instances, cache_name, exclude=None, nb=None):
    """Hybrid top-k_rerank candidates (BM25 + bi-encoder[s], retrieval.py), cached in emb/.
    exclude: boolean mask over the catalog of items that may not be candidates.
    nb: neighbour-channel corpus (see nb_lists); its list joins the fusion with weight args.w_nb."""
    if nb is not None:
        return stage1_nb(args, catalog, instances, cache_name, nb)
    r2 = f"_{args.retriever2.replace('/', '_')}_w2{args.w2}" if args.retriever2 else ""
    if exclude is not None:
        r2 += f"_ex{int(exclude.sum())}"
    path = os.path.join("emb", f"cands_{cache_name}_{args.retriever.replace('/', '_')}{r2}_w{args.w_bm25}_"
                               f"k{args.k_ret}_{args.k_rerank}_rb{args.review_budget}_aug{bool(args.aug_file)}_{len(catalog)}_{len(instances)}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["I"], z["S"]
    from retrieval import Retriever, fused
    t = time.time()
    if not hasattr(stage1, "R"):
        stage1.R = Retriever(catalog, [args.retriever] + ([args.retriever2] if args.retriever2 else []),
                             args.ret_max_len, args.fp16)
    b, ds = stage1.R.lists([query_text(x) for x in instances], args.k_ret, exclude)
    I, S = fused(b, ds, args.w_bm25, args.w2, args.k_rerank)
    os.makedirs("emb", exist_ok=True)
    np.savez(path, I=I, S=S)
    print(f"stage 1 ({cache_name}): {len(instances)} queries, top-{args.k_rerank} in {time.time() - t:.0f}s")
    return I, S


def stage1_nb(args, catalog, instances, cache_name, nb):
    """stage1 with the neighbour channel; the raw lists are cached so --w_nb can be tuned cheaply."""
    import hashlib
    from retrieval import Retriever, fuse
    h = hashlib.md5((nb[2] + "|t|" + str(args.nb_model) + "|" +
                     "\n".join(query_text(x) for x in instances[:50])).encode()).hexdigest()[:8]
    path = os.path.join("emb", f"raw_{cache_name}_{args.retriever.replace('/', '_')}_k{args.k_ret}_nb{args.nb_k}_"
                               f"rb{args.review_budget}_aug{bool(args.aug_file)}_{len(catalog)}_{len(instances)}_{h}.npz")
    if os.path.exists(path):
        z = dict(np.load(path))
    else:
        t = time.time()
        if not hasattr(stage1, "R"):
            stage1.R = Retriever(catalog, [args.retriever], args.ret_max_len, args.fp16)
        b, ds = stage1.R.lists([query_text(x) for x in instances], args.k_ret)
        nI, nS, nG = nb_lists(args, instances, ds[0][2], nb)
        z = {"bI": b[0], "bS": b[1], "dI": ds[0][0], "dS": ds[0][1], "nI": nI, "nS": nS, "nG": nG}
        os.makedirs("emb", exist_ok=True)
        np.savez(path, **z)
        print(f"stage 1 + neighbours ({cache_name}): {len(instances)} queries in {time.time() - t:.0f}s")
    lists = [(z["bI"], z["bS"], args.w_bm25), (z["dI"], z["dS"], 1 - args.w_bm25)]
    if args.w_nb > 0:
        # absolute cosine, gated: no per-query min-max, so weak neighbours (product not in train) add nothing
        sc = z["nS"]
        if args.nb_time and args.w_time > 0:  # same product -> reviews written around the same time
            sc = sc + args.w_time * np.exp(-z["nG"] / args.nb_sigma)
        g = np.clip((sc - args.nb_tau) / (1 - args.nb_tau), 0, 1)
        lists.append((z["nI"], g, args.w_nb, True))
    return fuse(lists, args.k_rerank)


# ---------------------------------------------------------------- stage 2: cross-encoder
def load_ce(name):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1).to(DEV)
    return tok, model


def ce_logits(tok, model, qs, ds, max_len):
    enc = tok(qs, ds, truncation="longest_first", max_length=max_len, padding=True, return_tensors="pt")
    enc = {k: v.to(DEV) for k, v in enc.items()}
    return model(**enc).logits.squeeze(-1).float()


def score_all(tok, model, qtexts, I, dtexts, args, cache=None):
    if cache:
        import hashlib
        name = args.run if args.train else os.path.basename(args.ce.rstrip('/'))  # fresh fine-tune != base model
        h = hashlib.md5((args.ce + "|" + name + "|" + "\n".join(qtexts[:50]) + "|" + str(I[:50].tolist()) + "|" +
                         dtexts[int(I[0, 0])][:200]).encode()).hexdigest()[:10]
        path = os.path.join("emb", f"ce_{cache}_{name}_L{args.max_len}_"
                                   f"{I.shape[0]}x{I.shape[1]}_{h}.npy")
        if os.path.exists(path):
            print(f"loaded cached cross-encoder scores {path}")
            return np.load(path)
        out = score_all(tok, model, qtexts, I, dtexts, args)
        os.makedirs("emb", exist_ok=True)
        np.save(path, out)
        return out
    model.eval()
    out = np.zeros(I.shape, dtype=np.float32)
    pairs = [(r, c) for r in range(I.shape[0]) for c in range(I.shape[1])]
    t = time.time()
    with torch.no_grad(), torch.autocast(device_type=DEV, dtype=torch.float16, enabled=args.fp16 and DEV == "cuda"):
        for s in range(0, len(pairs), args.score_batch):
            chunk = pairs[s:s + args.score_batch]
            lg = ce_logits(tok, model, [qtexts[r] for r, _ in chunk], [dtexts[I[r, c]] for r, c in chunk],
                           args.max_len)
            for (r, c), v in zip(chunk, lg.cpu().numpy()):
                out[r, c] = v
    print(f"scored {len(pairs)} pairs in {time.time() - t:.0f}s")
    return out


def train_ce(tok, model, qtexts, golds, I, dtexts, args):
    """List-wise (softmax) loss over {gold, n_neg sampled stage-1 negatives} per query (LCE)."""
    from transformers import get_linear_schedule_with_warmup
    rng = np.random.RandomState(SEED)
    groups = []
    for q, g, row in zip(range(len(qtexts)), golds, I):
        negs = [j for j in row if j != g]
        if len(negs) >= args.n_neg:
            groups.append((q, g, negs))
    steps = (len(groups) // args.q_per_step) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    model.gradient_checkpointing_enable()
    model.train()
    step, t0, losses = 0, time.time(), []
    for ep in range(args.epochs):
        order = rng.permutation(len(groups))
        for s in range(0, len(order) - args.q_per_step + 1, args.q_per_step):
            qs, ds = [], []
            for gi in order[s:s + args.q_per_step]:
                q, g, negs = groups[gi]
                pick = rng.choice(len(negs), args.n_neg, replace=False)
                for j in [g] + [negs[p] for p in pick]:  # gold first
                    qs.append(qtexts[q]); ds.append(dtexts[j])
            with torch.autocast(device_type=DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                lg = ce_logits(tok, model, qs, ds, args.max_len).view(args.q_per_step, 1 + args.n_neg)
            loss = F.cross_entropy(lg, torch.zeros(args.q_per_step, dtype=torch.long, device=DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            losses.append(loss.item()); step += 1
            if step % 200 == 0 or step == steps:
                print(f"ce train step {step}/{steps} loss {np.mean(losses[-200:]):.4f} ({time.time() - t0:.0f}s)",
                      flush=True)
            if args.debug and step >= 3:
                break
    model.eval()
    return round(float(np.mean(losses)), 4), round(time.time() - t0)


def zscore(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)


def final_rank(I, ce, hyb, alpha):
    sc = zscore(ce) + alpha * zscore(hyb)
    order = np.argsort(-sc, axis=1, kind="stable")
    return np.take_along_axis(I, order, 1)


def ce_queries(insts, budget):
    """Cross-encoder query texts with their own review budget (restores the retrieval budget afterwards)."""
    import common
    prev = common.REVIEW_BUDGET
    set_review_budget(budget)
    q = [query_text(x) for x in insts]
    set_review_budget(prev)
    return q


def predicted_categories(args, catalog, train, tr, va, pos):
    """Category path of every item from a P2c label-embedding classifier on the retriever's item embeddings.
    Trained on the gold items of the training queries; model selection on the val items' categories."""
    from category import train_clf, predict
    from retrieval import Retriever
    if not hasattr(stage1, "R"):
        stage1.R = Retriever(catalog, [args.retriever] + ([args.retriever2] if args.retriever2 else []),
                             args.ret_max_len, args.fp16)
    model, E = stage1.R.dense[0]
    paths = [l.strip() for l in open(f"{DATA}/category_taxonomy.txt", encoding="utf-8") if l.strip()]
    cid = {p: i for i, p in enumerate(paths)}
    L = model.encode([p.replace(" > ", ", ") for p in paths], batch_size=64, normalize_embeddings=True,
                     convert_to_numpy=True).astype(np.float32)
    E = np.asarray(E, dtype=np.float32)  # fp16 cache -> float32 for the classifier
    lab = np.array([pos[train[i]["item_id"]] for i in tr]); y = np.array([cid[train[i]["category_path"]] for i in tr])
    vit = np.array([pos[train[i]["item_id"]] for i in va]); vy = np.array([cid[train[i]["category_path"]] for i in va])
    a = argparse.Namespace(clf_epochs=60 if not args.debug else 3, clf_lr=1e-3)
    m = train_clf("labelemb", E[lab], y, E[vit], vy, len(paths), L, None, a, "item category (for cross-encoder input)")
    return [paths[k] for k in predict(m, E).argmax(1)]


def main():
    args = get_args()
    set_review_budget(args.review_budget)
    set_item_aug(args.aug_file)
    set_seed(SEED)
    catalog = load_json(f"{DATA}/catalog.json")
    train = load_json(f"{DATA}/train_gold.json")
    tr, va = split_train(len(train))
    if args.debug:
        tr, va, args.no_test, args.k_rerank = tr[:40], va[:30], True, 10
        gold = {train[i]["item_id"] for i in tr + va}
        catalog = [it for it in catalog if it["item_id"] in gold] + \
                  [it for it in catalog if it["item_id"] not in gold][:500]
    if args.max_train:
        tr = tr[:args.max_train]
    ids = [it["item_id"] for it in catalog]
    pos = {i: n for n, i in enumerate(ids)}
    dtexts = [item_text(it) for it in catalog]

    val = [train[i] for i in va]
    nb_val = nb_test = None
    if args.nb:
        # Tuning the channel on val: every val query searches with its reviews 1-3, and for --nb_frac of them
        # reviews 4-5 are added to the searchable review sets as a set of the same item. The chosen weights must
        # help the queries that find their own reviews without disturbing the ones that do not.
        rng = np.random.RandomState(SEED)
        val = [dict(x, reviews=x["reviews"][:3]) for x in val]
        sim = rng.rand(len(va)) < args.nb_frac
        vt = [query_text(train[i]) for i in tr] + [query_text(dict(train[i], reviews=train[i]["reviews"][3:]))
                                                   for i, m in zip(va, sim) if m]
        vg = [pos[train[i]["item_id"]] for i in tr] + [pos[train[i]["item_id"]] for i, m in zip(va, sim) if m]
        vtime = [med_time(train[i]["reviews"]) for i in tr] + [med_time(train[i]["reviews"][3:])
                                                            for i, m in zip(va, sim) if m]
        nb_val = (vt, vg, f"val{args.nb_frac}", vtime)
        known = [x for x in train if x["item_id"] in pos]  # all of them except in --debug (small catalog)
        nb_test = ([query_text(x) for x in known], [pos[x["item_id"]] for x in known], "test",
                   [med_time(x["reviews"]) for x in known])
        print(f"neighbour channel: val keeps reviews 1-3, {sim.sum()} val queries get a simulated training query; "
              f"test searches all {len(train)} training queries")
        if args.w_nb < 0 or args.nb_tau < 0 or (args.nb_time and (args.w_time < 0 or args.nb_sigma < 0)):
            vg_ids = [x["item_id"] for x in val]
            simq = np.array(sim)
            grid = []
            if args.nb_time:
                taus = (0.5, 0.55, 0.6, 0.65, 0.7, 0.8) if args.nb_tau < 0 else (args.nb_tau,)
                ws = (0.5, 1.0, 1.5, 2.0, 3.0) if args.w_nb < 0 else (args.w_nb,)
                tgrid = [(0.0, 180.0)] + [(wt, sg) for wt in ((0.05, 0.1, 0.2, 0.3) if args.w_time < 0 else
                                                             (args.w_time,))
                                          for sg in ((90.0, 180.0, 365.0) if args.nb_sigma < 0 else (args.nb_sigma,))]
            else:
                taus = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9) if args.nb_tau < 0 else (args.nb_tau,)
                ws = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0) if args.w_nb < 0 else (args.w_nb,)
                tgrid = [(0.0, 180.0)]
            args.w_nb, args.nb_tau, args.w_time, args.nb_sigma = 0.0, 0.5, 0.0, 180.0
            I_, _ = stage1(args, catalog, val, "val_nb", None, nb_val)
            hit = lambda I_: np.array([g in [ids[j] for j in row[:10]] for g, row in zip(vg_ids, I_)])
            h0 = hit(I_)
            print(f"  no neighbours: val Recall@10 {h0.mean():.4f} (with a simulated match {h0[simq].mean():.4f}, "
                  f"without {h0[~simq].mean():.4f})")
            grid.append((h0.mean(), 0.0, 0.5, 0.0, 180.0))
            for wt, sg in tgrid:
                for tau in taus:
                    for w in ws:
                        args.w_nb, args.nb_tau, args.w_time, args.nb_sigma = w, tau, wt, sg
                        I_, _ = stage1(args, catalog, val, "val_nb", None, nb_val)
                        h = hit(I_)
                        grid.append((h.mean(), w, tau, wt, sg))
                        print(f"  w_time {wt} sigma {sg:.0f} tau {tau} w_nb {w}: val Recall@10 {h.mean():.4f} "
                              f"(with match {h[simq].mean():.4f}, without {h[~simq].mean():.4f})")
            best = max(grid)
            args.w_nb, args.nb_tau, args.w_time, args.nb_sigma = best[1:]
            print(f"chosen w_nb {args.w_nb}, tau {args.nb_tau}, w_time {args.w_time}, sigma {args.nb_sigma}: "
                  f"val Recall@10 {best[0]:.4f}")
    ex_val = ex_test = None
    vI, vS = stage1(args, catalog, val, "val_nb" if args.nb else "val" + ("_debug" if args.debug else ""),
                    ex_val, nb_val)
    vgold = [x["item_id"] for x in val]
    in_k = np.mean([pos[g] in set(r) for g, r in zip(vgold, vI)])
    base = recall_at_k([[ids[j] for j in r[:10]] for r in vI], vgold)
    print(f"stage 1 hybrid val Recall@10 {base:.4f} | gold in top-{args.k_rerank} {in_k:.4f}")

    if args.cat_input:
        cats = predicted_categories(args, catalog, train, tr, va, pos)
        dtexts = [f"Category: {c.replace(' > ', ', ')}. {t}" for c, t in zip(cats, dtexts)]
    tok, ce = load_ce(args.ce)
    train_info = {}
    if args.train:
        trn = [train[i] for i in (tr + va if args.full_ce else tr)]
        tI, _ = stage1(args, catalog, trn, "train" + ("_debug" if args.debug else ""))
        cq, cg = ce_queries(trn, args.ce_review_budget), [pos[x["item_id"]] for x in trn]
        n_pseudo = 0
        if args.pseudo_file:  # self-training (lecture 6): confident test predictions as extra training groups
            ps = load_json(args.pseudo_file)
            args.pseudo_top = pick_pseudo_top(ps, args.pseudo_top, args.pseudo_min_prec)
            key = str(round(args.pseudo_top, 2))
            th = ps["val_table"][key]["threshold"] if key in ps["val_table"] else \
                np.quantile([m for _, m in ps["test"].values()], 1 - args.pseudo_top)
            test_all = load_json(f"{DATA}/test_queries.json")
            PI, _ = stage1(args, catalog, test_all, "test", ex_test, nb_test)
            sel = [r for r, x in enumerate(test_all)
                   if x["query_id"] in ps["test"] and ps["test"][x["query_id"]][1] >= th
                   and ps["test"][x["query_id"]][0] in pos]
            cq += ce_queries([test_all[r] for r in sel], args.ce_review_budget)
            cg += [pos[ps["test"][test_all[r]["query_id"]][0]] for r in sel]
            tI = np.vstack([tI, PI[sel]])
            n_pseudo = len(sel)
            print(f"pseudo-labels: +{n_pseudo} test queries (top {args.pseudo_top:.0%} by margin, threshold {th:.4f}); "
                  f"val precision at this level {ps['val_table'].get(key, {}).get('val_precision')}")
        loss, secs = train_ce(tok, ce, cq, cg, tI, dtexts, args)
        train_info = {"train_loss": loss, "train_seconds": secs, "n_neg": args.n_neg, "lr": args.lr,
                      "epochs": args.epochs, "train_queries": len(trn), "pseudo_queries": n_pseudo,
                      "pseudo_file": args.pseudo_file, "pseudo_top": args.pseudo_top if args.pseudo_file else None}
        if not args.debug:
            out_dir = os.path.join("checkpoints", args.run)
            ce.save_pretrained(out_dir); tok.save_pretrained(out_dir)
            print(f"saved cross-encoder -> {out_dir}")

    vq = ce_queries(val, args.ce_review_budget)
    vce = score_all(tok, ce, vq, vI, dtexts, args, cache=None if args.debug else "val")
    table = []
    for alpha in [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]:
        r = recall_at_k([[ids[j] for j in row[:10]] for row in final_rank(vI, vce, vS, alpha)], vgold)
        table.append((alpha, r))
    print("val Recall@10 by alpha (0 = cross-encoder only): " + "  ".join(f"{a}:{r:.4f}" for a, r in table))
    best_alpha, best_r = max(table, key=lambda t: t[1])
    if args.alpha >= 0:  # fixed (final run: val is part of the training data)
        best_alpha = args.alpha
        best_r = recall_at_k([[ids[j] for j in row[:10]] for row in final_rank(vI, vce, vS, best_alpha)], vgold)
    print(f"best alpha {best_alpha}: {best_r:.4f} vs hybrid {base:.4f}")
    graph_info, test_scores = {}, None
    if args.graph and not args.no_test:  # needs the test queries in the pool
        from graph_rerank import propagate
        test = load_json(f"{DATA}/test_queries.json")
        TI, TS = stage1(args, catalog, test, "test", ex_test, nb_test)
        tce = score_all(tok, ce, ce_queries(test, args.ce_review_budget), TI, dtexts, args, cache="test")
        test_scores = (test, TI, TS, tce)
        I_all = np.vstack([vI, TI])
        S_all = np.vstack([zscore(vce) + best_alpha * zscore(vS), zscore(tce) + best_alpha * zscore(TS)])
        rows = np.repeat(np.arange(len(I_all)), I_all.shape[1])
        nv = len(val)
        gbest = (best_r, None)
        fixed = tuple(float(x) for x in args.graph_setting.split(",")) if args.graph_setting else None
        Ts = (fixed[0],) if fixed else (0.5, 1.0, 2.0, 4.0)
        Its = (int(fixed[1]),) if fixed else (1, 3)
        Bs = (fixed[2],) if fixed else (0.05, 0.1, 0.2, 0.5, 1.0)
        if fixed:
            gbest = (-1.0, None)
        for T in Ts:
            for iters in Its:
                G = propagate(rows, I_all.ravel(), S_all.ravel(), len(ids), T, iters).reshape(I_all.shape)
                G = G - G.max(1, keepdims=True)
                for beta in Bs:
                    sc = S_all[:nv] + beta * G[:nv]
                    order = np.argsort(-sc, 1, kind="stable")
                    r = recall_at_k([[ids[j] for j in row[:10]] for row in np.take_along_axis(vI, order, 1)], vgold)
                    if r > gbest[0]:
                        gbest = (r, (T, iters, beta))
        print(f"graph propagation after reranking: best {gbest[0]:.4f} {gbest[1]} vs rerank {best_r:.4f}")
        graph_info = {"graph_recall@10": round(gbest[0], 4), "graph_setting": gbest[1]}
    row = {"method": "rerank_" + ("finetuned" if args.train else "zeroshot"), "ce": args.ce,
           "retriever": args.retriever, "retriever2": args.retriever2, "w2": args.w2, "w_bm25": args.w_bm25, "k_rerank": args.k_rerank, "max_len": args.max_len,
           "eval": f"val{len(val)}", "hybrid": round(base, 4), "gold_in_k": round(float(in_k), 4),
           "ce_only": round(table[0][1], 4), "alpha": best_alpha, "recall@10": round(best_r, 4), **train_info,
           "review_budget": args.review_budget, "ce_review_budget": args.ce_review_budget,
           "cat_input": args.cat_input, "aug_file": args.aug_file,
           "nb": args.nb, "w_nb": args.w_nb if args.nb else None, "nb_tau": args.nb_tau if args.nb else None,
           "nb_model": args.nb_model, "full_ce": args.full_ce, "nb_k": args.nb_k if args.nb else None,
           "w_time": args.w_time if args.nb_time else None, "nb_sigma": args.nb_sigma if args.nb_time else None,
           **graph_info}
    print(json.dumps(row))
    if not args.debug:
        os.makedirs("results", exist_ok=True)
        with open("results/runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    if args.no_test:
        return

    if test_scores is None:
        test = load_json(f"{DATA}/test_queries.json")
        TI, TS = stage1(args, catalog, test, "test", ex_test, nb_test)
        tce = score_all(tok, ce, ce_queries(test, args.ce_review_budget), TI, dtexts, args, cache="test")
    else:
        test, TI, TS, tce = test_scores
    if graph_info.get("graph_setting"):
        T, iters, beta = graph_info["graph_setting"]
        nv = len(val)
        G = propagate(rows, I_all.ravel(), S_all.ravel(), len(ids), T, iters).reshape(I_all.shape)
        G = G - G.max(1, keepdims=True)
        sc = S_all[nv:] + beta * G[nv:]
        order = np.argsort(-sc, 1, kind="stable")
        preds = [[ids[j] for j in row[:10]] for row in np.take_along_axis(TI, order, 1)]
        sc_all = S_all + beta * G
    else:
        preds = [[ids[j] for j in row[:10]] for row in final_rank(TI, tce, TS, best_alpha)]
        sc_all = np.vstack([zscore(vce) + best_alpha * zscore(vS), zscore(tce) + best_alpha * zscore(TS)])
    if args.pseudo_out:
        # confidence = margin between the best and the second-best final score (lecture 6: keep confident ones)
        nv = len(val)
        I_cat = np.vstack([vI, TI])
        order_all = np.argsort(-sc_all, 1, kind="stable")
        srt = np.take_along_axis(sc_all, order_all, 1)
        margin = srt[:, 0] - srt[:, 1]
        top1 = np.take_along_axis(I_cat, order_all[:, :1], 1)[:, 0]
        vm, vc = margin[:nv], np.array([ids[j] == g for j, g in zip(top1[:nv], vgold)])
        print("pseudo-label precision on val (top-1 correct) by confidence quantile:")
        table = {}
        for q in (0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
            th = float(np.quantile(margin[nv:], q))  # threshold set on the TEST margins
            sel = vm >= th
            table[str(round(1 - q, 2))] = {"threshold": th, "val_precision": round(float(vc[sel].mean()), 4),
                                           "val_coverage": round(float(sel.mean()), 4)}
            print(f"  top {1 - q:.0%} of test by margin (>= {th:.4f}): val precision {vc[sel].mean():.4f} "
                  f"on {sel.mean():.1%} of val")
        out = {"setting": {"ce": args.ce, "retriever": args.retriever, "alpha": best_alpha,
                           "graph": graph_info.get("graph_setting"), "review_budget": args.review_budget},
               "val_table": table, "val_top1_acc": round(float(vc.mean()), 4),
               "test": {x["query_id"]: [ids[top1[nv + r]], float(margin[nv + r])] for r, x in enumerate(test)}}
        with open(args.pseudo_out, "w", encoding="utf-8") as f:
            json.dump(out, f)
        print(f"val top-1 accuracy {vc.mean():.4f}; pseudo-labels -> {args.pseudo_out}")
    write_submission(args.out, [x["query_id"] for x in test], preds, valid_ids=ids)
    print(f"saved {len(preds)} rows -> {args.out} (alpha={best_alpha})")


if __name__ == "__main__":
    main()
