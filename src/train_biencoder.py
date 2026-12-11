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
from common import (DATA, SEED, item_text, load_json, query_text, recall_at_k,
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
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--debug", action="store_true", help="500 pairs, 2 steps, tiny catalog")
    return ap.parse_args()


def evaluate(model, texts, item_ids, queries, golds, args, device):
    """Recall@10 of the hold-out queries against the whole catalog."""
    t0 = time.time()
    model.eval()
    use_amp = device == "cuda"
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
        E = encode(model, texts, args.eval_batch, progress=False)
        Q = encode(model, queries, args.eval_batch, progress=False)
    if device == "cuda":
        torch.cuda.empty_cache()
    model.train()
    r = recall_at_k(topk(Q, E, item_ids), golds)
    print(f"eval: {len(item_ids)} items + {len(queries)} queries encoded in {time.time() - t0:.0f}s", flush=True)
    return r


def main():
    args = get_args()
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

    hn = load_json(args.hn_file)["negatives"] if args.hn_file else {}
    # (query text, gold item text, gold item id, hard negative ids) for the 18000 training queries
    pairs = [(query_text(train[i]), item_text(by_id[train[i]["item_id"]]), train[i]["item_id"],
              hn.get(train[i]["query_id"], [])) for i in tr_idx]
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

    steps_per_epoch = len(pairs) // args.batch
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * args.warmup), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_on and args.amp == "fp16")
    start_epoch, best, best_epoch = 0, -1.0, 0
    if state:
        opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        start_epoch, best, best_epoch = state["epoch"], state["best"], state["best_epoch"]

    def log(row):
        method = f"finetune_hardneg({os.path.basename(args.hn_file)})" if args.hn_file else "finetune_inbatch"
        row.update({"method": method, "model": args.model, "run": args.run, "lr": args.lr,
                    "batch": args.batch, "max_len": args.max_len, "eval": f"val{len(va_idx)} (full catalog)"})
        print(json.dumps(row))
        if not args.debug:
            os.makedirs("results", exist_ok=True)
            with open("results/runs.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    if start_epoch == 0:  # pretrained baseline on the same hold-out
        r0 = evaluate(model, eval_texts, eval_ids, val_q, val_gold, args, device)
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
        g = torch.Generator().manual_seed(SEED + ep)
        rng = np.random.RandomState(SEED + ep)  # which hard negative each query gets this epoch
        loader = DataLoader(pairs, batch_size=args.batch, shuffle=True, drop_last=True, generator=g,
                            collate_fn=lambda b: [list(col) for col in zip(*b)])
        t0, losses = time.time(), []
        for step, (q, d, gold_ids, neg_lists) in enumerate(loader, 1):
            doc_ids = list(gold_ids)
            docs = list(d)
            for negs in neg_lists:
                if negs:
                    nid = negs[rng.randint(len(negs))]
                    doc_ids.append(nid)
                    docs.append(item_text(by_id[nid]))
            if step == 1:  # cheap guard against training in eval mode (see model.train() above)
                assert model.training, "model is in eval mode at the start of an epoch"
            scores = embed(q) @ embed(docs).T * args.scale
            # a sampled negative can be another query's gold item: hide such duplicates of the gold
            dup = torch.tensor([[did == gid and c != r for c, did in enumerate(doc_ids)]
                                for r, gid in enumerate(gold_ids)], device=device)
            scores = scores.masked_fill(dup, float("-inf"))
            loss = F.cross_entropy(scores, labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
            if step % args.log_every == 0 or step == steps_per_epoch:
                print(f"epoch {ep} step {step}/{steps_per_epoch} loss {np.mean(losses[-args.log_every:]):.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if max_steps and step >= max_steps:
                break
        rec = evaluate(model, eval_texts, eval_ids, val_q, val_gold, args, device)
        if rec > best:
            best, best_epoch = rec, ep
        ep_dir = os.path.join(run_dir, f"epoch{ep}")
        model.save(ep_dir)
        torch.save({"epoch": ep, "last_model": ep_dir, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "best": best, "best_epoch": best_epoch}, state_path)
        log({"epoch": ep, "train_loss": round(float(np.mean(losses)), 4), "recall@10": round(rec, 4),
             "seconds": round(time.time() - t0)})

    print(f"best epoch {best_epoch} (val Recall@10 {best:.4f}); checkpoint: "
          f"{run_dir}/epoch{best_epoch}" + (" (epoch 0 = pretrained, nothing to save)" if best_epoch == 0 else ""))


if __name__ == "__main__":
    main()
