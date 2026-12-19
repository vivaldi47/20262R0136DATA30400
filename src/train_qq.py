"""Review <-> review encoder for the training-review neighbour channel (rerank.py --nb --nb_model).

rerank.py --nb also compares a query with the 20,000 training review sets, because reviews of the same
product tend to mention the same details. The bi-encoder was only trained for reviews <-> item text; this
script fine-tunes a copy of it for reviews <-> reviews.

Training pairs (re-drawn every epoch, lecture 6 input perturbation): the 5 reviews of a training query are
shuffled and split into 2 + 3 (or 3 + 2) reviews; the two halves of the same item are a positive pair and
the other halves in the batch are negatives (lecture 10 list-wise in-batch loss, both directions).
Batches are built from chunks of the same category (--cat_batch), so the negatives are close products.

Evaluation (val2000): query = reviews 1-3 of a val instance; corpus = reviews 4-5 of every val instance
+ the 18,000 training queries; Recall@10 of finding the own other half.

Usage:
  python src/train_qq.py --init checkpoints/ft_ssl/epoch3 --run qq --epochs 2
  python src/train_qq.py --debug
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
from common import (DATA, SEED, join_reviews, load_json, review_texts, set_review_budget, setup_hf_cache,
                    split_train)
from utils import set_seed

setup_hf_cache()
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="checkpoints/ft_ssl/epoch3", help="bi-encoder checkpoint to start from")
    ap.add_argument("--run", default="qq")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--review_budget", type=int, default=350)
    ap.add_argument("--cat_batch", type=int, default=16, help="same-category chunk size in a batch (0 = random)")
    ap.add_argument("--full", action="store_true", help="also train on the 2000 val instances (no evaluation)")
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args()


def halves(revs, rng):
    """Shuffle the reviews and split them into two non-empty parts (2 + 3 or 3 + 2 for 5 reviews)."""
    r = [revs[i] for i in rng.permutation(len(revs))]
    a = rng.choice([2, 3]) if len(r) >= 5 else max(1, len(r) // 2)
    return join_reviews(r[:a]), join_reviews(r[a:])


def batches(cats, batch, chunk, rng):
    """Index batches; with chunk > 0 every batch is made of chunks of the same category."""
    n = len(cats)
    if chunk <= 0:
        order = rng.permutation(n)
        return [order[s:s + batch] for s in range(0, n - batch + 1, batch)]
    by = {}
    for i in rng.permutation(n):
        by.setdefault(cats[i], []).append(i)
    chunks = [v[s:s + chunk] for v in by.values() for s in range(0, len(v), chunk)]
    rng.shuffle(chunks)
    out, cur = [], []
    for c in chunks:
        cur.extend(c)
        while len(cur) >= batch:
            out.append(cur[:batch]); cur = cur[batch:]
    return out


def encode(model, texts, bs=64):
    return model.encode(texts, batch_size=bs, convert_to_numpy=True, normalize_embeddings=True,
                        show_progress_bar=False).astype(np.float32)


def evaluate(model, train, tr, va):
    q = [join_reviews(review_texts(train[i])[:3]) for i in va]
    corpus = [join_reviews(review_texts(train[i])[3:]) for i in va] + \
             [join_reviews(review_texts(train[i])) for i in tr]
    model.eval()
    Q, C = encode(model, q), encode(model, corpus)
    hits = 0
    for s in range(0, len(Q), 500):
        top = np.argsort(-(Q[s:s + 500] @ C.T), axis=1)[:, :10]
        hits += sum(r in row for r, row in zip(range(s, s + len(top)), top))
    return hits / len(Q)


def main():
    args = get_args()
    set_seed(SEED)
    set_review_budget(args.review_budget)
    from sentence_transformers import SentenceTransformer
    train = load_json(f"{DATA}/train_gold.json")
    tr, va = split_train(len(train))
    if args.debug:
        tr, va, args.epochs, args.batch = tr[:200], va[:50], 1, 8
    fit = tr + va if args.full else tr
    model = SentenceTransformer(args.init, device=DEV)
    model.max_seq_length = args.max_len
    model[0].auto_model.gradient_checkpointing_enable()
    revs = [review_texts(train[i]) for i in fit]
    cats = [train[i]["category_path"] for i in fit]
    print(f"review<->review pairs from {len(fit)} training queries, init {args.init}, batch {args.batch}, "
          f"cat_batch {args.cat_batch}, budget {args.review_budget}")
    if not args.full:
        print(json.dumps({"epoch": 0, "val_recall@10_own_half": round(evaluate(model, train, tr, va), 4)}),
              flush=True)
    rng = np.random.RandomState(SEED)
    steps = sum(len(batches(cats, args.batch, args.cat_batch, np.random.RandomState(SEED + e)))
                for e in range(args.epochs))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    from transformers import get_linear_schedule_with_warmup
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    labels = torch.arange(args.batch, device=DEV)
    step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for b in batches(cats, args.batch, args.cat_batch, np.random.RandomState(SEED + ep - 1)):
            pairs = [halves(revs[i], rng) for i in b]
            prep = getattr(model, "preprocess", None) or model.tokenize  # `tokenize` is deprecated
            feats = [prep([p[k] for p in pairs]) for k in (0, 1)]
            feats = [{k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in f.items()} for f in feats]
            with torch.autocast(device_type=DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                a, c = [F.normalize(model(f)["sentence_embedding"].float(), dim=-1) for f in feats]
                sc = args.scale * a @ c.T
                loss = (F.cross_entropy(sc, labels[:len(b)]) + F.cross_entropy(sc.T, labels[:len(b)])) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            losses.append(loss.item()); step += 1
            if step % 100 == 0:
                print(f"epoch {ep} step {step}/{steps} loss {np.mean(losses[-100:]):.4f} ({time.time() - t0:.0f}s)",
                      flush=True)
        out = os.path.join("checkpoints", args.run, f"epoch{ep}")
        model.save(out)
        row = {"epoch": ep, "train_loss": round(float(np.mean(losses)), 4), "seconds": round(time.time() - t0),
               "init": args.init, "run": args.run}
        if not args.full:
            row["val_recall@10_own_half"] = round(evaluate(model, train, tr, va), 4)
        print(json.dumps(row), flush=True)
    print(f"saved -> checkpoints/{args.run}/epoch{args.epochs}")


if __name__ == "__main__":
    main()
