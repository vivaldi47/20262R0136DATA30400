"""Case study helper (report Section 5): one success and one failure on the validation split.

Uses the trained bi-encoder (cached item embeddings, item GCN applied) to rank the catalog for the first
--n validation queries, picks a confident success (gold ranked first, large margin) and a failure whose
top-1 item has the gold's category, and rescored both with the trained cross-encoder. Prints the reviews,
the gold item and the top candidates. CPU is enough because the item embeddings are cached.

Usage:
  CUDA_VISIBLE_DEVICES="" python src/cases.py --model checkpoints/ft_18/epoch3 --ce checkpoints/ce_18 \
      --aug_file llm_logs/item_aug.json > cases.txt
"""
import argparse
import sys

import numpy as np

sys.path.insert(0, "src")
from common import (DATA, item_text, load_json, query_text, review_texts, set_item_aug, set_review_budget,
                    split_train)


def short(t, n=45):
    w = t.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/ft_18/epoch3")
    ap.add_argument("--ce", default="checkpoints/ce_18")
    ap.add_argument("--aug_file", default=None)
    ap.add_argument("--review_budget", type=int, default=350)
    ap.add_argument("--n", type=int, default=300, help="validation queries to search")
    ap.add_argument("--k", type=int, default=50)
    args = ap.parse_args()
    set_review_budget(args.review_budget)
    set_item_aug(args.aug_file)
    from dense import encode, item_embeddings, load_model
    catalog = load_json(f"{DATA}/catalog.json")
    train = load_json(f"{DATA}/train_gold.json")
    tr, va = split_train(len(train))
    cat_of = {x["item_id"]: x["category_path"] for x in train}
    ids = [it["item_id"] for it in catalog]
    pos = {i: n for n, i in enumerate(ids)}
    model = load_model(args.model, 512, True)
    E = item_embeddings(model, argparse.Namespace(model=args.model, max_len=512, fp16=True, batch=64), catalog)
    val = [train[i] for i in va[:args.n]]
    Q = encode(model, [query_text(x) for x in val], 32)
    S = Q @ E.T
    top = np.argsort(-S, axis=1)[:, :args.k]
    rank = [list(row).index(pos[x["item_id"]]) if pos[x["item_id"]] in row else 999 for row, x in zip(top, val)]
    margin = [S[r, row[0]] - S[r, row[1]] for r, row in enumerate(top)]
    print(f"bi-encoder Recall@10 on these {len(val)} val queries: {np.mean(np.array(rank) < 10):.3f}")
    succ = max((r for r in range(len(val)) if rank[r] == 0), key=lambda r: margin[r])
    fails = [r for r in range(len(val)) if rank[r] >= 10 and cat_of.get(ids[top[r][0]]) == val[r]["category_path"]]
    fail = fails[0] if fails else max(range(len(val)), key=lambda r: rank[r])

    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch
    tok = AutoTokenizer.from_pretrained(args.ce)
    ce = AutoModelForSequenceClassification.from_pretrained(args.ce, num_labels=1).eval()
    set_review_budget(200)
    for name, r in (("SUCCESS", succ), ("FAILURE", fail)):
        x = val[r]
        q = query_text(x)
        with torch.no_grad():
            enc = tok([q] * args.k, [item_text(catalog[j]) for j in top[r]], truncation="longest_first",
                      max_length=384, padding=True, return_tensors="pt")
            sc = ce(**enc).logits.squeeze(-1).numpy()
        order = np.argsort(-sc)
        g = pos[x["item_id"]]
        ce_rank = [top[r][o] for o in order].index(g) if g in top[r] else 999
        print(f"\n===== {name}: query {x['query_id']} | category: {x['category_path']}")
        print(f"gold rank: bi-encoder {rank[r] + 1}, cross-encoder {ce_rank + 1 if ce_rank < 999 else '>50'}")
        for i, t in enumerate(review_texts(x), 1):
            print(f"  review {i}: {short(t)}")
        print(f"  GOLD: {short(item_text(catalog[g]), 60)}")
        for k, o in enumerate(order[:3], 1):
            j = top[r][o]
            print(f"  CE top-{k}{' (gold)' if j == g else ''}: [{cat_of.get(ids[j], 'unknown category')}] "
                  f"{short(item_text(catalog[j]), 40)}")


if __name__ == "__main__":
    main()
