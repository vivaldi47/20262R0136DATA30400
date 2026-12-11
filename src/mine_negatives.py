"""Mine hard negatives for the 18000 training queries (the 2000 hold-out is never touched).

For each training query: retrieve the top --k items with BM25 (CPU) or a dense model (GPU),
drop the gold item, skip the first --skip candidates (often near-duplicate variants of the
gold product, i.e. likely false negatives), keep the next --n_neg item ids.

Usage:
  python src/mine_negatives.py --source bm25                                   # CPU, runs on a laptop
  python src/mine_negatives.py --source dense --fp16                           # pretrained contriever
  python src/mine_negatives.py --source dense --model checkpoints/ft_inbatch/epoch3 --fp16
Output: hardneg/<source>.json = {query_id: [item_id, ...]}, used by
  python src/train_biencoder.py --hn_file hardneg/<source>.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, "src")
from common import DATA, SEED, item_text, load_json, query_text, setup_hf_cache, split_train
from utils import set_seed

setup_hf_cache()


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["bm25", "dense"], required=True)
    ap.add_argument("--model", default="facebook/contriever-msmarco", help="dense only")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--k", type=int, default=100, help="candidates retrieved per query")
    ap.add_argument("--skip", type=int, default=3, help="drop this many top non-gold candidates")
    ap.add_argument("--n_neg", type=int, default=30, help="negatives kept per query")
    ap.add_argument("--out", default=None)
    ap.add_argument("--debug", action="store_true", help="same tiny split as train_biencoder --debug")
    return ap.parse_args()


def main():
    args = get_args()
    set_seed(SEED)
    catalog = load_json(f"{DATA}/catalog.json")
    train = load_json(f"{DATA}/train_gold.json")
    if args.debug:  # mirror train_biencoder.py --debug: train[:500], 100 held out
        train = train[:500]
    tr_idx, _ = split_train(len(train), val_size=100 if args.debug else 2000)
    queries = [train[i] for i in tr_idx]

    if args.debug and args.source == "dense":  # CPU: shrink the catalog
        gold = {x["item_id"] for x in queries}
        catalog = [it for it in catalog if it["item_id"] in gold] + \
                  [it for it in catalog if it["item_id"] not in gold][:500]
    ids = [it["item_id"] for it in catalog]
    qtexts = [query_text(x) for x in queries]

    if args.source == "bm25":
        from bm25 import build_bm25, search_scores
        cv, DT = build_bm25([item_text(it) for it in catalog])
        I, _ = search_scores(cv, DT, qtexts, args.k)
    else:
        from dense import encode, item_embeddings, load_model, topk_idx
        model = load_model(args.model, args.max_len, args.fp16)
        E = item_embeddings(model, args, catalog)
        I, _ = topk_idx(encode(model, qtexts, args.batch), E, args.k)

    out, gold_rank = {}, []
    for x, row in zip(queries, I):
        cand = [ids[j] for j in row]
        gold_rank.append(cand.index(x["item_id"]) + 1 if x["item_id"] in cand else 0)
        negs = [c for c in cand if c != x["item_id"]]
        out[x["query_id"]] = negs[args.skip:args.skip + args.n_neg]

    gr = np.array(gold_rank)
    print(f"{args.source}: {len(out)} training queries | gold in top10 {np.mean((gr > 0) & (gr <= 10)):.4f} "
          f"| gold in top{args.k} {np.mean(gr > 0):.4f} | negatives/query {np.mean([len(v) for v in out.values()]):.1f}")
    path = args.out or f"hardneg/{args.source}{'_debug' if args.debug else ''}.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"meta": {"source": args.source, "model": args.model if args.source == "dense" else None,
                            "k": args.k, "skip": args.skip, "n_neg": args.n_neg}, "negatives": out}, f)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
