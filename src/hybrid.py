"""Hybrid retrieval: BM25 + dense, fused per query.

Both retrievers return their top --k items with scores. Two fusion rules are tried:
  rrf   : w / (rrf_k + rank_bm25) + (1 - w) / (rrf_k + rank_dense)
  score : w * minmax(bm25 score) + (1 - w) * minmax(dense score)   (per query, over its top-k)
w = 0 is dense only, w = 1 is BM25 only. The rule and w are chosen on the 2000 hold-out
(same split as train_biencoder.py, never used for training) and then applied to the test set.
BM25 here uses the cleaned texts of common.py (the frozen baseline in bm25.py uses raw texts).

Usage:
  python src/hybrid.py --model checkpoints/ft_inbatch/epoch3 --fp16              # tune on val + test CSV
  python src/hybrid.py --model facebook/contriever-msmarco --fp16 --no_test      # val table only
  python src/hybrid.py --debug                                                   # tiny CPU smoke test
  python src/hybrid.py --model <ckpt1> --model2 <ckpt2> --fp16   # BM25 + two bi-encoders (ensemble, lecture 6):
      score fusion, grid over w_bm25 and w2 (share of the second bi-encoder), chosen on val2000
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, "src")
from common import (set_review_budget, set_item_aug, DATA, SEED, item_text, load_json, query_text, recall_at_k,
                    setup_hf_cache, split_train, write_submission)
from utils import set_seed

setup_hf_cache()


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/contriever-msmarco")
    ap.add_argument("--model2", default=None, help="second bi-encoder for an ensemble")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--k", type=int, default=100, help="candidates per retriever")
    ap.add_argument("--rrf_k", type=float, default=60.0)
    ap.add_argument("--no_test", action="store_true", help="only tune/report on the hold-out")
    ap.add_argument("--out", default="outputs/hybrid_submission.csv")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--aug_file", default=None, help="llm_logs/item_aug.json: add GPT-4o mini item text")
    ap.add_argument("--review_budget", type=int, default=0,
                    help="cap the 5 joined reviews at ~N words, shared fairly (0 = off; 350 ~ 512 tokens)")
    return ap.parse_args()


def fuse(bI, bS, dI, dS, w, method, rrf_k, k_out=10):
    """Fuse two ranked lists per query; returns top-k_out item indices per query."""
    out = []
    for r in range(len(bI)):
        s = {}
        if method == "rrf":
            for rank, j in enumerate(bI[r], 1):
                s[j] = s.get(j, 0.0) + w / (rrf_k + rank)
            for rank, j in enumerate(dI[r], 1):
                s[j] = s.get(j, 0.0) + (1 - w) / (rrf_k + rank)
        else:
            for I, S, wt in ((bI[r], bS[r], w), (dI[r], dS[r], 1 - w)):
                lo, hi = float(S.min()), float(S.max())
                den = (hi - lo) or 1.0
                for j, v in zip(I, S):
                    s[j] = s.get(j, 0.0) + wt * (float(v) - lo) / den
        out.append(sorted(s, key=lambda j: (-s[j], j))[:k_out])
    return out


def ensemble(args):
    """BM25 + two bi-encoders, score fusion; w_bm25 and w2 chosen on val2000."""
    from retrieval import Retriever, fused
    catalog = load_json(f"{DATA}/catalog.json")
    train = load_json(f"{DATA}/train_gold.json")
    _, va = split_train(len(train))
    val = [train[i] for i in va]
    test = [] if args.no_test else load_json(f"{DATA}/test_queries.json")
    if args.debug:
        val, test = val[:100], test[:50]
        gold = {x["item_id"] for x in val}
        catalog = [it for it in catalog if it["item_id"] in gold] + \
                  [it for it in catalog if it["item_id"] not in gold][:500]
        args.max_len = min(args.max_len, 128)
    ids = [it["item_id"] for it in catalog]
    R = Retriever(catalog, [args.model, args.model2], args.max_len, args.fp16, args.batch)
    b, ds = R.lists([query_text(x) for x in val], args.k)
    gold = [x["item_id"] for x in val]
    results = []
    for w2 in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        line = []
        for wb in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
            I, _ = fused(b, ds, wb, w2, 10)
            r = recall_at_k([[ids[j] for j in row] for row in I], gold)
            results.append((r, wb, w2))
            line.append(f"{wb}:{r:.4f}")
        print(f"w2={w2:<5} (model2 share) by w_bm25  " + "  ".join(line), flush=True)
    best_r, wb, w2 = max(results)
    print(f"best: {best_r:.4f} at w_bm25={wb}, w2={w2} | model1+BM25 (w2=0) "
          f"{max(r for r, _, x in results if x == 0.0):.4f} | model2+BM25 (w2=1) "
          f"{max(r for r, _, x in results if x == 1.0):.4f}")
    row = {"method": "hybrid_ensemble", "model": args.model, "model2": args.model2, "w_bm25": wb, "w2": w2,
           "k": args.k, "review_budget": args.review_budget, "eval": f"val{len(val)}", "recall@10": round(best_r, 4)}
    print(json.dumps(row))
    if not args.debug:
        os.makedirs("results", exist_ok=True)
        with open("results/runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    if test:
        b, ds = R.lists([query_text(x) for x in test], args.k)
        I, _ = fused(b, ds, wb, w2, 10)
        out = args.out if not args.debug else os.path.splitext(args.out)[0] + "_debug.csv"
        write_submission(out, [x["query_id"] for x in test], [[ids[j] for j in row] for row in I], valid_ids=ids)
        print(f"saved {len(I)} rows -> {out}")


def main():
    args = get_args()
    set_review_budget(args.review_budget)
    set_item_aug(args.aug_file)
    set_seed(SEED)
    if args.model2:
        return ensemble(args)
    from bm25 import build_bm25, search_scores
    from dense import encode, item_embeddings, load_model, topk_idx

    catalog = load_json(f"{DATA}/catalog.json")
    train = load_json(f"{DATA}/train_gold.json")
    _, va = split_train(len(train))
    val = [train[i] for i in va]
    test = [] if args.no_test else load_json(f"{DATA}/test_queries.json")
    if args.debug:
        val, test = val[:100], test[:50]
        gold = {x["item_id"] for x in val}
        catalog = [it for it in catalog if it["item_id"] in gold] + \
                  [it for it in catalog if it["item_id"] not in gold][:500]
        args.max_len = min(args.max_len, 128)
    ids = [it["item_id"] for it in catalog]

    cv, DT = build_bm25([item_text(it) for it in catalog])
    model = load_model(args.model, args.max_len, args.fp16)
    E = item_embeddings(model, args, catalog)

    def retrieve(insts):
        qt = [query_text(x) for x in insts]
        bI, bS = search_scores(cv, DT, qt, args.k)
        dI, dS = topk_idx(encode(model, qt, args.batch), E, args.k)
        return bI, bS, dI, dS

    V = retrieve(val)
    gold = [x["item_id"] for x in val]
    pos = {iid: j for j, iid in enumerate(ids)}
    union = np.mean([pos.get(g, -1) in (set(b.tolist()) | set(d.tolist()))
                     for g, b, d in zip(gold, V[0], V[2])])
    print(f"hold-out {len(val)} | gold inside union of the two top-{args.k} lists: {union:.4f}")

    ws = [round(x, 1) for x in np.linspace(0, 1, 11)]
    results = []
    for method in ("rrf", "score"):
        line = []
        for w in ws:
            preds = [[ids[j] for j in row] for row in fuse(*V, w, method, args.rrf_k)]
            r = recall_at_k(preds, gold)
            results.append((r, method, w))
            line.append(f"{w}:{r:.4f}")
        print(f"{method:5s} (w = BM25 weight) " + "  ".join(line))
    best_r, best_m, best_w = max(results, key=lambda t: t[0])
    dense_only = results[0][0]
    bm25_only = results[len(ws) - 1][0]
    print(f"dense only {dense_only:.4f} | BM25(clean) only {bm25_only:.4f} | "
          f"best {best_m} w={best_w}: {best_r:.4f}")

    base = {"model": args.model, "max_len": args.max_len, "k": args.k,
            "eval": f"val{len(val)} " + ("(debug catalog)" if args.debug else "(full catalog)")}
    rows = [dict(base, method="bm25_clean", **{"recall@10": round(bm25_only, 4)}),
            dict(base, method="dense", **{"recall@10": round(dense_only, 4)}),
            dict(base, method=f"hybrid_{best_m}", w_bm25=best_w, **{"recall@10": round(best_r, 4)})]
    for row in rows:
        print(json.dumps(row))
    if not args.debug:
        os.makedirs("results", exist_ok=True)
        with open("results/runs.jsonl", "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    if test:
        T = retrieve(test)
        preds = [[ids[j] for j in row] for row in fuse(*T, best_w, best_m, args.rrf_k)]
        out = args.out if not args.debug else os.path.splitext(args.out)[0] + "_debug.csv"
        write_submission(out, [x["query_id"] for x in test], preds, valid_ids=ids)
        print(f"Saved {len(preds)} rows to {out} ({best_m}, w_bm25={best_w})")


if __name__ == "__main__":
    main()
