"""Query-item bipartite graph reranking (lecture 13: propagation over a graph).

Nodes: all val2000 + test queries and the catalog items. Edges: each query is linked to its top --k
hybrid candidates (BM25 + bi-encoder, same as hybrid.py), weighted by exp(cosine / T).
Propagation: alternate normalisation of the edge weights over each query's edges and over each
item's edges (Sinkhorn iterations; 1 iteration = dual softmax). An item that is a strong candidate
for many queries gets its weight split among them, while an item that fits one query best keeps it.
This uses the structure of the data (each product is described by one review set) and only model
scores of the given queries; no labels and no train-item information.

Final score per candidate = hybrid score + beta * log(propagated weight); T, iterations and beta are
chosen on val2000. The val and test queries are normalised together so val sees the test-size pool.

Usage:
  python src/graph_rerank.py --model checkpoints/ft_inbatch/epoch3 --fp16
  python src/graph_rerank.py --model <ckpt1> --model2 <ckpt2> --w2 0.5 --fp16   # ensemble candidates
  python src/graph_rerank.py --debug
"""
import argparse
import json
import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, "src")
from common import (set_review_budget, set_item_aug, DATA, SEED, load_json, query_text, recall_at_k,
                    setup_hf_cache, split_train, write_submission)
from utils import set_seed

setup_hf_cache()


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/ft_inbatch/epoch3")
    ap.add_argument("--model2", default=None, help="second bi-encoder (ensemble)")
    ap.add_argument("--w2", type=float, default=0.5, help="share of the second bi-encoder (from hybrid.py)")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--w_bm25", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--aug_file", default=None, help="llm_logs/item_aug.json: add GPT-4o mini item text")
    ap.add_argument("--review_budget", type=int, default=0)
    ap.add_argument("--out", default="outputs/graph_submission.csv")
    ap.add_argument("--pseudo_out", default=None,
                    help="write test pseudo-labels (top-1 item + confidence) for self-training (lecture 6)")
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args()


def propagate(rows, cols, cos, n_items, T, iters):
    """Sinkhorn-style alternate row/column normalisation of exp(cos/T) on the sparse bipartite graph."""
    n_q = rows.max() + 1
    w = np.exp((cos - cos.max()) / T).astype(np.float64)
    for _ in range(iters):
        W = sp.csr_matrix((w, (rows, cols)), shape=(n_q, n_items))
        w = w / np.asarray(W.sum(1)).ravel()[rows]          # query -> items
        W = sp.csr_matrix((w, (rows, cols)), shape=(n_q, n_items))
        w = w / np.asarray(W.sum(0)).ravel()[cols]          # item -> queries
    return np.log(w + 1e-30)


def main():
    args = get_args()
    set_review_budget(args.review_budget)
    set_item_aug(args.aug_file)
    set_seed(SEED)
    from retrieval import Retriever, candidate_cosine, fused

    catalog = load_json(f"{DATA}/catalog.json")
    train = load_json(f"{DATA}/train_gold.json")
    test = load_json(f"{DATA}/test_queries.json")
    _, va = split_train(len(train))
    val = [train[i] for i in va]
    if args.debug:
        val, test = val[:200], test[:800]
        gold = {x["item_id"] for x in val}
        catalog = [it for it in catalog if it["item_id"] in gold] + \
                  [it for it in catalog if it["item_id"] not in gold][:3000]
        args.max_len = min(args.max_len, 256)
    ids = [it["item_id"] for it in catalog]
    pool = val + test  # val first

    R = Retriever(catalog, [args.model] + ([args.model2] if args.model2 else []), args.max_len, args.fp16,
                  args.batch)
    b, ds = R.lists([query_text(x) for x in pool], args.k)
    I, H = fused(b, ds, args.w_bm25, args.w2, args.k)  # hybrid top-k and fused scores
    cos = candidate_cosine(I, ds, args.w2)            # graph edge weights

    nv = len(val)
    vgold = [x["item_id"] for x in val]
    base = recall_at_k([[ids[j] for j in r[:10]] for r in I[:nv]], vgold)
    print(f"pool {len(pool)} queries ({nv} val + {len(test)} test) | hybrid val Recall@10 {base:.4f}")

    rows = np.repeat(np.arange(len(pool)), I.shape[1])
    cols, c = I.ravel(), cos.ravel()
    results, best = [], (base, None)
    for T in (0.02, 0.05, 0.1):
        for iters in (1, 3, 10):
            G = propagate(rows, cols, c, len(ids), T, iters).reshape(I.shape)
            G = G - G.max(1, keepdims=True)
            for beta in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
                sc = H[:nv] + beta * G[:nv]
                order = np.argsort(-sc, 1, kind="stable")
                r = recall_at_k([[ids[j] for j in row[:10]] for row in np.take_along_axis(I[:nv], order, 1)], vgold)
                results.append((r, T, iters, beta))
                if r > best[0]:
                    best = (r, (T, iters, beta))
        print(f"T={T}: best so far {best[0]:.4f} {best[1]}", flush=True)
    results.sort(key=lambda t: -t[0])
    print("top settings (val Recall@10, T, iters, beta):", results[:5])
    print(f"best {best[0]:.4f} {best[1]} vs hybrid {base:.4f}")
    row = {"method": "graph_rerank", "model": args.model, "model2": args.model2, "w2": args.w2,
           "w_bm25": args.w_bm25, "k": args.k,
           "review_budget": args.review_budget, "eval": f"val{nv} (pool with test)", "hybrid": round(base, 4),
           "recall@10": round(best[0], 4), "setting": best[1]}
    print(json.dumps(row))
    if args.debug or best[1] is None:
        return
    os.makedirs("results", exist_ok=True)
    with open("results/runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    T, iters, beta = best[1]
    G = propagate(rows, cols, c, len(ids), T, iters).reshape(I.shape)
    G = G - G.max(1, keepdims=True)
    sc_all = H + beta * G
    order_all = np.argsort(-sc_all, 1, kind="stable")
    sc = sc_all[nv:]
    order = order_all[nv:]
    preds = [[ids[j] for j in row[:10]] for row in np.take_along_axis(I[nv:], order, 1)]
    if args.pseudo_out:
        # confidence = margin between the best and the second-best final score (lecture 6: keep confident ones)
        srt = np.take_along_axis(sc_all, order_all, 1)
        margin = srt[:, 0] - srt[:, 1]
        top1 = np.take_along_axis(I, order_all[:, :1], 1)[:, 0]
        vm, vc = margin[:nv], np.array([ids[j] == g for j, g in zip(top1[:nv], vgold)])
        print("pseudo-label precision on val (top-1 correct) by confidence quantile:")
        table = {}
        for q in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
            th = float(np.quantile(margin[nv:], q))     # threshold set on the TEST margins
            sel = vm >= th
            table[str(round(1 - q, 2))] = {"threshold": th, "val_precision": round(float(vc[sel].mean()), 4),
                                           "val_coverage": round(float(sel.mean()), 4)}
            print(f"  top {1 - q:.0%} of test by margin (>= {th:.4f}): val precision {vc[sel].mean():.4f} "
                  f"on {sel.mean():.1%} of val")
        out = {"setting": {"model": args.model, "T": T, "iters": iters, "beta": beta, "w_bm25": args.w_bm25,
                           "review_budget": args.review_budget},
               "val_table": table, "val_top1_acc": round(float(vc.mean()), 4),
               "test": {x["query_id"]: [ids[top1[nv + r]], float(margin[nv + r])] for r, x in enumerate(test)}}
        with open(args.pseudo_out, "w", encoding="utf-8") as f:
            json.dump(out, f)
        print(f"val top-1 accuracy {vc.mean():.4f}; pseudo-labels -> {args.pseudo_out}")
    write_submission(args.out, [x["query_id"] for x in test], preds, valid_ids=ids)
    print(f"saved {len(preds)} rows -> {args.out}")


if __name__ == "__main__":
    main()
