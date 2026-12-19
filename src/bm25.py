"""BM25 baseline: 5 reviews -> one query, matched against catalog metadata (no training).

Texts are the same as for the dense models (common.py): only the review bodies, with
[[VIDEOID:..]] markers and html tags removed; item = title + store + features + description.

Usage:
  python src/bm25.py --eval     # Recall@10 on the 2000 hold-out (val2000)
  python src/bm25.py            # write test submission CSV
"""
import argparse
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, "src")
from common import (set_item_aug, DATA, SEED, TOP_K, item_text, load_json, query_text, recall_at_k,
                    split_train, topk_from_scores, write_submission)
from utils import set_seed

K1, B = 1.5, 0.75


def build_bm25(docs):
    cv = CountVectorizer(lowercase=True, stop_words="english",
                         token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b", dtype=np.float32)
    tf = cv.fit_transform(docs).tocsr()
    n = tf.shape[0]
    df = np.bincount(tf.indices, minlength=tf.shape[1])
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
    dl = np.asarray(tf.sum(axis=1)).ravel()
    avgdl = dl.mean()
    tf = tf.tocoo()
    denom = tf.data + K1 * (1 - B + B * dl[tf.row] / avgdl)
    w = tf.data * (K1 + 1) / denom * idf[tf.col]
    D = sp.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape)
    return cv, D.T.tocsr()  # (terms x docs)


def search_scores(cv, DT, queries, k, bs=500):
    """Top-k doc indices and BM25 scores per query, best first."""
    I, S = [], []
    for s in range(0, len(queries), bs):
        Q = cv.transform(queries[s:s + bs])
        Q.data = np.ones_like(Q.data)  # binary query terms
        i, sc = topk_from_scores((Q @ DT).toarray(), k)
        I.append(i); S.append(sc)
    return np.vstack(I), np.vstack(S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true", help="Recall@10 on the 2000 hold-out")
    ap.add_argument("--out", default="outputs/bm25_submission.csv")
    ap.add_argument("--aug_file", default=None, help="llm_logs/item_aug.json: add GPT-4o mini item text")
    args = ap.parse_args()
    set_item_aug(args.aug_file)
    set_seed(SEED)

    catalog = load_json(f"{DATA}/catalog.json")
    item_ids = [it["item_id"] for it in catalog]
    cv, DT = build_bm25([item_text(it) for it in catalog])

    if args.eval:
        train = load_json(f"{DATA}/train_gold.json")
        _, va = split_train(len(train))
        queries = [train[i] for i in va]
    else:
        queries = load_json(f"{DATA}/test_queries.json")
    I, _ = search_scores(cv, DT, [query_text(x) for x in queries], TOP_K)
    preds = [[item_ids[j] for j in row] for row in I]

    if args.eval:
        r = recall_at_k(preds, [x["item_id"] for x in queries])
        row = {"method": "bm25", "k1": K1, "b": B, "eval": f"val{len(queries)} (full catalog)",
               "recall@10": round(r, 4)}
        print(f"Recall@10 = {r:.4f}  {json.dumps(row)}")
        os.makedirs("results", exist_ok=True)
        with open("results/runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return

    write_submission(args.out, [x["query_id"] for x in queries], preds, valid_ids=item_ids)
    print(f"Saved {len(preds)} rows to {args.out}")


if __name__ == "__main__":
    main()
