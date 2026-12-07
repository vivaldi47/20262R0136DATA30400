"""BM25 baseline: 5 reviews -> one query, match against catalog metadata.
Usage: python src/bm25.py [--eval]   (--eval: Recall@10 on a train_gold subset)
"""
import argparse
import csv
import json
import re
import sys

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, "src")
from utils import set_seed

DATA = "data"
TOP_K = 10
K1, B = 1.5, 0.75


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def to_text(x):
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, (list, tuple)):
        return " ".join(to_text(i) for i in x)
    if isinstance(x, dict):
        return " ".join(to_text(v) for v in x.values())
    return str(x)


def item_text(it):
    return " ".join(to_text(it.get(k)) for k in ("title", "store", "features", "description"))


def review_text(reviews):
    return " ".join(to_text(r) for r in reviews)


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


def search(cv, DT, queries, item_ids, bs=500):
    out = []
    for s in range(0, len(queries), bs):
        Q = cv.transform(queries[s:s + bs])
        Q.data = np.ones_like(Q.data)  # binary query terms
        S = (Q @ DT).toarray()
        top = np.argpartition(-S, TOP_K, axis=1)[:, :TOP_K]
        for i in range(S.shape[0]):
            order = top[i][np.argsort(-S[i, top[i]])]
            out.append([item_ids[j] for j in order])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--out", default="outputs/bm25_submission.csv")
    args = ap.parse_args()
    set_seed(42)

    catalog = load(f"{DATA}/catalog.json")
    item_ids = [it["item_id"] for it in catalog]
    cv, DT = build_bm25([item_text(it) for it in catalog])

    if args.eval:
        train = load(f"{DATA}/train_gold.json")[:2000]
        preds = search(cv, DT, [review_text(t["reviews"]) for t in train], item_ids)
        hit = np.mean([t["item_id"] in p for t, p in zip(train, preds)])
        print(f"Recall@10 (2000 train queries): {hit:.4f}")
        return

    test = load(f"{DATA}/test_queries.json")
    preds = search(cv, DT, [review_text(t["reviews"]) for t in test], item_ids)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)])
        for t, p in zip(test, preds):
            w.writerow([t["query_id"]] + p)
    print(f"Saved {len(preds)} rows to {args.out}")


if __name__ == "__main__":
    main()
