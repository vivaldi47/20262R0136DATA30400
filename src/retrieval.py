"""Shared first-stage retrieval: BM25 + one or two fine-tuned bi-encoders, fused per query.

fused score = w_bm25 * minmax(BM25) + (1 - w_bm25) * ((1 - w2) * minmax(dense 1) + w2 * minmax(dense 2))
over the union of the top-k lists (w2 = 0 or no second model -> the hybrid of hybrid.py).
Used by hybrid.py (tunes w_bm25 and w2 on val2000), graph_rerank.py and rerank.py.
"""
import argparse

import numpy as np

from common import item_text


def minmax(S):
    lo, hi = S.min(1, keepdims=True), S.max(1, keepdims=True)
    return (S - lo) / np.where(hi - lo > 0, hi - lo, 1.0)


def fuse(lists, k):
    """lists = [(I, S, weight) or (I, S, weight, raw), ...] top lists per query; returns fused top-k indices
    and scores. Each list is min-max scaled per query unless raw=True (its scores are used as they are)."""
    norm = [(l[0], l[1] if (len(l) > 3 and l[3]) else minmax(l[1]), l[2]) for l in lists if l[2] > 0]
    n = len(lists[0][0])
    out_I = np.zeros((n, k), dtype=np.int64)
    out_S = np.zeros((n, k), dtype=np.float32)
    for r in range(n):
        s = {}
        for I, S, w in norm:
            for j, v in zip(I[r], S[r]):
                s[int(j)] = s.get(int(j), 0.0) + w * float(v)
        top = sorted(s, key=lambda j: (-s[j], j))[:k]
        top += [j for j in range(k + len(top)) if j not in s][:k - len(top)]  # pad (tiny debug catalogs)
        out_I[r] = top
        out_S[r] = [s.get(j, 0.0) for j in top]
    return out_I, out_S


class Retriever:
    """Loads BM25 and the bi-encoder(s) once; .lists(qtexts, k) returns the raw top-k lists."""

    def __init__(self, catalog, models, max_len=512, fp16=True, batch=64):
        from bm25 import build_bm25
        from dense import item_embeddings, load_model
        self.bm25 = build_bm25([item_text(it) for it in catalog])
        self.dense = []
        for name in models:
            model = load_model(name, max_len, fp16)
            a = argparse.Namespace(model=name, max_len=max_len, fp16=fp16, batch=batch)
            self.dense.append((model, item_embeddings(model, a, catalog)))
        self.batch = batch

    def lists(self, qtexts, k, exclude=None):
        """BM25 (I, S) and, per bi-encoder, (I, S, Q, E).
        exclude: optional boolean mask over the catalog; those items are never returned."""
        from bm25 import search_scores
        from dense import encode, topk_idx
        if exclude is None:
            b = search_scores(*self.bm25, qtexts, k)
        else:
            from common import topk_from_scores
            cv, DT = self.bm25
            bI, bS = [], []
            for s in range(0, len(qtexts), 500):
                Qb = cv.transform(qtexts[s:s + 500])
                Qb.data = np.ones_like(Qb.data)  # binary query terms, as in bm25.search_scores
                sc = (Qb @ DT).toarray()
                sc[:, exclude] = -np.inf
                i, v = topk_from_scores(sc, k)
                bI.append(i); bS.append(v)
            b = (np.vstack(bI), np.vstack(bS))
        ds = []
        for model, E in self.dense:
            Q = encode(model, qtexts, self.batch, progress=False)
            if exclude is None:
                I, S = topk_idx(Q, E, k)
            else:
                from common import topk_from_scores
                dI, dS = [], []
                for s in range(0, len(Q), 1000):
                    sc = (Q[s:s + 1000] @ E.T).astype(np.float32)
                    sc[:, exclude] = -np.inf
                    i, v = topk_from_scores(sc, k)
                    dI.append(i); dS.append(v)
                I, S = np.vstack(dI), np.vstack(dS)
            ds.append((I, S, Q, E))
        return b, ds


def weights(w_bm25, w2, n_dense):
    if n_dense == 1:
        return [w_bm25, 1 - w_bm25]
    return [w_bm25, (1 - w_bm25) * (1 - w2), (1 - w_bm25) * w2]


def fused(b, ds, w_bm25, w2, k):
    ws = weights(w_bm25, w2, len(ds))
    lists = [(b[0], b[1], ws[0])] + [(I, S, w) for (I, S, _, _), w in zip(ds, ws[1:])]
    return fuse(lists, k)


def candidate_cosine(I, ds, w2):
    """Bi-encoder cosine of every candidate (weighted mean over the bi-encoders)."""
    ws = [1.0] if len(ds) == 1 else [1 - w2, w2]
    out = np.zeros(I.shape, dtype=np.float32)
    for (_, _, Q, E), w in zip(ds, ws):
        for s in range(0, len(I), 2000):
            out[s:s + 2000] += w * np.einsum("qd,qkd->qk", Q[s:s + 2000], E[I[s:s + 2000]])
    return out
