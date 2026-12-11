"""Shared helpers: data loading, text cleaning, Recall@10, submission writer.
No heavy imports here so it works on a laptop without torch / GPU.
"""
import csv
import json
import os
import re

import numpy as np

DATA = "data"
TOP_K = 10
SEED = 42
STUDENT_ID = "2022150454"
SAGEMAKER_HF = "/home/ec2-user/SageMaker/hf"


def setup_hf_cache():
    """On SageMaker keep the HF cache under the persistent folder."""
    if os.path.isdir("/home/ec2-user/SageMaker"):
        os.environ.setdefault("HF_HOME", SAGEMAKER_HF)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


_VIDEO = re.compile(r"\[\[VIDEOID:[^\]]*\]\]")
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def clean_text(s):
    """Remove [[VIDEOID:..]] markers and html tags, collapse whitespace."""
    if not s:
        return ""
    s = _VIDEO.sub(" ", str(s))
    s = _TAG.sub(" ", s)
    return _WS.sub(" ", s).strip()


def review_texts(instance):
    """List of the (cleaned) review bodies of one instance (only the 'text' field)."""
    out = []
    for r in instance["reviews"]:
        t = r.get("text", "") if isinstance(r, dict) else r
        out.append(clean_text(t))
    return out


def query_text(instance):
    """The 5 cleaned reviews of one instance joined into one query text."""
    return " ".join(review_texts(instance))


def item_text(item):
    """title + store + features + description of one catalog item, cleaned."""
    parts = []
    for k in ("title", "store", "features", "description"):
        v = item.get(k)
        if isinstance(v, (list, tuple)):
            v = " ".join(str(x) for x in v)
        parts.append(clean_text(v))
    return " ".join(p for p in parts if p)


def split_train(n, val_size=2000, seed=SEED):
    """Deterministic train/val index split of the labeled train set."""
    idx = np.random.RandomState(seed).permutation(n)
    return idx[val_size:].tolist(), idx[:val_size].tolist()


def recall_at_k(preds, golds, k=TOP_K):
    """preds: list of ranked item_id lists; golds: list of item_ids."""
    return float(np.mean([g in p[:k] for p, g in zip(preds, golds)]))


def topk_from_scores(sc, k):
    """Row-wise top-k of a (queries x items) score matrix: (indices, scores), best first."""
    idx = np.argpartition(-sc, k - 1, axis=1)[:, :k]
    part = np.take_along_axis(sc, idx, axis=1)
    order = np.argsort(-part, axis=1)
    return np.take_along_axis(idx, order, axis=1), np.take_along_axis(part, order, axis=1)


def write_submission(path, query_ids, preds, k=TOP_K, valid_ids=None):
    """CSV: query_id,item_id_1..item_id_k in test_queries order.
    Checks: k distinct ids per row, and (if valid_ids given) every id is a catalog id."""
    valid = set(valid_ids) if valid_ids is not None else None
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{r}" for r in range(1, k + 1)])
        for q, p in zip(query_ids, preds):
            p = list(p)[:k]
            assert len(p) == k and len(set(p)) == k, f"bad prediction for {q}"
            assert valid is None or all(x in valid for x in p), f"unknown item id for {q}"
            w.writerow([q] + p)
