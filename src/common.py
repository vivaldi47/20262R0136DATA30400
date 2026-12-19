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


REVIEW_BUDGET = 0  # 0 = no cap; set with set_review_budget()


def set_review_budget(words):
    """Cap the joined query at about `words` words so all 5 reviews fit the encoder window."""
    global REVIEW_BUDGET
    REVIEW_BUDGET = int(words or 0)


def _fair_cap(lengths, budget):
    """Largest per-review cap c with sum(min(len_i, c)) <= budget (short reviews stay whole)."""
    lo, hi = 0, max(lengths)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(n, mid) for n in lengths) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def query_text(instance):
    """The 5 cleaned reviews of one instance joined into one query text.
    With a review budget, long queries are cut fairly: every review keeps its first c words,
    so the 4th and 5th review are no longer dropped by the 512-token encoder window."""
    return join_reviews(review_texts(instance))


def join_reviews(revs):
    """Join cleaned reviews into one query text, applying the fair review budget."""
    if REVIEW_BUDGET:
        words = [r.split() for r in revs]
        if sum(map(len, words)) > REVIEW_BUDGET:
            c = _fair_cap([len(w) for w in words], REVIEW_BUDGET)
            revs = [" ".join(w[:c]) for w in words]
    return " ".join(revs)


ITEM_AUG = {}       # item_id -> {"reviews": [...], "keywords": [...]} from llm_augment.py
ITEM_AUG_TAG = ""   # goes into embedding cache keys


def set_item_aug(path):
    """Append the GPT-4o mini synthetic reviews + keywords (metadata-only) to every item document."""
    global ITEM_AUG, ITEM_AUG_TAG
    ITEM_AUG, ITEM_AUG_TAG = {}, ""
    if path:
        ITEM_AUG = load_json(path)
        ITEM_AUG_TAG = f"aug{len(ITEM_AUG)}_{int(os.path.getmtime(path))}"


def item_text(item):
    """title + store + features + description of one catalog item, cleaned
    (+ GPT-4o mini keywords and synthetic reviews when set_item_aug() was called).
    The short keyword list goes right after the title and store; the synthetic reviews go at the END,
    so the original metadata is never pushed out of the 512-token window: long listings lose (part of)
    the synthetic reviews instead, and short listings, which need them most, keep them whole."""
    a = ITEM_AUG.get(item["item_id"]) if ITEM_AUG else None
    parts = []
    for k in ("title", "store", "features", "description"):
        v = item.get(k)
        if isinstance(v, (list, tuple)):
            v = " ".join(str(x) for x in v)
        parts.append(clean_text(v))
        if k == "store" and a and a.get("keywords"):
            parts.append(clean_text("Keywords: " + ", ".join(a["keywords"]) + "."))
    if a and a.get("reviews"):
        parts.append(clean_text(" ".join(a["reviews"])))
    return " ".join(p for p in parts if p)


def pick_pseudo_top(ps, top, min_prec=0.0):
    """Fraction of the most confident test pseudo-labels to use. With min_prec > 0: the largest fraction
    in the --pseudo_out table whose top-1 precision on val is at least min_prec (lecture 6: confidence
    threshold); falls back to the smallest fraction if none reaches it."""
    if min_prec > 0:
        table = ps["val_table"]
        ok = [float(k) for k, v in table.items() if v["val_precision"] is not None and v["val_precision"] >= min_prec]
        top = max(ok) if ok else min(float(k) for k in table)
        print(f"pseudo-labels: val precision >= {min_prec} up to the top {top:.0%} of test queries")
    return top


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
