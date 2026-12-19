"""Dense retrieval with a sentence encoder (pretrained model or a fine-tuned checkpoint).

Query = 5 reviews of one instance, item = title+store+features+description.
  --mode concat : join the 5 reviews into one text, embed once
  --mode mean   : embed each review, L2-normalize, average, re-normalize
Item embeddings are cached in emb/ and reused (cache key = model + checkpoint time + max_len
+ precision + item list, so a retrained checkpoint never reuses old vectors).

Usage:
  python src/dense.py --eval --mode concat --fp16             # Recall@10 on the 2000 hold-out (val2000)
  python src/dense.py --eval --model <ckpt> --fp16            # same, for a fine-tuned checkpoint
  python src/dense.py --mode concat --fp16                    # write test submission CSV
  python src/dense.py --debug --eval                          # tiny CPU smoke test
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "src")
from common import (set_review_budget, set_item_aug, DATA, SEED, TOP_K, item_text, load_json, query_text, recall_at_k,
                    review_texts, setup_hf_cache, split_train, topk_from_scores, write_submission)
from utils import set_seed

setup_hf_cache()

EMB_DIR = "emb"


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/contriever-msmarco")
    ap.add_argument("--mode", choices=["concat", "mean"], default="concat")
    ap.add_argument("--eval", action="store_true",
                    help="Recall@10 on the 2000 hold-out used by train_biencoder.py (val2000)")
    ap.add_argument("--debug", action="store_true", help="500 hold-out queries, tiny catalog, CPU-friendly")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--fp16", action="store_true", help="half precision (CUDA only)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--aug_file", default=None, help="llm_logs/item_aug.json: add GPT-4o mini item text")
    ap.add_argument("--review_budget", type=int, default=0,
                    help="cap the 5 joined reviews at ~N words, shared fairly (0 = off; 350 ~ 512 tokens)")
    return ap.parse_args()


def load_model(name, max_len, fp16):
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(name, device=device)
    model.max_seq_length = max_len
    if fp16 and device == "cuda":
        model.half()
    print(f"model={name} device={device} max_len={max_len} fp16={fp16 and device == 'cuda'}")
    return model


def encode(model, texts, batch, progress=True):
    return model.encode(texts, batch_size=batch, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=progress).astype(np.float32)


def emb_cache_path(args, item_ids):
    tag = args.model.replace("/", "_").strip("_")
    weights = os.path.join(args.model, "model.safetensors")
    if os.path.exists(weights):  # local checkpoint: retraining into the same folder changes the time
        tag += f"_m{int(os.path.getmtime(weights))}"
    from common import ITEM_AUG_TAG
    h = hashlib.md5(("\n".join(item_ids) + ITEM_AUG_TAG).encode()).hexdigest()[:8]
    return os.path.join(EMB_DIR, f"{tag}_L{args.max_len}{'_fp16' if args.fp16 else ''}_{h}.npy")


def apply_item_gnn(E, items, model_dir):
    """If the checkpoint has gnn.pt (train_biencoder.py --gnn): z = norm(e + W . mean(neighbour e))."""
    path = os.path.join(model_dir, "gnn.pt")
    if not os.path.exists(path):
        return E
    import torch
    g = torch.load(path, map_location="cpu", weights_only=False)
    W = g["W"].numpy()
    here = {it["item_id"]: n for n, it in enumerate(items)}
    rows = [here.get(i, -1) for i in g["ids"]]   # neighbour lists index g["ids"]
    M = np.zeros_like(E)
    gpos = {i: n for n, i in enumerate(g["ids"])}
    for n, it in enumerate(items):
        nb = [rows[j] for j in g["nbrs"][gpos[it["item_id"]]] if rows[j] >= 0] if it["item_id"] in gpos else []
        if nb:
            M[n] = E[nb].mean(0)
    Z = E + M @ W.T
    print(f"applied item GNN from {path}")
    return (Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(1e-12)).astype(np.float32)


def item_embeddings(model, args, items):
    path = emb_cache_path(args, [it["item_id"] for it in items])
    if os.path.exists(path):
        E = np.load(path)
        print(f"loaded cached item embeddings {path} {E.shape}")
        return apply_item_gnn(E, items, args.model)
    os.makedirs(EMB_DIR, exist_ok=True)
    t = time.time()
    E = encode(model, [item_text(it) for it in items], args.batch)
    np.save(path, E)
    print(f"encoded items {E.shape} in {time.time() - t:.0f}s -> {path}")
    return apply_item_gnn(E, items, args.model)


def query_embeddings(model, args, instances):
    if args.mode == "concat":
        return encode(model, [query_text(x) for x in instances], args.batch)
    flat = [t for x in instances for t in review_texts(x)]
    E = encode(model, flat, args.batch)
    E = E.reshape(len(instances), -1, E.shape[-1]).mean(axis=1)
    return (E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-12)).astype(np.float32)


def topk_idx(Q, E, k, bs=1000):
    """Top-k item indices and cosine scores per query, best first."""
    I, S = [], []
    for s in range(0, len(Q), bs):
        i, sc = topk_from_scores(Q[s:s + bs] @ E.T, k)
        I.append(i); S.append(sc)
    return np.vstack(I), np.vstack(S)


def topk(Q, E, item_ids, k=TOP_K, bs=1000):
    I, _ = topk_idx(Q, E, k, bs)
    return [[item_ids[j] for j in row] for row in I]


def main():
    args = get_args()
    set_review_budget(args.review_budget)
    set_item_aug(args.aug_file)
    set_seed(SEED)
    catalog = load_json(f"{DATA}/catalog.json")

    if args.eval or args.debug:
        train = load_json(f"{DATA}/train_gold.json")
        _, va = split_train(len(train))
        queries = [train[i] for i in va][:500 if args.debug else None]
        eval_name = f"val{len(queries)}"
    else:
        queries = load_json(f"{DATA}/test_queries.json")

    if args.debug:  # keep gold items + 500 others so recall is meaningful and CPU is fast
        gold = {x["item_id"] for x in queries}
        keep = [it for it in catalog if it["item_id"] in gold]
        keep += [it for it in catalog if it["item_id"] not in gold][:500]
        catalog = keep
    item_ids = [it["item_id"] for it in catalog]

    model = load_model(args.model, args.max_len, args.fp16)
    E = item_embeddings(model, args, catalog)
    Q = query_embeddings(model, args, queries)
    preds = topk(Q, E, item_ids)

    if args.eval or args.debug:
        r = recall_at_k(preds, [x["item_id"] for x in queries])
        row = {"method": "dense", "model": args.model, "mode": args.mode, "max_len": args.max_len,
               "eval": eval_name + (" (debug catalog)" if args.debug else ""), "recall@10": round(r, 4)}
        print(f"Recall@10 = {r:.4f}  {json.dumps(row)}")
        if not args.debug:
            os.makedirs("results", exist_ok=True)
            with open("results/runs.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        return

    out = args.out or f"outputs/dense_{args.mode}_submission.csv"
    write_submission(out, [x["query_id"] for x in queries], preds, valid_ids=item_ids)
    print(f"Saved {len(preds)} rows to {out}")


if __name__ == "__main__":
    main()
