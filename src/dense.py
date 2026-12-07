"""Dense retrieval with a pretrained sentence encoder (no training).

Query = 5 reviews of one instance, item = title+store+features+description.
  --mode concat : join the 5 reviews into one text, embed once
  --mode mean   : embed each review, L2-normalize, average, re-normalize
Item embeddings are cached in emb/ and reused.

Usage:
  python src/dense.py --eval  --mode concat      # Recall@10 on train[:2000]
  python src/dense.py --eval  --mode mean
  python src/dense.py         --mode mean        # write test submission CSV
  python src/dense.py --debug --eval             # tiny CPU smoke test
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "src")
from common import (DATA, SEED, TOP_K, clean_text, item_text, load_json,
                    recall_at_k, review_texts, setup_hf_cache, write_submission)
from utils import set_seed

setup_hf_cache()

EMB_DIR = "emb"


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/contriever-msmarco")
    ap.add_argument("--mode", choices=["concat", "mean"], default="concat")
    ap.add_argument("--eval", action="store_true", help="Recall@10 on train[:--n_eval]")
    ap.add_argument("--n_eval", type=int, default=2000)
    ap.add_argument("--debug", action="store_true", help="500 queries, tiny catalog, CPU-friendly")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--fp16", action="store_true", help="half precision (CUDA only)")
    ap.add_argument("--out", default=None)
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


def encode(model, texts, batch):
    return model.encode(texts, batch_size=batch, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=True).astype(np.float32)


def item_embeddings(model, args, items):
    tag = args.model.replace("/", "_")
    path = os.path.join(EMB_DIR, f"{tag}_L{args.max_len}{'_debug' if args.debug else ''}_items.npy")
    if os.path.exists(path):
        E = np.load(path)
        if E.shape[0] == len(items):
            print(f"loaded cached item embeddings {path} {E.shape}")
            return E
    os.makedirs(EMB_DIR, exist_ok=True)
    t = time.time()
    E = encode(model, [item_text(it) for it in items], args.batch)
    np.save(path, E)
    print(f"encoded items {E.shape} in {time.time() - t:.0f}s -> {path}")
    return E


def query_embeddings(model, args, instances):
    if args.mode == "concat":
        return encode(model, [" ".join(review_texts(x)) for x in instances], args.batch)
    flat = [t for x in instances for t in review_texts(x)]
    E = encode(model, flat, args.batch)
    E = E.reshape(len(instances), -1, E.shape[-1]).mean(axis=1)
    return (E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-12)).astype(np.float32)


def topk(Q, E, item_ids, k=TOP_K, bs=1000):
    out = []
    for s in range(0, len(Q), bs):
        S = Q[s:s + bs] @ E.T
        idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
        for i in range(S.shape[0]):
            o = idx[i][np.argsort(-S[i, idx[i]])]
            out.append([item_ids[j] for j in o])
    return out


def main():
    args = get_args()
    set_seed(SEED)
    catalog = load_json(f"{DATA}/catalog.json")

    if args.eval or args.debug:
        train = load_json(f"{DATA}/train_gold.json")
        n = 500 if args.debug else args.n_eval
        queries = train[:n]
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
               "eval": f"train[:{len(queries)}]" + (" (debug catalog)" if args.debug else ""),
               "recall@10": round(r, 4)}
        print(f"Recall@10 = {r:.4f}  {json.dumps(row)}")
        os.makedirs("results", exist_ok=True)
        if not args.debug:
            with open("results/runs.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        return

    out = args.out or f"outputs/dense_{args.mode}_submission.csv"
    write_submission(out, [x["query_id"] for x in queries], preds)
    print(f"Saved {len(preds)} rows to {out}")


if __name__ == "__main__":
    main()
