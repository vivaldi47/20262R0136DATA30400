"""Category as an aspect for retrieval (lecture 11), built from the course parts:
  item classifier  : product text embedding -> 500 leaf categories            (P2b linear, P2c label embedding)
                     + Label GCN over the taxonomy (siblings share a parent)  (P5b, lecture 13)
                     + self-training on the unlabeled catalog items           (P2c, lecture 6)
                     or kNN-graph label propagation from labeled items        (lecture 13 p19-23)
  query classifier : 5 reviews -> category (same models), and a retrieval-based estimate
  combination      : score = dense + lam * log(sum_c P_query(c) * P_item(c))  on the dense top-k

Only train_gold labels are used. The 2000 hold-out (val2000) is treated exactly like the test set:
its gold items are NOT labeled for the item classifier (otherwise only the gold items would carry an
exact category and val recall would be inflated). Classifiers learn from the 18000 training pairs.
Embeddings come from the given (fine-tuned) bi-encoder and are cached in emb/.

Usage:
  python src/category.py --model checkpoints/ft_inbatch/epoch3 --fp16          # val table + test CSV
  python src/category.py --model checkpoints/ft_inbatch/epoch3 --fp16 --no_test
  python src/category.py --debug                                               # small smoke test
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "src")
from common import (DATA, SEED, item_text, load_json, query_text, recall_at_k, setup_hf_cache,
                    split_train, write_submission)
from dense import EMB_DIR, encode, item_embeddings, load_model, topk_idx
from utils import set_seed

setup_hf_cache()
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/ft_inbatch/epoch3")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--k", type=int, default=100, help="dense candidates re-scored per query")
    ap.add_argument("--clf_epochs", type=int, default=60)
    ap.add_argument("--clf_lr", type=float, default=1e-3)
    ap.add_argument("--st_threshold", type=float, default=0.9, help="self-training confidence")
    ap.add_argument("--knn", type=int, default=10, help="neighbors for label propagation")
    ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--out", default="outputs/category_submission.csv")
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args()


# ---------------------------------------------------------------- embeddings (cached)
def cached_encode(model, args, name, texts):
    h = hashlib.md5(("\n".join(texts)).encode()).hexdigest()[:8]
    tag = args.model.replace("/", "_").strip("_")
    w = os.path.join(args.model, "model.safetensors")
    if os.path.exists(w):
        tag += f"_m{int(os.path.getmtime(w))}"
    path = os.path.join(EMB_DIR, f"{tag}_L{args.max_len}{'_fp16' if args.fp16 else ''}_{name}_{h}.npy")
    if os.path.exists(path):
        return np.load(path)
    os.makedirs(EMB_DIR, exist_ok=True)
    t = time.time()
    X = encode(model, texts, args.batch)
    np.save(path, X)
    print(f"encoded {name} {X.shape} in {time.time() - t:.0f}s")
    return X


# ---------------------------------------------------------------- taxonomy graph (P5b)
def label_graph(paths):
    """Normalized adjacency D^-1/2 (A+I) D^-1/2; leaves that share a parent are connected."""
    parent = [" > ".join(p.split(" > ")[:-1]) for p in paths]
    n = len(paths)
    A = np.zeros((n, n), dtype=np.float32)
    groups = {}
    for i, p in enumerate(parent):
        groups.setdefault(p, []).append(i)
    for g in groups.values():
        for i in g:
            A[i, g] = 1.0
    np.fill_diagonal(A, 1.0)
    d = A.sum(1)
    A = A / np.sqrt(d)[:, None] / np.sqrt(d)[None, :]
    return torch.tensor(A, device=DEV)


class Classifier(nn.Module):
    """kind = linear (P2b) | labelemb (P2c: Proj(x) . E^T) | gcn (P5b: Proj(x) . GCN(E)^T)."""

    def __init__(self, kind, dim, n_cls, label_emb=None, A=None, layers=2):
        super().__init__()
        self.kind, self.A = kind, A
        if kind == "linear":
            self.fc = nn.Linear(dim, n_cls)
            return
        self.proj = nn.Linear(dim, label_emb.shape[1])
        self.E = nn.Parameter(torch.tensor(label_emb))
        if kind == "gcn":
            self.W = nn.ModuleList(nn.Linear(label_emb.shape[1], label_emb.shape[1]) for _ in range(layers))
        self.scale = nn.Parameter(torch.tensor(10.0))

    def labels(self):
        H = self.E
        if self.kind == "gcn":
            for i, lin in enumerate(self.W):
                H = lin(self.A @ H)
                if i < len(self.W) - 1:
                    H = F.dropout(F.relu(H), 0.1, self.training)
            H = H + self.E  # skip connection keeps the name semantics (lecture 14)
        return F.normalize(H, dim=-1)

    def forward(self, x):
        if self.kind == "linear":
            return self.fc(x)
        return self.scale * F.normalize(self.proj(x), dim=-1) @ self.labels().T


def train_clf(kind, X, y, Xval, yval, n_cls, label_emb, A, args, tag):
    """Full-batch training; keeps the epoch with the best accuracy on (Xval, yval)."""
    torch.manual_seed(SEED)
    m = Classifier(kind, X.shape[1], n_cls, label_emb, A).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=args.clf_lr, weight_decay=1e-4)
    Xt, yt = torch.tensor(X, device=DEV), torch.tensor(y, device=DEV)
    Xv = torch.tensor(Xval, device=DEV)
    best, best_state = -1.0, None
    g = torch.Generator(device="cpu").manual_seed(SEED)
    for ep in range(args.clf_epochs):
        m.train()
        perm = torch.randperm(len(Xt), generator=g).to(DEV)
        for s in range(0, len(Xt), 1024):
            idx = perm[s:s + 1024]
            loss = F.cross_entropy(m(Xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            acc = (m(Xv).argmax(1).cpu().numpy() == yval).mean()
        if acc > best:
            best, best_state = acc, {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    m.eval()
    print(f"  {tag}: val acc@1 {best:.4f}")
    return m


def predict(m, X, bs=8192):
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            out.append(F.softmax(m(torch.tensor(X[s:s + bs], device=DEV)), -1).cpu().numpy())
    return np.vstack(out)


def accs(P, y):
    top5 = np.argsort(-P, 1)[:, :5]
    return round(float((top5[:, 0] == y).mean()), 4), round(float((top5 == y[:, None]).any(1).mean()), 4)


def label_propagation(E, labeled_idx, labels, n_cls, k, iters=10):
    """Lecture 13: average the label distributions of the k nearest items (and itself), labeled rows clamped."""
    Et = torch.tensor(E, device=DEV, dtype=torch.float16 if DEV == "cuda" else torch.float32)
    nbr = []
    for s in range(0, len(E), 2048):
        sim = Et[s:s + 2048] @ Et.T
        nbr.append(sim.topk(k + 1, dim=1).indices.cpu())  # includes itself
    nbr = torch.cat(nbr).to(DEV)
    Y0 = torch.zeros(len(E), n_cls, device=DEV)
    li = torch.tensor(labeled_idx, device=DEV)
    Y0[li, torch.tensor(labels, device=DEV)] = 1.0
    Y = Y0.clone()
    for _ in range(iters):
        Y = Y[nbr].mean(1)
        Y[li] = Y0[li]
    Y = Y / Y.sum(1, keepdim=True).clamp_min(1e-12)
    return Y.cpu().numpy()


def retrieval_query_cat(I, S, P_item, top=20, temp=0.05, bs=2000):
    """Query category = softmax(dense score / temp)-weighted category distribution of its top items."""
    w = np.exp((S[:, :top] - S[:, :1]) / temp)
    w /= w.sum(1, keepdims=True)
    return np.vstack([np.einsum("qt,qtc->qc", w[s:s + bs], P_item[I[s:s + bs, :top]])
                      for s in range(0, len(I), bs)])


def cat_match(I, Pq, Pd, bs=2000):
    """log sum_c P_query(c) P_item(c) for every candidate (chunked to keep memory small)."""
    return np.vstack([np.log(np.einsum("qc,qkc->qk", Pq[s:s + bs], Pd[I[s:s + bs]]) + 1e-6)
                      for s in range(0, len(I), bs)])


def rescore(I, S, match, lam):
    order = np.argsort(-(S + lam * match), axis=1, kind="stable")
    return np.take_along_axis(I, order, 1)


def main():
    args = get_args()
    set_seed(SEED)
    catalog = load_json(f"{DATA}/catalog.json")
    train = load_json(f"{DATA}/train_gold.json")
    paths = [l.strip() for l in open(f"{DATA}/category_taxonomy.txt", encoding="utf-8") if l.strip()]
    cid = {p: i for i, p in enumerate(paths)}
    if args.debug:
        train, args.clf_epochs, args.no_test = train[:2000], 5, True
    tr, va = split_train(len(train), val_size=300 if args.debug else 2000)
    if args.debug:  # gold items + 3000 others
        gold = {x["item_id"] for x in train}
        catalog = [it for it in catalog if it["item_id"] in gold] + \
                  [it for it in catalog if it["item_id"] not in gold][:3000]
    ids = [it["item_id"] for it in catalog]
    pos = {i: n for n, i in enumerate(ids)}
    n_cls = len(paths)

    model = load_model(args.model, args.max_len, args.fp16)
    E = item_embeddings(model, args, catalog)
    Qall = cached_encode(model, args, "trainq", [query_text(x) for x in train])
    L = cached_encode(model, args, "labels", [p.replace(" > ", ", ") for p in paths])
    A = label_graph(paths)

    # labeled items = gold items of the 18000 training pairs (never the val gold items)
    lab_idx = np.array([pos[train[i]["item_id"]] for i in tr])
    lab_y = np.array([cid[train[i]["category_path"]] for i in tr])
    va_item = np.array([pos[train[i]["item_id"]] for i in va])
    va_y = np.array([cid[train[i]["category_path"]] for i in va])
    unl = np.setdiff1d(np.arange(len(ids)), lab_idx)

    # dense candidates for val queries
    Qva = Qall[va]
    vI, vS = topk_idx(Qva, E, args.k)
    va_gold = [train[i]["item_id"] for i in va]
    base = recall_at_k([[ids[j] for j in r] for r in vI], va_gold)
    print(f"dense baseline val Recall@10 {base:.4f} | gold in top{args.k} "
          f"{np.mean([pos[g] in set(r) for g, r in zip(va_gold, vI)]):.4f}")
    results = {"dense": round(base, 4)}

    # ---------------- item classifiers (selected on the val gold items' categories)
    print("item classifiers (train: 18000 labeled items, eval: 2000 val gold items)")
    P_items = {}
    for kind in ("linear", "labelemb", "gcn"):
        m = train_clf(kind, E[lab_idx], lab_y, E[va_item], va_y, n_cls, L, A, args, f"item {kind}")
        P = predict(m, E)
        P_items[kind] = P
        # self-training: confident unlabeled items join as pseudo-labeled (P2c), one round
        conf = P[unl].max(1)
        sel = unl[conf >= args.st_threshold]
        Xst = np.vstack([E[lab_idx], E[sel]])
        yst = np.concatenate([lab_y, P[sel].argmax(1)])
        m2 = train_clf(kind, Xst, yst, E[va_item], va_y, n_cls, L, A, args,
                       f"item {kind}+selftrain (+{len(sel)} pseudo)")
        P_items[kind + "_st"] = predict(m2, E)
    P_items["labelprop"] = label_propagation(E, lab_idx, lab_y, n_cls, args.knn)
    item_acc = {k: accs(P[va_item], va_y) for k, P in P_items.items()}
    for k, v in item_acc.items():
        print(f"  item {k:14s} acc@1 {v[0]:.4f} acc@5 {v[1]:.4f}")

    # ---------------- analysis: how often is the category the problem?
    best_item = max(item_acc, key=lambda k: item_acc[k][0])
    Pd_best = P_items[best_item]
    item_cat = Pd_best.argmax(1)
    hit = np.array([pos[g] in set(r[:10]) for g, r in zip(va_gold, vI)])
    wrong_cat_top1 = np.mean(item_cat[vI[~hit, 0]] != va_y[~hit])
    oracle = []
    for r, y, g in zip(vI, va_y, va_gold):
        keep = [j for j in r if item_cat[j] == y] + [j for j in r if item_cat[j] != y]
        oracle.append([ids[j] for j in keep])
    orc = recall_at_k(oracle, va_gold)
    print(f"analysis: misses whose top-1 has another (predicted) category {wrong_cat_top1:.4f} | "
          f"oracle (gold query category first) Recall@10 {orc:.4f}")
    results.update({"miss_wrong_cat_top1": round(float(wrong_cat_top1), 4), "oracle_cat": round(orc, 4)})

    # ---------------- query classifiers (train: 18000 training queries)
    print("query classifiers (train: 18000 training queries, eval: val2000 queries)")
    q_y = np.array([cid[train[i]["category_path"]] for i in tr])
    P_q = {}
    for kind in ("linear", "labelemb", "gcn"):
        m = train_clf(kind, Qall[tr], q_y, Qva, va_y, n_cls, L, A, args, f"query {kind}")
        P_q[kind] = predict(m, Qva)
    for k in list(P_items):  # retrieval-based estimate with each item model
        P_q["retr_" + k] = retrieval_query_cat(vI, vS, P_items[k])
    q_acc = {k: accs(P, va_y) for k, P in P_q.items()}
    for k, v in q_acc.items():
        print(f"  query {k:20s} acc@1 {v[0]:.4f} acc@5 {v[1]:.4f}")

    # ---------------- combination: grid over item model, query model, lambda
    lams = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12]
    best = (base, None, None, 0.0)
    table = []
    for ik, Pd in P_items.items():
        for qk, Pq in P_q.items():
            if qk.startswith("retr_") and qk != "retr_" + ik:
                continue
            M = cat_match(vI, Pq, Pd)
            for lam in lams[1:]:
                r = recall_at_k([[ids[j] for j in row[:10]] for row in rescore(vI, vS, M, lam)], va_gold)
                table.append((ik, qk, lam, r))
                if r > best[0]:
                    best = (r, ik, qk, lam)
    table.sort(key=lambda t: -t[3])
    print("top combinations (val Recall@10):")
    for ik, qk, lam, r in table[:10]:
        print(f"  item={ik:14s} query={qk:20s} lam={lam:<6} {r:.4f}")
    print(f"best: {best[0]:.4f} (item={best[1]}, query={best[2]}, lam={best[3]}) vs dense {base:.4f}")

    row = {"method": "category_rescore", "model": args.model, "eval": f"val{len(va)}", "k": args.k,
           "recall@10": round(best[0], 4), "item_clf": best[1], "query_clf": best[2], "lam": best[3],
           "item_acc": item_acc, "query_acc": q_acc, **results}
    print(json.dumps(row))
    if not args.debug:
        os.makedirs("results", exist_ok=True)
        with open("results/runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    if args.no_test or best[1] is None:
        return

    # ---------------- test: same models (trained on the 18000 pairs), best setting from val
    test = load_json(f"{DATA}/test_queries.json")
    Qte = cached_encode(model, args, "testq", [query_text(x) for x in test])
    tI, tS = topk_idx(Qte, E, args.k)
    Pd = P_items[best[1]]
    if best[2].startswith("retr_"):
        Pq = retrieval_query_cat(tI, tS, Pd)
    else:
        kind = best[2]
        m = train_clf(kind, Qall[tr], q_y, Qva, va_y, n_cls, L, A, args, f"query {kind} (refit)")
        Pq = predict(m, Qte)
    preds = [[ids[j] for j in row[:10]] for row in rescore(tI, tS, cat_match(tI, Pq, Pd), best[3])]
    write_submission(args.out, [x["query_id"] for x in test], preds, valid_ids=ids)
    print(f"saved {len(preds)} rows -> {args.out}")


if __name__ == "__main__":
    main()
