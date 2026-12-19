"""Item graph + GNN on top of the fine-tuned bi-encoder (lectures 12-15; PinSage-style content + graph).

Nodes   : the 50,000 catalog items. Node features X = item embeddings of the frozen bi-encoder.
Edges   : (1) items of the same store (brand), each linked to its --store_k most similar store-mates,
          (2) each item's --knn nearest items by embedding.   Symmetric, with self loops.
Models  : mlp (no graph, same size: shows what the extra layers alone do)
          gcn  (lecture 13: mean of neighbours + transform, 2 layers, skip connection of lecture 14)
          gat  (lecture 14: attention-weighted neighbours, single head)
          Every model outputs X + f(X, graph) with f's last layer initialised to zero, so training starts
          exactly from the bi-encoder (val2000 Recall@10 of row 4).
Training: queries = frozen bi-encoder embeddings of the 18000 training queries; list-wise softmax over the
          WHOLE catalog (lecture 10), the gold item is the positive. Model selection on val2000.
Final   : best model's item embeddings + BM25 (hybrid weight chosen on val2000) -> test CSV.

Usage:
  python src/gnn_item.py --model checkpoints/ft_inbatch/epoch3 --fp16
  python src/gnn_item.py --debug
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "src")
from common import (set_review_budget, set_item_aug, DATA, SEED, item_text, load_json, query_text,
                    recall_at_k, setup_hf_cache, split_train, write_submission)
from utils import set_seed

setup_hf_cache()
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/ft_inbatch/epoch3")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64, help="encoding batch")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--knn", type=int, default=10)
    ap.add_argument("--store_k", type=int, default=10)
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=512, help="training queries per step")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--models", default="mlp,gcn,gat")
    ap.add_argument("--w_bm25", default="0,0.05,0.1,0.15,0.2")
    ap.add_argument("--aug_file", default=None)
    ap.add_argument("--review_budget", type=int, default=0)
    ap.add_argument("--out", default="outputs/gnn_submission.csv")
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args()


# ---------------------------------------------------------------- graph (lecture 12)
def build_graph(X, stores, knn, store_k):
    """Edge list (src, dst) without self loops; kNN by embedding + nearest same-store items."""
    Xt = torch.tensor(X, device=DEV, dtype=torch.float16 if DEV == "cuda" else torch.float32)
    src, dst = [], []
    for s in range(0, len(X), 2048):
        nb = (Xt[s:s + 2048] @ Xt.T).topk(knn + 1, dim=1).indices.cpu().numpy()
        for r, row in enumerate(nb):
            i = s + r
            for j in row:
                if j != i:
                    src.append(i); dst.append(int(j))
    groups = {}
    for i, st in enumerate(stores):
        st = (st or "").strip().lower()
        if st and st not in ("generic", "unknown", "n/a"):
            groups.setdefault(st, []).append(i)
    n_store = 0
    for g in groups.values():
        if len(g) < 2:
            continue
        G = torch.tensor(g, device=DEV)
        sim = Xt[G] @ Xt[G].T
        sim.fill_diagonal_(-1e4)
        top = sim.topk(min(store_k, len(g) - 1), dim=1).indices.cpu().numpy()
        for a, row in enumerate(top):
            for b in row:
                src.append(g[a]); dst.append(g[int(b)]); n_store += 1
    e = np.unique(np.array([src + dst, dst + src]).T, axis=0)  # symmetric, deduplicated
    print(f"graph: {len(X)} nodes, {len(e)} directed edges ({n_store} store edges before symmetrising)")
    return torch.tensor(e[:, 0], device=DEV), torch.tensor(e[:, 1], device=DEV)


def gcn_adj(src, dst, n):
    """Sparse D^-1/2 (A + I) D^-1/2 (lecture 13, matrix form)."""
    loops = torch.arange(n, device=DEV)
    r, c = torch.cat([src, loops]), torch.cat([dst, loops])
    deg = torch.zeros(n, device=DEV).index_add_(0, r, torch.ones_like(r, dtype=torch.float))
    w = deg[r].rsqrt() * deg[c].rsqrt()
    return torch.sparse_coo_tensor(torch.stack([r, c]), w, (n, n)).coalesce()


# ---------------------------------------------------------------- models (lectures 13-14)
class MLP(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d, h), nn.Linear(h, d)
        nn.init.zeros_(self.l2.weight); nn.init.zeros_(self.l2.bias)

    def forward(self, X):
        return X + self.l2(F.relu(self.l1(X)))


class GCN(nn.Module):
    """H1 = ReLU(A X W1); out = X + A H1 W2   (2 layers, skip connection)."""

    def __init__(self, d, h, A):
        super().__init__()
        self.A = A
        self.l1, self.l2 = nn.Linear(d, h), nn.Linear(h, d)
        nn.init.zeros_(self.l2.weight); nn.init.zeros_(self.l2.bias)

    def forward(self, X):
        H = F.relu(self.l1(torch.sparse.mm(self.A, X)))
        H = F.dropout(H, 0.1, self.training)
        return X + self.l2(torch.sparse.mm(self.A, H))


class GATLayer(nn.Module):
    """Single-head graph attention over the edge list (+ self loops)."""

    def __init__(self, d_in, d_out, src, dst, n):
        super().__init__()
        loops = torch.arange(n, device=DEV)
        self.src, self.dst, self.n = torch.cat([src, loops]), torch.cat([dst, loops]), n
        self.W = nn.Linear(d_in, d_out, bias=False)
        self.a_src, self.a_dst = nn.Parameter(torch.zeros(d_out)), nn.Parameter(torch.zeros(d_out))

    def forward(self, X):
        H = self.W(X)
        e = F.leaky_relu((H[self.src] * self.a_src).sum(-1) + (H[self.dst] * self.a_dst).sum(-1), 0.2)
        e = torch.exp(e - e.max())
        den = torch.zeros(self.n, device=X.device).index_add_(0, self.src, e)
        alpha = e / den[self.src].clamp_min(1e-12)
        return torch.zeros_like(H).index_add_(0, self.src, alpha[:, None] * H[self.dst])


class GAT(nn.Module):
    def __init__(self, d, h, src, dst, n):
        super().__init__()
        self.g1, self.g2 = GATLayer(d, h, src, dst, n), GATLayer(h, d, src, dst, n)
        nn.init.zeros_(self.g2.W.weight)

    def forward(self, X):
        H = F.dropout(F.elu(self.g1(X)), 0.1, self.training)
        return X + self.g2(H)


def recall_from(Q, Z, gold_idx, k=10, bs=1000):
    hit = []
    with torch.no_grad():
        for s in range(0, len(Q), bs):
            top = (Q[s:s + bs] @ Z.T).topk(k, dim=1).indices
            hit.append((top == gold_idx[s:s + bs, None]).any(1))
    return torch.cat(hit).float().mean().item()


def train_model(name, X, Qtr, ytr, Qva, yva, args, src, dst, A):
    torch.manual_seed(SEED)
    d = X.shape[1]
    m = {"mlp": lambda: MLP(d, args.hidden), "gcn": lambda: GCN(d, args.hidden, A),
         "gat": lambda: GAT(d, args.hidden, src, dst, len(X))}[name]().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    g = torch.Generator(device="cpu").manual_seed(SEED)
    m.eval()
    with torch.no_grad():
        best = recall_from(Qva, F.normalize(m(X), dim=-1), yva)
    best_state, best_ep = {k: v.clone() for k, v in m.state_dict().items()}, 0
    print(f"  {name} epoch 0 (= bi-encoder) val Recall@10 {best:.4f}")
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        m.train()
        perm = torch.randperm(len(Qtr), generator=g).to(DEV)
        for s in range(0, len(perm), args.bs):
            idx = perm[s:s + args.bs]
            Z = F.normalize(m(X), dim=-1)                      # all 50k items every step
            logits = Qtr[idx] @ Z.T * args.scale              # list-wise over the whole catalog
            loss = F.cross_entropy(logits, ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            r = recall_from(Qva, F.normalize(m(X), dim=-1), yva)
        if r > best:
            best, best_ep, best_state = r, ep, {k: v.clone() for k, v in m.state_dict().items()}
        if ep % 5 == 0 or ep == args.epochs:
            print(f"  {name} epoch {ep}: loss {loss.item():.4f} val {r:.4f} (best {best:.4f} @ {best_ep}, "
                  f"{time.time() - t0:.0f}s)", flush=True)
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():
        Z = F.normalize(m(X), dim=-1)
    return best, best_ep, Z


def main():
    args = get_args()
    set_review_budget(args.review_budget)
    set_item_aug(args.aug_file)
    set_seed(SEED)
    from dense import encode, item_embeddings, load_model
    from bm25 import build_bm25, search_scores
    from retrieval import fuse

    catalog = load_json(f"{DATA}/catalog.json")
    train = load_json(f"{DATA}/train_gold.json")
    test = load_json(f"{DATA}/test_queries.json")
    tr, va = split_train(len(train))
    if args.debug:
        tr, va, test = tr[:1500], va[:200], test[:100]
        gold = {train[i]["item_id"] for i in tr + va}
        catalog = [it for it in catalog if it["item_id"] in gold] + \
                  [it for it in catalog if it["item_id"] not in gold][:2000]
        args.epochs, args.max_len = 3, 256
    ids = [it["item_id"] for it in catalog]
    pos = {i: n for n, i in enumerate(ids)}

    enc = load_model(args.model, args.max_len, args.fp16)
    X = item_embeddings(enc, args, catalog)
    Qtr = encode(enc, [query_text(train[i]) for i in tr], args.batch)
    Qva = encode(enc, [query_text(train[i]) for i in va], args.batch)
    Qte = encode(enc, [query_text(x) for x in test], args.batch)
    del enc
    if DEV == "cuda":
        torch.cuda.empty_cache()

    src, dst = build_graph(X, [it.get("store") for it in catalog], args.knn, args.store_k)
    A = gcn_adj(src, dst, len(ids))
    Xt = torch.tensor(X, device=DEV)
    T = lambda a: torch.tensor(a, device=DEV)
    ytr = T(np.array([pos[train[i]["item_id"]] for i in tr]))
    yva = T(np.array([pos[train[i]["item_id"]] for i in va]))
    Qtr_t, Qva_t, Qte_t = T(Qtr), T(Qva), T(Qte)

    res = {}
    for name in args.models.split(","):
        r, ep, Z = train_model(name, Xt, Qtr_t, ytr, Qva_t, yva, args, src, dst, A)
        res[name] = (r, ep, Z)
        print(f"{name}: best val Recall@10 {r:.4f} at epoch {ep}")
    best_name = max(res, key=lambda k: res[k][0])
    Z = res[best_name][2]

    # hybrid with BM25 on the best model's item embeddings (weight chosen on val2000)
    cv, DT = build_bm25([item_text(it) for it in catalog])

    def lists(Qt, insts):
        b = search_scores(cv, DT, [query_text(x) for x in insts], 100)
        with torch.no_grad():
            S, I = (Qt @ Z.T).topk(100, dim=1)
        return b, (I.cpu().numpy(), S.float().cpu().numpy())

    val = [train[i] for i in va]
    vb, vd = lists(Qva_t, val)
    vgold = [x["item_id"] for x in val]
    table = []
    for w in [float(x) for x in args.w_bm25.split(",")]:
        I, _ = fuse([(vb[0], vb[1], w), (vd[0], vd[1], 1 - w)], 10)
        table.append((recall_at_k([[ids[j] for j in row] for row in I], vgold), w))
    best_r, best_w = max(table)
    print("hybrid by BM25 weight: " + "  ".join(f"{w}:{r:.4f}" for r, w in table))
    row = {"method": "gnn_item", "model": args.model, "gnn_val": {k: round(v[0], 4) for k, v in res.items()},
           "gnn_epoch": {k: v[1] for k, v in res.items()}, "best_gnn": best_name, "w_bm25": best_w,
           "knn": args.knn, "store_k": args.store_k, "eval": f"val{len(va)}", "recall@10": round(best_r, 4)}
    print(json.dumps(row))
    if args.debug:
        return
    os.makedirs("results", exist_ok=True)
    with open("results/runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    tb, td = lists(Qte_t, test)
    I, _ = fuse([(tb[0], tb[1], best_w), (td[0], td[1], 1 - best_w)], 10)
    write_submission(args.out, [x["query_id"] for x in test], [[ids[j] for j in r] for r in I], valid_ids=ids)
    print(f"saved {len(I)} rows -> {args.out} ({best_name}, w_bm25={best_w})")


if __name__ == "__main__":
    main()
