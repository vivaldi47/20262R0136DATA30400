# Experiment log (Recall@10)

Eval: "train[:2000]" = first 2000 train_gold instances (no training involved).
"val" = fixed 2000-instance hold-out of train_gold (seed 42), used for trained models.
Kaggle = public leaderboard score of the submitted CSV.

| # | Method | Setting | Eval | Recall@10 | Kaggle | Notes |
|---|--------|---------|------|-----------|--------|-------|
| 1 | BM25 (`src/bm25.py`) | 5 reviews concatenated, k1=1.5, b=0.75, binary query terms | train[:2000] | 0.3935 | 0.39782 | baseline; frozen for reproducibility |

## Model provenance (checked from HF model cards, 2026-12-07)
- facebook/contriever-msmarco: card says fine-tuned from facebook/contriever following arXiv 2112.09118; no Amazon mention on the card. Corpora not listed on the card (paper not yet checked).
- facebook/contriever: trained without supervision (arXiv 2112.09118); no Amazon mention on the card.
- intfloat/e5-base-v2: card only refers to arXiv 2212.03533; paper not yet checked.
- cross-encoder/ms-marco-MiniLM-L-6-v2: trained on MS MARCO passage ranking; no Amazon mention.
- Not used: sentence-transformers `all-*` models (training data believed to include Amazon reviews/QA).
