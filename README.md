# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of an unknown product, return the 10 most likely items out of a 50,000-item catalog
(metric: Recall@10). Final submission: `outputs/2022150454_final.csv`.

## Pipeline

```
five reviews ─┬─ BM25 (reviews <-> item text)                      ┐
              ├─ bi-encoder + item GCN (reviews <-> item text)      ├─ score fusion -> top-50 candidates
              └─ review kNN vote (reviews <-> labeled training      ┘
                 reviews, review encoder + review dates)
   -> cross-encoder rerank (+ predicted category in the item text)
   -> top-10 item IDs
```

- **Bi-encoder**: `facebook/contriever-msmarco`, list-wise softmax loss with in-batch negatives,
  category-grouped batches, item GCN trained jointly, self-training on confident test predictions.
- **Cross-encoder**: `cross-encoder/ms-marco-electra-base`, list-wise loss over the gold item and 7 Stage-1 negatives.
- **Review kNN vote**: the most similar labeled training review sets vote for their gold items; the review
  encoder is a copy of the bi-encoder fine-tuned to match two parts of the same review set.
- **Item text**: title, store, features, description, plus GPT-4o mini keywords and synthetic reviews
  generated from the metadata only.
- Every weight (fusion, threshold, dates, reranking) is chosen on a 2,000-instance validation split
  of `train_gold.json`. Query-item graph propagation (`src/graph_rerank.py`) is used in step 1 and in the
  intermediate steps; it was no longer selected on validation once review dates were added, so the final
  system does not use it.

Neither pretrained model was fine-tuned on Amazon product data, according to its documentation
(Contriever: pre-trained on Wikipedia/CCNet, fine-tuned on MS MARCO; ELECTRA: pre-trained on Wikipedia +
BooksCorpus, fine-tuned on MS MARCO).

## Environment

- Python 3.10, one CUDA GPU with 24 GB (tested on an NVIDIA L4, AWS SageMaker `ml.g6.2xlarge`).
- `pip install -r requirements.txt`
- Seeds are fixed to 42 in every script (`src/utils.py: set_seed`: `random`, `numpy`, `torch`, `torch.cuda`).
- Pretrained models are downloaded from the Hugging Face Hub on first use.

## Data

Put the provided files in `data/` (not tracked by git):

```
data/catalog.json  data/train_gold.json  data/test_queries.json  data/category_taxonomy.txt
```

## Reproduce

```bash
bash run_all.sh            # full pipeline, all models trained from scratch (about 14 GPU hours)
bash run_all.sh predict    # final prediction only, with the trained models below (about 1.5 GPU hours)
```

The full pipeline runs these steps in order; each self-training round uses the predictions of the previous step.

| Step | Script | Output |
|---|---|---|
| 1 | `train_biencoder.py` (GCN, review cap, category batches), `graph_rerank.py` | `pseudo_12.json` |
| 2 | `train_biencoder.py` + self-training | `checkpoints/ft_ssl` |
| 3 | `rerank.py --train` (cross-encoder) | `checkpoints/ce_electra` |
| 4 | `train_qq.py` (review encoder), `rerank.py --nb` (review kNN vote) | `checkpoints/qq`, `pseudo_17.json` |
| 5 | `train_biencoder.py` + `rerank.py --train` on LLM item text, self-training round 2 | `checkpoints/ft_18`, `checkpoints/ce_18` |
| 6 | `rerank.py --nb_time` (review dates), settings chosen on validation | `pseudo_17t.json` |
| 7 | `train_biencoder.py --full`, `rerank.py --train --full_ce` on all 20,000 instances | `outputs/2022150454_final.csv` |

Step 7 reads the settings chosen on validation in step 6 from `rerank_17t.log` and keeps them fixed,
because the validation split is part of its training data.

## Trained models

`final_models.zip` (1.2 GB): https://drive.google.com/file/d/1w0iz-0l41O1JUL7aH_x0aXWxkjBRdfnC/view?usp=sharing

It contains `checkpoints/ft_20/epoch3` (bi-encoder with the item GCN weights `gnn.pt`), `checkpoints/ce_20`
(cross-encoder) and `checkpoints/qq/epoch2` (review encoder). Unzip it in the repository root, then run
`bash run_all.sh predict`:

```bash
unzip final_models.zip      # creates checkpoints/ft_20, checkpoints/ce_20, checkpoints/qq
bash run_all.sh predict     # -> outputs/2022150454_final.csv
```

## LLM usage

GPT-4o mini only, called by `src/llm_augment.py` with product metadata only (title, store, features,
description); no review text is sent. 915 requests in total (limit 1,000).
`llm_logs/calls.jsonl` holds every prompt and output, `llm_logs/summary.json` the request count, and
`llm_logs/item_aug.json` the generated keywords and synthetic reviews used by the pipeline.

## Files

| File | Purpose |
|---|---|
| `src/common.py` | data loading, text cleaning, fair review cap, item text, Recall@10, submission writer |
| `src/bm25.py`, `src/dense.py`, `src/retrieval.py` | BM25, bi-encoder encoding and item GCN, first-stage fusion |
| `src/train_biencoder.py` | bi-encoder training (GCN, category batches, self-training, `--full`) |
| `src/train_qq.py` | review <-> review encoder |
| `src/rerank.py` | full pipeline: candidates, review kNN vote, cross-encoder, graph propagation, CSV |
| `src/graph_rerank.py` | first-stage pipeline with graph propagation (step 1) |
| `src/llm_augment.py` | GPT-4o mini item augmentation |
| `run_all.sh` | runs all steps in order |
| `src/category.py`, `src/gnn_item.py` | category classifier (used for the cross-encoder input) and item-graph construction (used by the bi-encoder); also earlier category and GNN experiments |
| `src/hybrid.py`, `src/mine_negatives.py` | ablation rows: BM25 + dense hybrid weights, BM25 hard negatives |
| `src/cases.py` | success and failure examples of the report (Section 5) |
