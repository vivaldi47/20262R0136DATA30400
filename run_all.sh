#!/usr/bin/env bash
# Reproduces the final submission outputs/2022150454_final.csv from the provided data.
#
#   bash run_all.sh            # full pipeline, every model trained from scratch (about 14 GPU hours on one L4)
#   bash run_all.sh predict    # final prediction only, with the trained models from the README download link
#
# Every step depends on the one before it (each self-training round uses the predictions of the previous
# pipeline), so the steps must run in this order. Seeds are fixed to 42 in every script.
# The GPT-4o mini item texts are read from llm_logs/item_aug.json (submitted with the code); to regenerate
# them run  python src/llm_augment.py --workers 10  with OPENAI_API_KEY set (915 requests).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
mkdir -p outputs checkpoints emb
AUG="--aug_file llm_logs/item_aug.json"
RB="--review_budget 350"
log() { echo "[$(date '+%F %T')] $*"; }

if [ "${1:-full}" = "predict" ]; then
  # Trained models from the download link: checkpoints/ft_20/epoch3, checkpoints/ce_20, checkpoints/qq/epoch2.
  # Settings chosen on validation in step 6 (see README).
  log "final prediction with the downloaded models"
  python src/rerank.py --fp16 $RB --cat_input --ce checkpoints/ce_20 --retriever checkpoints/ft_20/epoch3 $AUG \
    --nb --nb_model checkpoints/qq/epoch2 --nb_time --nb_k 300 \
    --w_nb FINAL_W_NB --nb_tau FINAL_TAU --w_time FINAL_W_TIME --nb_sigma FINAL_SIGMA \
    --alpha FINAL_ALPHA --graph --graph_setting FINAL_GRAPH \
    --out outputs/2022150454_final.csv
  exit 0
fi

# 1. bi-encoder: Contriever + item GCN, fair review cap, category-grouped batches
log "step 1/7: bi-encoder"
python src/train_biencoder.py --run ft_gnn_rb_cb --gnn $RB --cat_batch 16 --epochs 3 > train_12.log 2>&1
python src/graph_rerank.py --model checkpoints/ft_gnn_rb_cb/epoch3 --fp16 $RB \
  --out outputs/2022150454_final_12.csv --pseudo_out outputs/pseudo_12.json > graph_12.log 2>&1

# 2. self-training round 1
log "step 2/7: bi-encoder + self-training"
python src/train_biencoder.py --run ft_ssl --gnn $RB --cat_batch 16 \
  --pseudo_file outputs/pseudo_12.json --pseudo_top 0.15 --epochs 3 > train_13.log 2>&1

# 3. cross-encoder
log "step 3/7: cross-encoder"
python src/rerank.py --fp16 --train --retriever checkpoints/ft_ssl/epoch3 $RB --cat_input --graph \
  --run ce_electra --out outputs/2022150454_final_14.csv > rerank_14.log 2>&1

# 4. review encoder + review kNN vote (predictions give the round-2 pseudo-labels)
log "step 4/7: review encoder + review kNN vote"
python src/train_qq.py --init checkpoints/ft_ssl/epoch3 --run qq --epochs 2 > train_qq.log 2>&1
python src/rerank.py --fp16 $RB --cat_input --graph --ce checkpoints/ce_electra --retriever checkpoints/ft_ssl/epoch3 \
  $AUG --nb --nb_model checkpoints/qq/epoch2 \
  --pseudo_out outputs/pseudo_17.json --out outputs/2022150454_final_17.csv > rerank_17.log 2>&1

# 5. retraining on the LLM item texts + self-training round 2
log "step 5/7: retraining with LLM item text + self-training round 2"
python src/train_biencoder.py --run ft_18 --gnn $RB --cat_batch 16 \
  --pseudo_file outputs/pseudo_17.json --pseudo_min_prec 0.9 $AUG --epochs 3 > train_18.log 2>&1
python src/rerank.py --fp16 $RB --cat_input --graph --train --retriever checkpoints/ft_18/epoch3 $AUG \
  --nb --nb_model checkpoints/qq/epoch2 --pseudo_file outputs/pseudo_17.json --pseudo_min_prec 0.9 \
  --run ce_18 --pseudo_out outputs/pseudo_18.json --out outputs/2022150454_final_18.csv > rerank_18.log 2>&1

# 6. review dates in the kNN vote (same models as step 5, settings chosen on validation)
log "step 6/7: review dates in the kNN vote"
NBM="--nb --nb_model checkpoints/qq/epoch2 --nb_time --nb_k 300"
python src/rerank.py --fp16 $RB --cat_input --graph --ce checkpoints/ce_18 --retriever checkpoints/ft_18/epoch3 \
  $AUG $NBM --pseudo_out outputs/pseudo_17t.json --out outputs/2022150454_final_17t.csv > rerank_17t.log 2>&1

# 7. final run: step 6 retrained on all 20,000 training instances. Validation is now part of the training data,
#    so the settings chosen on validation in step 6 are read from its log and kept fixed.
log "step 7/7: training on all 20,000 instances"
read ALPHA GRAPH WNB TAU WT SG <<< "$(python - <<'PYEOF'
import json
rows = [json.loads(l) for l in open("rerank_17t.log") if l.startswith('{"method"')]
r = rows[-1]
g = r.get("graph_setting")
print(r["alpha"], ",".join(str(x) for x in g) if g else "none", r.get("w_nb") or 0, r.get("nb_tau") or 0.5,
      r.get("w_time") or 0, r.get("nb_sigma") or 180)
PYEOF
)"
log "settings from step 6: alpha $ALPHA, graph $GRAPH, w_nb $WNB, tau $TAU, w_time $WT, sigma $SG"
GOPT="--graph --graph_setting $GRAPH"
[ "$GRAPH" = "none" ] && GOPT=""
NOPT="$NBM --w_nb $WNB --nb_tau $TAU --w_time $WT --nb_sigma $SG"
python -c "import sys; sys.exit(0 if float('$WNB') > 0 else 1)" || NOPT=""
PS="--pseudo_file outputs/pseudo_17t.json --pseudo_min_prec 0.9"
python src/train_biencoder.py --full --run ft_20 --gnn $RB --cat_batch 16 $PS $AUG --epochs 3 > train_20.log 2>&1
python src/rerank.py --fp16 $RB --cat_input --train --full_ce --retriever checkpoints/ft_20/epoch3 \
  $AUG $NOPT $GOPT --alpha $ALPHA $PS --run ce_20 --out outputs/2022150454_final.csv > rerank_20.log 2>&1
log "done: outputs/2022150454_final.csv"
