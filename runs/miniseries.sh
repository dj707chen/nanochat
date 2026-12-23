#!/bin/bash
# Train a series of small models. Run with SKIP_SETUP=1 to reuse local data and tokenizer.
# Usage: bash runs/miniseries.sh [series_name]
set -euo pipefail

export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
uv sync --locked --inexact
source .venv/bin/activate
if [ -z "${SKIP_SETUP:-}" ]; then
    python -m nanochat.dataset -n 8
    python -m scripts.tok_train
fi

# Series name: from arg, env var, or default to today's date (e.g., jan11)
SERIES_NAME="${1:-${SERIES_NAME:-$(date +%b%d | tr '[:upper:]' '[:lower:]')}}"
# Depths to train (the "miniseries")
DEPTHS=(2 4 6)
WANDB_RUN="${WANDB_RUN:-dummy}"

RESULTS_DIR="$NANOCHAT_BASE_DIR/${SERIES_NAME}_miniseries_results"
mkdir -p "$RESULTS_DIR"
RESULTS_FILE="$RESULTS_DIR/results.csv"

# Write CSV header only if file doesn't exist
if [ ! -f "$RESULTS_FILE" ]; then
    echo "depth,model_dim,num_params,num_scaling_params,num_iterations,tokens_trained,param_data_ratio,val_bpb,core_score,train_time_sec" > "$RESULTS_FILE"
fi

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

log "=============================================="
log "${SERIES_NAME} Miniseries Training"
log "=============================================="

for d in "${DEPTHS[@]}"; do
    log "Training d=$d..."

    TAG="${SERIES_NAME}_miniseries_d${d}"
    START_TIME=$(date +%s)

    RUN_NAME=dummy
    if [ "$WANDB_RUN" != dummy ]; then
        RUN_NAME="${WANDB_RUN}_d${d}"
    fi
    python -m scripts.base_train \
        --depth=$d \
        --run="$RUN_NAME" \
        --model-tag="${TAG}" \
        --core-metric-every=999999 \
        --core-metric-max-per-task=16 \
        --sample-every=-1 \
        --save-every=-1 \
        2>&1 | tee "$RESULTS_DIR/${TAG}_train.log"

    END_TIME=$(date +%s)
    TRAIN_TIME=$((END_TIME - START_TIME))

    # Extract stats from log
    LOG_FILE="$RESULTS_DIR/${TAG}_train.log"
    NUM_PARAMS=$(awk '$1 == "total" {print $NF}' "$LOG_FILE" | tr -d ',')
    NUM_SCALING_PARAMS=$(awk '$1 == "lm_head" || $1 == "transformer_matrices" {gsub(",", "", $NF); sum += $NF} END {print sum}' "$LOG_FILE")
    NUM_ITERS=$(awk '/Calculated number of iterations/ {print $NF}' "$LOG_FILE" | tr -d ',')
    TOKENS_TRAINED=$(awk '/Total number of training tokens/ {print $NF}' "$LOG_FILE" | tr -d ',')
    PARAM_DATA_RATIO=$(awk -v n="$TOKENS_TRAINED" -v p="$NUM_SCALING_PARAMS" 'BEGIN {printf "%.2f", n / p}')
    MODEL_DIM=$((d * 64))
    VAL_BPB=$(awk '/Validation bpb:/ {v=$NF} END {print v}' "$LOG_FILE")
    CORE_SCORE=$(awk '/CORE metric:/ {v=$NF} END {print v}' "$LOG_FILE")

    if [ -z "$CORE_SCORE" ]; then
        CORE_SCORE="0.0"
    fi

    log "  d=$d: params=$NUM_PARAMS, scaling=$NUM_SCALING_PARAMS, ratio=$PARAM_DATA_RATIO, bpb=$VAL_BPB, CORE=$CORE_SCORE, time=${TRAIN_TIME}s"

    # Append to CSV
    echo "$d,$MODEL_DIM,$NUM_PARAMS,$NUM_SCALING_PARAMS,$NUM_ITERS,$TOKENS_TRAINED,$PARAM_DATA_RATIO,$VAL_BPB,$CORE_SCORE,$TRAIN_TIME" >> "$RESULTS_FILE"
done

log "=============================================="
log "${SERIES_NAME} Miniseries Complete!"
log "=============================================="
log "Results saved to: $RESULTS_FILE"
echo ""
echo "Results:"
column -t -s',' "$RESULTS_FILE"
