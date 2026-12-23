#!/bin/bash
# Run after preparing the training data and tokenizer on this Mac.
set -euo pipefail

LABEL="${LABEL:-mac}"
FLOPS_BUDGETS=(1e14 2.15e14 4.64e14 1e15)
DEPTHS=(2 4 6 8)
WANDB_RUN="${WANDB_RUN:-dummy}"
EVAL_TOKENS=16384

export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
uv sync --locked --inexact
source .venv/bin/activate

RESULTS_DIR="$NANOCHAT_BASE_DIR/scaling_laws_results_${LABEL}"
mkdir -p "$RESULTS_DIR"
RESULTS_FILE="$RESULTS_DIR/results.csv"

# Write CSV header only if file doesn't exist
if [ ! -f "$RESULTS_FILE" ]; then
    echo "flops_budget,depth,model_dim,params_wte,params_value_embeds,params_lm_head,params_transformer,params_scalars,params_total,num_iterations,tokens_trained,val_bpb,core_score,train_time_sec" > "$RESULTS_FILE"
fi

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

# Check if a run already exists in results
run_exists() {
    local flops=$1
    local depth=$2
    grep -q "^${flops},${depth}," "$RESULTS_FILE" 2>/dev/null
}

# =============================================================================
# Main Loop
# =============================================================================

for flops in "${FLOPS_BUDGETS[@]}"; do
    log "=============================================="
    log "Compute budget: $flops FLOPs"
    log "=============================================="

    for d in "${DEPTHS[@]}"; do

        # Skip if already completed
        if run_exists "$flops" "$d"; then
            log "Skipping d=$d at $flops FLOPs (already in results)"
            continue
        fi

        log "Training d=$d at $flops FLOPs..."

        # Unique tag for this run
        TAG="scaling_${flops}_d${d}"

        RUN_NAME=dummy
        if [ "$WANDB_RUN" != dummy ]; then
            RUN_NAME="${WANDB_RUN}_${TAG}"
        fi

        # Record start time
        START_TIME=$(date +%s)

        # Train the model with fixed flops budget
        # The script will auto-calculate num_iterations to hit target_flops
        # CORE eval happens once at the end (999999 ensures only final step)
        python -m scripts.base_train \
            --depth=$d \
            --target-flops=$flops \
            --run="$RUN_NAME" \
            --model-tag="${TAG}" \
            --eval-tokens=$EVAL_TOKENS \
            --core-metric-every=999999 \
            --core-metric-max-per-task=16 \
            --sample-every=-1 \
            --save-every=-1 \
            2>&1 | tee "$RESULTS_DIR/${TAG}_train.log"

        END_TIME=$(date +%s)
        TRAIN_TIME=$((END_TIME - START_TIME))

        # Extract training stats from the log
        LOG_FILE="$RESULTS_DIR/${TAG}_train.log"

        PARAM_COUNTS=$(awk '/^wte |^value_embeds |^lm_head |^transformer_matrices |^scalars |^total / {
            gsub(",", "", $NF); count[$1] = $NF
        } END {
            printf "%s,%s,%s,%s,%s,%s", count["wte"], count["value_embeds"], count["lm_head"], count["transformer_matrices"], count["scalars"], count["total"]
        }' "$LOG_FILE")
        NUM_ITERS=$(awk '/Calculated number of iterations/ {print $NF}' "$LOG_FILE" | tr -d ',')
        TOKENS_TRAINED=$(awk '/Total number of training tokens/ {print $NF}' "$LOG_FILE" | tr -d ',')
        MODEL_DIM=$((d * 64))
        VAL_BPB=$(awk '/Validation bpb:/ {v=$NF} END {print v}' "$LOG_FILE")
        # Extract CORE score from training log (evaluated on final step)
        CORE_SCORE=$(awk '/CORE metric:/ {v=$NF} END {print v}' "$LOG_FILE")
        if [ -z "$CORE_SCORE" ]; then
            log "WARNING: Could not extract CORE score for d=$d"
            CORE_SCORE="0.0"
        fi

        log "  Iters: $NUM_ITERS, Val BPB: $VAL_BPB, CORE: $CORE_SCORE"

        # Append to CSV
        echo "$flops,$d,$MODEL_DIM,$PARAM_COUNTS,$NUM_ITERS,$TOKENS_TRAINED,$VAL_BPB,$CORE_SCORE,$TRAIN_TIME" >> "$RESULTS_FILE"
    done
done

log "=============================================="
log "Scaling Laws Sweep Complete"
log "=============================================="
log "Results saved to: $RESULTS_FILE"
echo ""
echo "Results:"
column -t -s',' "$RESULTS_FILE"
