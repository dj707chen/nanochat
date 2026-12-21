#!/bin/bash

# region [Codex] Hold the training compute budget fixed within each group of runs.
# Larger models spend more operations per token, so they generally train on fewer tokens at
# the same budget.
# endregion
LABEL="jan26"

# region [Codex] These roughly logarithmic steps sample a tenfold range of compute.
# The nested loops launch one independent training job for each budget and depth pair.
# endregion
FLOPS_BUDGETS=(
    1e18
    2.15e18
    4.64e18
    1e19
)
DEPTHS=(10 12 14 16 18 20)

# region [Codex] Choose one worker per available GPU.
# Increasing worker count raises aggregate throughput only while data loading and gradient
# communication keep up.
# endregion
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
WANDB_RUN="${WANDB_RUN:-scaling_${LABEL}}"
EVAL_TOKENS=$((100 * 524288))  # [Codex] 52,428,800 validation tokens per evaluation. More tokens reduce sampling noise at added cost.

# region [Codex] Cap OpenMP concurrency per training process.
# Reuse the virtual environment, pretraining shards and tokenizer prepared before this sweep.
# endregion
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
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

# region [Codex] Use the leading CSV fields as a completion record.
# A restart can skip earlier jobs without scanning their full logs. A partial row with the
# same prefix can also match.
# endregion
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

        # region [Codex] Separate checkpoints by compute and depth.
        # The label above separates results directories, but it is absent from this checkpoint
        # tag.
        # endregion
        TAG="scaling_${flops}_d${d}"

        # region [Codex] Reduce simultaneous sequences as the model grows.
        # This trades lower activation memory for more gradient accumulation passes at a fixed
        # global batch size.
        # endregion
        if [ $d -ge 28 ]; then
            DEVICE_BATCH_SIZE_ARG="--device-batch-size=8"
        elif [ $d -ge 20 ]; then
            DEVICE_BATCH_SIZE_ARG="--device-batch-size=16"
        else
            DEVICE_BATCH_SIZE_ARG="--device-batch-size=32"
        fi

        # Record start time
        START_TIME=$(date +%s)

        # region [Codex]
        # Ask the trainer to derive step count from the requested FLOPs and its estimate of
        # FLOPs per token. Rounding to whole updates makes the budget approximate.
        # endregion
        # region [Codex] Keep CORE infrequent and skip sample generation.
        # The timer still includes ordinary validation, startup and the final checkpoint.
        # Inspect the log if tee succeeds but a metric is absent.
        # endregion
        torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_train -- \
            --depth=$d \
            --target-flops=$flops \
            --target-param-data-ratio=-1 \
            --run="${WANDB_RUN}_${TAG}" \
            --model-tag="${TAG}" \
            --eval-tokens=$EVAL_TOKENS \
            --core-metric-every=999999 \
            --core-metric-max-per-task=-1 \
            --sample-every=-1 \
            --save-every=-1 \
            $DEVICE_BATCH_SIZE_ARG \
            2>&1 | tee "$RESULTS_DIR/${TAG}_train.log"

        END_TIME=$(date +%s)
        TRAIN_TIME=$((END_TIME - START_TIME))

        # Extract training stats from the log
        LOG_FILE="$RESULTS_DIR/${TAG}_train.log"

        # region [Codex] Preserve parameter groups separately.
        # An embedding lookup and a dense matrix can store the same number of weights but
        # perform very different amounts of arithmetic per token.
        # endregion
        # region [Codex]
        # Match the start of each padded log row and remove thousands separators before
        # shell arithmetic. The -P expressions below assume a grep implementation with
        # Perl-compatible patterns.
        # endregion
        PARAMS_WTE=$(grep "^wte " "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')
        PARAMS_VE=$(grep "^value_embeds " "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')
        PARAMS_LM=$(grep "^lm_head " "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')
        PARAMS_TRANSFORMER=$(grep "^transformer_matrices " "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')
        PARAMS_SCALARS=$(grep "^scalars " "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')
        PARAMS_TOTAL=$(grep "^total " "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')

        NUM_ITERS=$(grep "Calculated number of iterations" "$LOG_FILE" | tail -1 | sed 's/.*: //' | tr -d ',')
        # region [Codex]
        # Read the global token batch, which already includes all ranks and accumulation
        # passes. Multiplying by the number of GPUs again would overestimate tokens
        # trained.
        # endregion
        BATCH_SIZE=$(grep "Total batch size" "$LOG_FILE" | tail -1 | grep -oP 'Total batch size \K[\d,]+' | tr -d ',')
        TOKENS_TRAINED=$((NUM_ITERS * BATCH_SIZE))
        # Model dim
        MODEL_DIM=$((d * 64))
        # region [Codex]
        # Use the last held-out measurement so each model is compared at the end of its
        # allotted budget, rather than selecting its best intermediate score.
        # endregion
        VAL_BPB=$(grep "Validation bpb:" "$LOG_FILE" | tail -1 | grep -oP '[\d.]+$')

        # Extract CORE score from training log (evaluated on final step)
        CORE_SCORE=$(grep "CORE metric:" "$LOG_FILE" | tail -1 | awk '{print $NF}')
        # region [Codex] Treat this fallback as a missing measurement during analysis.
        # A failed log match can otherwise look like a valid score of zero.
        # endregion
        if [ -z "$CORE_SCORE" ]; then
            log "WARNING: Could not extract CORE score for d=$d"
            CORE_SCORE="0.0"
        fi

        log "  Params: $PARAMS_TOTAL (transformer: $PARAMS_TRANSFORMER), Iters: $NUM_ITERS, Val BPB: $VAL_BPB, CORE: $CORE_SCORE"

        # Append to CSV
        echo "$flops,$d,$MODEL_DIM,$PARAMS_WTE,$PARAMS_VE,$PARAMS_LM,$PARAMS_TRANSFORMER,$PARAMS_SCALARS,$PARAMS_TOTAL,$NUM_ITERS,$TOKENS_TRAINED,$VAL_BPB,$CORE_SCORE,$TRAIN_TIME" >> "$RESULTS_FILE"
    done
done

log "=============================================="
log "Scaling Laws Sweep Complete"
log "=============================================="
log "Results saved to: $RESULTS_FILE"
echo ""
echo "Results:"
column -t -s',' "$RESULTS_FILE"
