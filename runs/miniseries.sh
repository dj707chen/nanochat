#!/bin/bash

# region [Codex] Compare successively larger models on a CUDA node.
# Each depth trains from scratch, shares the same tokenizer and data, and receives a separate
# checkpoint tag.
# endregion
# Usage: ./miniseries.sh [series_name]
# Example: ./miniseries.sh jan11
# Default series name is today's date (e.g., jan11)

# region [Codex] One process per GPU already provides CPU parallelism.
# Cap OpenMP threads per process so the workers do not each try to occupy all host cores.
# endregion
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR

# region [Codex] Skip setup only when this cache already has compatible data and tokenizer files.
# Any nonempty SKIP_SETUP value takes the reuse branch and avoids a large network transfer.
# endregion
if [ -z "$SKIP_SETUP" ]; then
    # uv
    command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    [ -d ".venv" ] || uv venv
    uv sync --extra gpu
    source .venv/bin/activate

    # region [Codex] Download the training pool once for all depths.
    # BPE reads only up to its character budget, so adding shards for the larger models need
    # not increase vocabulary training time.
    # endregion
    python -m nanochat.dataset -n 1000
    python -m scripts.tok_train --max-chars=2000000000 --vocab-size=32768
else
    source .venv/bin/activate
fi

# Series name: from arg, env var, or default to today's date (e.g., jan11)
SERIES_NAME="${1:-${SERIES_NAME:-$(date +%b%d | tr '[:upper:]' '[:lower:]')}}"
# region [Codex] Increasing depth also increases width in base_train.
# The resulting matrix work grows faster than the layer count, and the trainer chooses a
# separate token budget for each model.
# endregion
DEPTHS=(12 14 16 18 20 22 24 26)
# Hardware
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
# Logging
WANDB_RUN="${WANDB_RUN:-${SERIES_NAME}_miniseries}"

RESULTS_DIR="$NANOCHAT_BASE_DIR/${SERIES_NAME}_miniseries_results"
mkdir -p "$RESULTS_DIR"
RESULTS_FILE="$RESULTS_DIR/results.csv"

# region [Codex] A series can append to an existing CSV.
# There is no skip check in the loop, so repeating a series name can add duplicate rows and
# reuse log and checkpoint names.
# endregion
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

    # region [Codex]
    # This wall clock spans all workers, model setup, compilation, evaluation and
    # checkpoint I/O. It is a different measurement from the trainer's steady-state step
    # timings.
    # endregion
    TAG="${SERIES_NAME}_miniseries_d${d}"
    START_TIME=$(date +%s)

    # region [Codex] Activations grow with both width and depth.
    # Fewer rows per device reduce peak memory. The trainer accumulates gradients across more
    # passes if needed to reach the token batch.
    # endregion
    if [ $d -ge 28 ]; then
        DEVICE_BATCH_SIZE_ARG="--device-batch-size=8"
    elif [ $d -ge 20 ]; then
        DEVICE_BATCH_SIZE_ARG="--device-batch-size=16"
    else
        DEVICE_BATCH_SIZE_ARG="--device-batch-size=32"
    fi

    # region [Codex] A very long CORE interval normally leaves only the final evaluation.
    # Disable periodic sampling and intermediate saves to reduce work between updates. tee
    # retains a log for the CSV parser.
    # endregion
    torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_train -- \
        --depth=$d \
        --run="${WANDB_RUN}_d${d}" \
        --model-tag="${TAG}" \
        --core-metric-every=999999 \
        --core-metric-max-per-task=-1 \
        --sample-every=-1 \
        --save-every=-1 \
        $DEVICE_BATCH_SIZE_ARG \
        2>&1 | tee "$RESULTS_DIR/${TAG}_train.log"

    END_TIME=$(date +%s)
    TRAIN_TIME=$((END_TIME - START_TIME))

    # region [Codex] The parser assumes an older log layout and GNU grep's -P option.
    # Check fields against the trainer's parameter table before analysis, especially when
    # running on macOS.
    # endregion
    LOG_FILE="$RESULTS_DIR/${TAG}_train.log"
    NUM_PARAMS=$(grep "Number of parameters:" "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | head -1 | tr -d ',')
    NUM_SCALING_PARAMS=$(grep "Number of parameters:" "$LOG_FILE" | tail -1 | grep -oP 'scaling: [\d,]+' | grep -oP '[\d,]+' | tr -d ',')
    NUM_ITERS=$(grep "Calculated number of iterations" "$LOG_FILE" | tail -1 | sed 's/.*: //' | tr -d ',')
    # region [Codex] This estimate assumes 524,288 tokens per update.
    # The trainer now chooses batch size per run, so compare this value with its logged total
    # before interpreting the ratio.
    # endregion
    TOKENS_TRAINED=$((NUM_ITERS * 524288))
    PARAM_DATA_RATIO=$(python -c "print(f'{$TOKENS_TRAINED / $NUM_SCALING_PARAMS:.2f}')")
    MODEL_DIM=$((d * 64))
    VAL_BPB=$(grep "Validation bpb:" "$LOG_FILE" | tail -1 | grep -oP '[\d.]+$')
    CORE_SCORE=$(grep "CORE metric:" "$LOG_FILE" | tail -1 | awk '{print $NF}')

    # region [Codex] A missing measurement is recorded as zero.
    # The training log distinguishes this case from a real score of zero.
    # endregion
    if [ -z "$CORE_SCORE" ]; then
        CORE_SCORE="0.0"
    fi

    log "  d=$d: params=$NUM_PARAMS, scaling=$NUM_SCALING_PARAMS, ratio=$PARAM_DATA_RATIO, bpb=$VAL_BPB, CORE=$CORE_SCORE, time=${TRAIN_TIME}s"

    # region [Codex]
    # Append after every run so an interruption does not discard previously collected
    # measurements.
    # endregion
    echo "$d,$MODEL_DIM,$NUM_PARAMS,$NUM_SCALING_PARAMS,$NUM_ITERS,$TOKENS_TRAINED,$PARAM_DATA_RATIO,$VAL_BPB,$CORE_SCORE,$TRAIN_TIME" >> "$RESULTS_FILE"
done

log "=============================================="
log "${SERIES_NAME} Miniseries Complete!"
log "=============================================="
log "Results saved to: $RESULTS_FILE"
echo ""
echo "Results:"
column -t -s',' "$RESULTS_FILE"
