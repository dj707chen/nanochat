#!/bin/bash
# NOTE: comments tagged "[AI]" were added later to explain the code; untagged comments are the original ones.

# See speedrun.sh for more comments
# Usage: ./miniseries.sh [series_name]
# Example: ./miniseries.sh jan11
# Default series name is today's date (e.g., jan11)
# [AI] WHAT THIS IS: a "miniseries" = train a family of models of increasing size (depths 12..26), all with the
# [AI] same recipe, and record each one's validation loss / CORE score / size in a CSV. Because nanochat has a
# [AI] single scaling dial (depth), plotting results vs. depth shows how quality scales with model size and
# [AI] cost, and checks that hyperparameters tuned on d12 transfer to larger models.
# [AI] Each model is trained "compute-optimally": no --num-iterations is given, so base_train falls back to its
# [AI] default --target-param-data-ratio (tokens trained / scaling parameters), meaning bigger models
# [AI] automatically train on proportionally more tokens. The batch size is also auto-chosen by base_train.
# [AI] Requires a multi-GPU node (default 8 GPUs); the models are trained sequentially, one at a time.

# [AI] one CPU thread per process (OpenMP/BLAS); with 8 GPU processes this avoids CPU oversubscription
export OMP_NUM_THREADS=1
# [AI] cache root for datasets, tokenizer, checkpoints, and (below) this series' results
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR

# Setup (skip with SKIP_SETUP=1)
# [AI] Setup is expensive (it downloads ~1000 data shards), so re-runs can skip it with SKIP_SETUP=1.
# [AI] `[ -z "$VAR" ]` is true when VAR is unset or empty.
if [ -z "$SKIP_SETUP" ]; then
    # uv
    # [AI] uv = fast Python package manager: install if missing, create .venv if missing, install the GPU
    # [AI] dependency group ("--extra gpu" = CUDA PyTorch etc.), then activate the venv so `python` is the project's.
    command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    [ -d ".venv" ] || uv venv
    uv sync --extra gpu
    source .venv/bin/activate

    # Tokenizer, download 1000 shards for pretraining
    # (probably this can be reduced but it's tricky to determine the exact right number, TODO).
    # [AI] (Each shard is a ~250M-character parquet file, downloaded by a small parallel worker pool; 1000 shards
    # [AI] is a generous upper bound so that even the biggest model in the series never runs out of data.)
    # [AI] tok_train flags: --max-chars = stop after 2B characters of text; --vocab-size = number of tokens in
    # [AI] the learned BPE vocabulary (32768 = 2**15). Both equal the script defaults, spelled out here so the
    # [AI] series stays reproducible even if the defaults change.
    python -m nanochat.dataset -n 1000
    python -m scripts.tok_train --max-chars=2000000000 --vocab-size=32768
else
    # [AI] Setup skipped: we still need the venv active so `python` / `torchrun` use the project environment.
    source .venv/bin/activate
fi

# Series name: from arg, env var, or default to today's date (e.g., jan11)
# [AI] Shell parameter expansion: ${1:-X} = first CLI arg, else X; X is ${SERIES_NAME:-Y} = env var, else Y;
# [AI] Y = today's date such as "dec21" (`date +%b%d` gives "Dec21", then `tr` lowercases it).
SERIES_NAME="${1:-${SERIES_NAME:-$(date +%b%d | tr '[:upper:]' '[:lower:]')}}"
# Depths to train (the "miniseries")
# [AI] (bash array) Depth = number of Transformer layers; model width = depth * 64, so this sweeps
# [AI] widths 768 -> 1664 at a fixed recipe.
DEPTHS=(12 14 16 18 20 22 24 26)
# Hardware
# [AI] number of GPUs (= torchrun worker processes); override with e.g. NPROC_PER_NODE=4
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
# Logging
# [AI] wandb run-name prefix (see speedrun.sh); "_d<depth>" is appended per model below
WANDB_RUN="${WANDB_RUN:-${SERIES_NAME}_miniseries}"

# [AI] where logs and the summary CSV go. The CSV is only appended to, so an interrupted series keeps its rows.
RESULTS_DIR="$NANOCHAT_BASE_DIR/${SERIES_NAME}_miniseries_results"
mkdir -p "$RESULTS_DIR"
RESULTS_FILE="$RESULTS_DIR/results.csv"

# Write CSV header only if file doesn't exist
if [ ! -f "$RESULTS_FILE" ]; then
    echo "depth,model_dim,num_params,num_scaling_params,num_iterations,tokens_trained,param_data_ratio,val_bpb,core_score,train_time_sec" > "$RESULTS_FILE"
fi

# [AI] tiny helper that prefixes a timestamp to progress messages
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

log "=============================================="
log "${SERIES_NAME} Miniseries Training"
log "=============================================="

# [AI] -----------------------------------------------------------------------------
# [AI] Main loop: for each depth, train one model with torchrun, then scrape its log to fill one CSV row.
for d in "${DEPTHS[@]}"; do
    log "Training d=$d..."

    # [AI] TAG names this model's checkpoint directory and its log file
    TAG="${SERIES_NAME}_miniseries_d${d}"
    # [AI] wall-clock timing in epoch seconds, used for the train_time_sec column
    START_TIME=$(date +%s)

    # Reduce --device-batch-size to avoid OOM at larger depths
    # [AI] --device-batch-size = sequences per GPU per forward/backward pass. Activation memory grows with both
    # [AI] batch size and model size, so larger models get a smaller value (32 -> 16 -> 8) to avoid CUDA
    # [AI] out-of-memory errors. The total batch per optimizer step is unaffected: base_train makes up the
    # [AI] difference with gradient accumulation (more micro-batches per step; slower per step, same math).
    if [ $d -ge 28 ]; then
        DEVICE_BATCH_SIZE_ARG="--device-batch-size=8"
    elif [ $d -ge 20 ]; then
        DEVICE_BATCH_SIZE_ARG="--device-batch-size=16"
    else
        DEVICE_BATCH_SIZE_ARG="--device-batch-size=32"
    fi

    # [AI] torchrun launches NPROC_PER_NODE processes (one per GPU) for DDP data-parallel training:
    # [AI]   --standalone                       single-node mode, no external rendezvous setup needed
    # [AI]   --nproc_per_node=$NPROC_PER_NODE   number of GPU processes
    # [AI]   -m scripts.base_train --           run the module; args after "--" go to base_train
    # [AI] base_train flags:
    # [AI]   --depth=$d                      model size (layers; width = 64 * depth)
    # [AI]   --run="${WANDB_RUN}_d${d}"      wandb run name for this model
    # [AI]   --model-tag="${TAG}"            checkpoint directory name, so models don't overwrite each other
    # [AI]   --core-metric-every=999999      evaluate the CORE benchmark every N steps; N exceeds any run length,
    # [AI]                                   so it happens only once, at the final step
    # [AI]   --core-metric-max-per-task=-1   use ALL examples of each CORE task (-1 = no cap) for a precise score
    # [AI]   --sample-every=-1               never generate text samples during training
    # [AI]   --save-every=-1                 no intermediate checkpoints; only save at the end
    # [AI]   $DEVICE_BATCH_SIZE_ARG          the per-GPU batch size chosen above
    # [AI] `2>&1 | tee FILE` merges stderr into stdout, shows it live AND saves it to a log file. We parse that
    # [AI] log afterwards to get the metrics, so base_train's log format is effectively an interface here.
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

    # Extract stats from log
    # [AI] Each grep takes the LAST matching log line (`tail -1`) and pulls the number out with grep -oP
    # [AI] (PCRE regex, "only matching"; this needs GNU grep, the default macOS grep lacks -P).
    # [AI] `tr -d ','` strips thousands separators so the value is a plain integer.
    # [AI] NUM_PARAMS = total parameters; NUM_SCALING_PARAMS = the subset (transformer matrices + lm_head) on which
    # [AI] the data:param ratio is defined; NUM_ITERS = the optimizer step count base_train computed.
    LOG_FILE="$RESULTS_DIR/${TAG}_train.log"
    NUM_PARAMS=$(grep "Number of parameters:" "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | head -1 | tr -d ',')
    NUM_SCALING_PARAMS=$(grep "Number of parameters:" "$LOG_FILE" | tail -1 | grep -oP 'scaling: [\d,]+' | grep -oP '[\d,]+' | tr -d ',')
    NUM_ITERS=$(grep "Calculated number of iterations" "$LOG_FILE" | tail -1 | sed 's/.*: //' | tr -d ',')
    # [AI] tokens trained = steps * tokens per step. This hard-codes 524,288 (2**19) tokens per step, which is only
    # [AI] right if base_train's auto-chosen batch size was that value (scaling_laws.sh reads it from the log).
    TOKENS_TRAINED=$((NUM_ITERS * 524288))
    # [AI] tokens per scaling parameter (Chinchilla's rule of thumb is ~20); computed in python because bash
    # [AI] has no floating-point arithmetic
    PARAM_DATA_RATIO=$(python -c "print(f'{$TOKENS_TRAINED / $NUM_SCALING_PARAMS:.2f}')")
    # [AI] width of the model = depth * aspect-ratio (64 by default)
    MODEL_DIM=$((d * 64))
    VAL_BPB=$(grep "Validation bpb:" "$LOG_FILE" | tail -1 | grep -oP '[\d.]+$')
    CORE_SCORE=$(grep "CORE metric:" "$LOG_FILE" | tail -1 | awk '{print $NF}')

    # [AI] CORE_SCORE is empty if the eval did not run or parse; write 0.0 so the CSV stays well-formed
    if [ -z "$CORE_SCORE" ]; then
        CORE_SCORE="0.0"
    fi

    log "  d=$d: params=$NUM_PARAMS, scaling=$NUM_SCALING_PARAMS, ratio=$PARAM_DATA_RATIO, bpb=$VAL_BPB, CORE=$CORE_SCORE, time=${TRAIN_TIME}s"

    # Append to CSV
    # [AI] (column order matches the header written near the top)
    echo "$d,$MODEL_DIM,$NUM_PARAMS,$NUM_SCALING_PARAMS,$NUM_ITERS,$TOKENS_TRAINED,$PARAM_DATA_RATIO,$VAL_BPB,$CORE_SCORE,$TRAIN_TIME" >> "$RESULTS_FILE"
done

log "=============================================="
log "${SERIES_NAME} Miniseries Complete!"
log "=============================================="
log "Results saved to: $RESULTS_FILE"
echo ""
echo "Results:"
# [AI] pretty-print the CSV as aligned columns (-t = table, -s',' = split fields on commas)
column -t -s',' "$RESULTS_FILE"
