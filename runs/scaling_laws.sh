#!/bin/bash
# NOTE: comments tagged "[AI]" were added later to explain the code; untagged comments are the original ones.

# [AI] WHAT THIS IS: a scaling-law sweep. A "scaling law" describes how a model's loss improves as you spend
# [AI] more compute. To measure it we use the isoFLOP method: pick a fixed compute budget (total training FLOPs,
# [AI] floating-point operations), then train several models of DIFFERENT sizes (depths), each for just enough
# [AI] steps that it uses exactly that budget (small model -> many tokens, big model -> few tokens). Plotting
# [AI] final validation loss vs. model size for one budget gives a U-shaped curve whose minimum is the
# [AI] compute-optimal model size for that budget; repeating for several budgets gives the optimal
# [AI] parameters/tokens as a function of compute (the data behind nanochat's --target-param-data-ratio).
# [AI] Output: one CSV row per (budget, depth) run, plus a full training log per run.
# [AI] Assumes the venv already exists (see speedrun.sh) and the dataset + tokenizer are already prepared.

# [AI] name of this sweep; used in the wandb run name and results directory so different sweeps don't collide
LABEL="jan26"

# [AI] Compute budgets (training FLOPs per run) to sweep, roughly evenly spaced in log10:
# [AI] 1e18 * 10^(1/3) = 2.15e18, * 10^(1/3) again = 4.64e18, and so on, i.e. 3 budgets per decade.
FLOPS_BUDGETS=(
    1e18
    2.15e18
    4.64e18
    1e19
)
# [AI] Model depths (layers) tried at EVERY budget; width = depth * 64. The full grid is len(FLOPS_BUDGETS) x
# [AI] len(DEPTHS) runs, executed one after another.
DEPTHS=(10 12 14 16 18 20)

# [AI] number of GPUs / torchrun processes (override via env var, e.g. NPROC_PER_NODE=4)
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
# [AI] wandb run-name prefix; the per-run tag is appended further below
WANDB_RUN="${WANDB_RUN:-scaling_${LABEL}}"
EVAL_TOKENS=$((100 * 524288))  # ~100M tokens for final eval (default is ~10M)
# [AI] (a bigger validation set -> a less noisy val_bpb, which matters when fitting curves to the results;
# [AI] 524288 = 2**19 tokens is the reference batch size, so this is 100 such batches)

# [AI] one CPU thread per process (OpenMP/BLAS) to avoid CPU oversubscription with one process per GPU
export OMP_NUM_THREADS=1
# [AI] cache root (dataset, tokenizer, checkpoints); `${VAR:-default}` keeps a value already set in the env
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
# [AI] activate the project's virtualenv so `python`/`torchrun` resolve to it
source .venv/bin/activate

# [AI] results location: one CSV (appended to as runs finish) plus one training log per run
RESULTS_DIR="$NANOCHAT_BASE_DIR/scaling_laws_results_${LABEL}"
mkdir -p "$RESULTS_DIR"
RESULTS_FILE="$RESULTS_DIR/results.csv"

# Write CSV header only if file doesn't exist
# [AI] Columns: params_* break the parameter count into parts (token embedding, "value embeddings", output head,
# [AI] transformer-block matrices, small scalars, total), since which parameters you count changes the fitted
# [AI] scaling law; tokens_trained = iterations * batch size; train_time_sec = wall-clock for the whole run.
if [ ! -f "$RESULTS_FILE" ]; then
    echo "flops_budget,depth,model_dim,params_wte,params_value_embeds,params_lm_head,params_transformer,params_scalars,params_total,num_iterations,tokens_trained,val_bpb,core_score,train_time_sec" > "$RESULTS_FILE"
fi

# [AI] tiny helper that prefixes a timestamp to progress messages
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

# Check if a run already exists in results
# [AI] This makes the sweep resumable: if the script is killed and restarted, finished (budget, depth)
# [AI] pairs are found in the CSV and skipped. `grep -q` = quiet, only the exit status matters;
# [AI] the pattern anchors on "^flops,depth," i.e. the first two CSV columns.
run_exists() {
    local flops=$1
    local depth=$2
    grep -q "^${flops},${depth}," "$RESULTS_FILE" 2>/dev/null
}

# =============================================================================
# Main Loop
# =============================================================================

# [AI] Outer loop over compute budgets, inner loop over model depths (= the isoFLOP profile for one budget).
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

        # Reduce --device-batch-size to avoid OOM at larger depths
        # [AI] --device-batch-size = sequences per GPU per forward/backward pass. Activation memory grows with batch
        # [AI] size and model size, so bigger models get smaller values (32 -> 16 -> 8) to avoid CUDA out-of-memory.
        # [AI] The total batch per optimizer step is unaffected: base_train compensates with gradient accumulation.
        if [ $d -ge 28 ]; then
            DEVICE_BATCH_SIZE_ARG="--device-batch-size=8"
        elif [ $d -ge 20 ]; then
            DEVICE_BATCH_SIZE_ARG="--device-batch-size=16"
        else
            DEVICE_BATCH_SIZE_ARG="--device-batch-size=32"
        fi

        # Record start time
        START_TIME=$(date +%s)

        # Train the model with fixed flops budget
        # The script will auto-calculate num_iterations to hit target_flops
        # CORE eval happens once at the end (999999 ensures only final step)
        # [AI] torchrun launches NPROC_PER_NODE processes (one per GPU) for DDP data-parallel training:
        # [AI]   --standalone                       single-node mode, no external rendezvous setup needed
        # [AI]   --nproc_per_node=$NPROC_PER_NODE   number of GPU processes
        # [AI]   -m scripts.base_train --           run the module; args after "--" go to base_train
        # [AI] base_train flags:
        # [AI]   --depth=$d                     model size (layers; width = 64 * depth)
        # [AI]   --target-flops=$flops          train for as many steps as needed to spend this many total FLOPs:
        # [AI]                                  num_iterations = target_flops / (flops_per_token * tokens_per_step)
        # [AI]   --target-param-data-ratio=-1   disable the other "how long to train" rule (tokens per parameter), so
        # [AI]                                  that the FLOPs budget alone sets the run length
        # [AI]   --run="${WANDB_RUN}_${TAG}"    wandb run name for this run
        # [AI]   --model-tag="${TAG}"           checkpoint directory name, so runs don't overwrite each other
        # [AI]   --eval-tokens=$EVAL_TOKENS     tokens used for the validation-loss evaluation (set at top of file)
        # [AI]   --core-metric-every=999999     CORE benchmark every N steps; N > run length -> final step only
        # [AI]   --core-metric-max-per-task=-1  use all examples of each CORE task (-1 = no cap)
        # [AI]   --sample-every=-1              no text sampling during training
        # [AI]   --save-every=-1                no intermediate checkpoints
        # [AI]   $DEVICE_BATCH_SIZE_ARG         per-GPU batch size chosen above
        # [AI] `2>&1 | tee FILE` merges stderr into stdout, shows it live AND saves it to a log we parse below.
        # [AI] (Total batch size is not passed: base_train auto-picks one that grows with model size.)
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

        # [AI] All values below are scraped from the training log: `grep` finds the line, `tail -1` keeps the last
        # [AI] match, `grep -oP` (PCRE; needs GNU grep, not the default macOS grep) extracts the number, and
        # [AI] `tr -d ','` removes thousands separators.
        # Extract training stats from the log
        LOG_FILE="$RESULTS_DIR/${TAG}_train.log"

        # Extract detailed parameter counts (for scaling law analysis with different conventions)
        # Note: the log format is padded, e.g. "wte                     : 25,165,824"
        # so we grep for "^key " (key at start of line followed by space) to avoid false matches
        PARAMS_WTE=$(grep "^wte " "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')
        PARAMS_VE=$(grep "^value_embeds " "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')
        PARAMS_LM=$(grep "^lm_head " "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')
        PARAMS_TRANSFORMER=$(grep "^transformer_matrices " "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')
        PARAMS_SCALARS=$(grep "^scalars " "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')
        PARAMS_TOTAL=$(grep "^total " "$LOG_FILE" | tail -1 | grep -oP '[\d,]+' | tr -d ',')

        NUM_ITERS=$(grep "Calculated number of iterations" "$LOG_FILE" | tail -1 | sed 's/.*: //' | tr -d ',')
        # Extract actual batch size from log (auto-computed, varies by model size)
        # [AI] (\K in the regex discards everything matched before it, keeping just the number)
        BATCH_SIZE=$(grep "Total batch size" "$LOG_FILE" | tail -1 | grep -oP 'Total batch size \K[\d,]+' | tr -d ',')
        # [AI] total training tokens = optimizer steps * tokens per step (the actual batch size, read from the log)
        TOKENS_TRAINED=$((NUM_ITERS * BATCH_SIZE))
        # Model dim
        # [AI] width = depth * aspect-ratio (64 by default)
        MODEL_DIM=$((d * 64))
        # Val BPB from final eval
        VAL_BPB=$(grep "Validation bpb:" "$LOG_FILE" | tail -1 | grep -oP '[\d.]+$')

        # Extract CORE score from training log (evaluated on final step)
        CORE_SCORE=$(grep "CORE metric:" "$LOG_FILE" | tail -1 | awk '{print $NF}')
        # [AI] empty if the CORE eval did not run or parse; record 0.0 so the CSV stays well-formed
        if [ -z "$CORE_SCORE" ]; then
            log "WARNING: Could not extract CORE score for d=$d"
            CORE_SCORE="0.0"
        fi

        log "  Params: $PARAMS_TOTAL (transformer: $PARAMS_TRANSFORMER), Iters: $NUM_ITERS, Val BPB: $VAL_BPB, CORE: $CORE_SCORE"

        # Append to CSV
        # [AI] (column order matches the CSV header at the top)
        echo "$flops,$d,$MODEL_DIM,$PARAMS_WTE,$PARAMS_VE,$PARAMS_LM,$PARAMS_TRANSFORMER,$PARAMS_SCALARS,$PARAMS_TOTAL,$NUM_ITERS,$TOKENS_TRAINED,$VAL_BPB,$CORE_SCORE,$TRAIN_TIME" >> "$RESULTS_FILE"
    done
done

log "=============================================="
log "Scaling Laws Sweep Complete"
log "=============================================="
log "Results saved to: $RESULTS_FILE"
echo ""
echo "Results:"
# [AI] pretty-print the CSV as aligned columns (-t = table, -s',' = split on commas)
column -t -s',' "$RESULTS_FILE"
