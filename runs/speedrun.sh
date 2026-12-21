#!/bin/bash
# NOTE: comments tagged "[AI]" were added later to explain the code; untagged comments are the original ones.

# This script is configured to train your own GPT-2 grade LLM (pretraining + finetuning)
# It is designed to run on a blank 8XH100 GPU node and takes approximately 1.5 hours to complete.

# 1) Example launch (simplest):
# bash runs/speedrun.sh
# 2) Example launch in a screen session (because the run takes ~1.5 hours):
# screen -L -Logfile runs/speedrun.log -S speedrun bash runs/speedrun.sh
# 3) Example launch with wandb logging, but see below for setting up wandb first:
# WANDB_RUN=speedrun screen -L -Logfile runs/speedrun.log -S speedrun bash runs/speedrun.sh

# [AI] -----------------------------------------------------------------------------
# [AI] OVERVIEW (for newcomers): this is the "speedrun": the full pipeline end to end under a fixed hardware
# [AI] and time budget (one node with 8 H100 GPUs, ~1.5 hours), with the goal of reaching "GPT-2 grade"
# [AI] quality. The stages are:
# [AI]   1. setup   : Python environment + cache directory
# [AI]   2. tokenizer: download text data, learn a BPE vocabulary, evaluate it
# [AI]   3. base model (pretraining): predict-the-next-token on web text across 8 GPUs
# [AI]   4. SFT: finetune on conversation data so the model behaves like a chat assistant
# [AI] `screen` (in the examples above) keeps the job alive if your SSH connection drops;
# [AI] -L -Logfile saves the terminal output to a file and -S names the session.

# Default intermediate artifacts directory is in ~/.cache/nanochat
# [AI] OMP_NUM_THREADS=1 limits the CPU threads each process spawns (OpenMP/BLAS). With 8 training processes
# [AI] (one per GPU) plus data loading, letting each one spawn a thread per core would oversubscribe the CPUs
# [AI] and slow things down; the heavy math runs on the GPU anyway.
export OMP_NUM_THREADS=1
# [AI] NANOCHAT_BASE_DIR: root of the cache where dataset shards, tokenizer, checkpoints and reports live.
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR

# -----------------------------------------------------------------------------
# Python venv setup with uv

# install uv (if not already installed)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# create a .venv local virtual environment (if it doesn't exist)
[ -d ".venv" ] || uv venv
# install the repo dependencies
# [AI] "--extra gpu" selects the optional dependency group (declared in pyproject.toml) that installs the
# [AI] CUDA build of PyTorch and other GPU-only packages; the CPU demo script uses "--extra cpu" instead.
uv sync --extra gpu
# activate venv so that `python` uses the project's venv instead of system python
source .venv/bin/activate

# -----------------------------------------------------------------------------
# wandb setup
# If you wish to use wandb for logging (it's nice!, recommended).
# 1) Make sure to first log in to wandb, e.g. run:
#    `wandb login`
# 2) Set the WANDB_RUN environment variable when running this script, e.g.:
#    `WANDB_RUN=d26 bash speedrun.sh`
# [AI] (wandb = Weights & Biases, a hosted dashboard for loss curves and metrics. WANDB_RUN is simply the name
# [AI] the run will have there; the variable is passed to the training scripts via --run below.)
if [ -z "$WANDB_RUN" ]; then
    # by default use "dummy" : it's handled as a special case, skips logging to wandb
    WANDB_RUN=dummy
fi

# -----------------------------------------------------------------------------
# Tokenizer

# Download the first ~2B characters of pretraining dataset
# each data shard is ~250M chars
# so we download 2e9 / 250e6 = 8 data shards at this point
# each shard is ~100MB of text (compressed), so this is about ~800MB of data on disk
# look at dev/repackage_data_reference.py for details on how this data was prepared
# [AI] (-n = number of training shards. Downloads run in parallel with a small worker pool, 4 by default,
# [AI] adjustable with -w. The validation shard is always fetched in addition.)
python -m nanochat.dataset -n 8
# Immediately also kick off downloading more shards in the background while tokenizer trains
# Approximately 150 shards are needed for GPT-2 capability pretraining, add 20 for padding.
# The maximum total number of shards available in the entire dataset is 6542.
# [AI] The trailing "&" runs the download as a background job so the tokenizer training below (which only
# [AI] needs the first 8 shards) can overlap with it; `$!` captures the background job's process id so we can
# [AI] `wait` for it later. This hides the download time behind CPU-bound tokenizer work.
python -m nanochat.dataset -n 170 &
DATASET_DOWNLOAD_PID=$!
# train the tokenizer with vocab size 2**15 = 32768 on ~2B characters of data
# [AI] (no flags: --vocab-size defaults to 32768 and --max-chars to 2 billion characters. A tokenizer maps text
# [AI] to integer ids; a larger vocabulary means fewer tokens per text but a bigger embedding table.)
python -m scripts.tok_train
# evaluate the tokenizer (report compression ratio etc.)
python -m scripts.tok_eval

# -----------------------------------------------------------------------------
# Base model (pretraining)
# [AI] Block until the background download finishes: pretraining needs all ~170 shards on disk.
echo "Waiting for dataset download to complete..."
wait $DATASET_DOWNLOAD_PID

# d24 model (slightly undertrained to beat GPT-2 => decrease data:params ratio from compute optimal 10.5 (default) to 8)
#[AI] 
# [AI] torchrun launches several copies of the script (one process per GPU) and wires them together for
# [AI] DDP (DistributedDataParallel): every GPU holds a full copy of the model, processes different data, and
# [AI] gradients are averaged across GPUs after each step so all copies stay identical.
# [AI]   --standalone          single-node mode: torchrun sets up its own rendezvous (no cluster config needed)
# [AI]   --nproc_per_node=8    start 8 processes = 8 GPUs on this machine. Must match the GPU count you have.
# [AI]   -m scripts.base_train run the module scripts/base_train.py
# [AI]   --                    everything after this is passed to base_train itself rather than to torchrun
# [AI] base_train flags:
# [AI]   --depth=24            24 Transformer layers; width and parameter count are derived from depth
# [AI]                         (model_dim = depth * 64 by default), so "d24" names the model size.
# [AI]   --target-param-data-ratio=8
# [AI]                         how long to train, expressed as tokens-seen / parameters. The script computes the
# [AI]                         number of steps so that total training tokens = 8 * (scaling parameters).
# [AI]                         The default is higher (see comment above), i.e. a compute-optimal budget; using
# [AI]                         8 deliberately trains a bit less than optimal to shorten the run. Fewer tokens =
# [AI]                         shorter wall-clock time at the cost of some quality.
# [AI]   --device-batch-size=16 sequences per GPU per forward/backward pass (default 32). It bounds GPU memory:
# [AI]                         activation memory scales with it, so a bigger model needs a smaller value to
# [AI]                         avoid out-of-memory. The total batch size (in tokens) is chosen automatically;
# [AI]                         if it is larger than 8 GPUs * 16 * seq-len, the remainder is made up by gradient
# [AI]                         accumulation (several micro-batches per optimizer step), which changes speed
# [AI]                         but not the math.
# [AI]   --fp8                 train the large matrix multiplications in 8-bit floating point (FP8), which
# [AI]                         H100-class GPUs execute much faster than BF16. Needs an H100 or newer (help text
# [AI]                         says H100+); without CUDA the script warns and ignores it. Tiny layers stay in BF16.
# [AI]                         Evaluation temporarily switches back to BF16.
# [AI]   --run=$WANDB_RUN      wandb run name ("dummy" = no logging)
torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- --depth=24 --target-param-data-ratio=8 --device-batch-size=16 --fp8 --run=$WANDB_RUN
# evaluate the model: CORE metric, BPB on train/val, and draw samples
# [AI] CORE = an average over a suite of standard few-shot benchmark tasks (used to compare against GPT-2);
# [AI] BPB = bits per byte of held-out text, a tokenizer-independent loss measure. Run on all 8 GPUs again;
# [AI] --device-batch-size=16 is the per-GPU batch for the BPB evaluation (default 32), keeping memory modest.
torchrun --standalone --nproc_per_node=8 -m scripts.base_eval -- --device-batch-size=16

# -----------------------------------------------------------------------------
# SFT (teach the model conversation special tokens, tool use, multiple choice)

# run SFT and eval the model
# [AI] SFT = supervised finetuning on a mixture of conversation datasets. It starts from the latest base
# [AI] checkpoint and inherits its sequence length, batch sizes and learning rates, hence few flags are needed.
# [AI] Only --run is given (wandb name). Same torchrun/DDP setup as above.
torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft -- --run=$WANDB_RUN
# [AI] Evaluate the chat model on the chat benchmark tasks. -i sft = load the model from the "sft" stage
# [AI] (the other option is "rl"). Run across 8 GPUs to speed it up.
torchrun --standalone --nproc_per_node=8 -m scripts.chat_eval -- -i sft

# chat with the model over CLI! Leave out the -p to chat interactively
# python -m scripts.chat_cli -p "Why is the sky blue?"
