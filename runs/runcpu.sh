#!/bin/bash
# NOTE: comments tagged "[AI]" were added later to explain the code; untagged comments are the original ones.

# Showing an example run for exercising some of the code paths on the CPU (or MPS on Macbooks)
# This script was last updated/tuned on Jan 17, 2026.

# Run as:
# bash runs/runcpu.sh

# NOTE: Training LLMs requires GPU compute and $$$. You will not get far on your Macbook.
# Think of this run as educational/fun demo, not something you should expect to work well.
# You may also want to run this script manually and one by one, copy pasting commands into your terminal.

# [AI] -----------------------------------------------------------------------------
# [AI] OVERVIEW (for newcomers): the whole LLM pipeline in miniature, in 4 stages:
# [AI]   (1) tokenizer: learn how to chop text into integer "tokens" (a vocabulary of sub-word pieces)
# [AI]   (2) pretraining ("base" model): learn to predict the next token on lots of raw web text
# [AI]   (3) SFT (supervised finetuning): teach the base model a chat format using example conversations
# [AI]   (4) chat: talk to the result
# [AI] The "real" GPU version of this pipeline is runs/speedrun.sh; this file is the same flow, shrunk
# [AI] so that it fits on a laptop (a tiny model, short context, few steps).

# all the setup stuff
# [AI] NANOCHAT_BASE_DIR is the cache root where every artifact lands: downloaded dataset shards, the trained
# [AI] tokenizer, model checkpoints, eval reports. All python modules read this env var to find things.
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR
# [AI] uv is a fast Python package/venv manager. Install it only if the `uv` command is not found.
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# [AI] Create a project-local virtual environment (an isolated Python install) unless one already exists.
[ -d ".venv" ] || uv venv
# [AI] Install dependencies from pyproject.toml. "--extra cpu" selects the optional dependency group
# [AI] for CPU/MPS PyTorch builds (the GPU script uses "--extra gpu" which pulls CUDA builds instead).
uv sync --extra cpu
# [AI] Activate the venv so that `python` below resolves to the project's interpreter.
source .venv/bin/activate

# [AI] WANDB_RUN is the run name for Weights & Biases (wandb), an online experiment-tracking dashboard.
# [AI] If you did not set it in your environment, use the special name "dummy", which tells the training
# [AI] scripts to skip wandb logging entirely (so no account/login is needed).
if [ -z "$WANDB_RUN" ]; then
    WANDB_RUN=dummy
fi

# train tokenizer on ~2B characters (~34 seconds on my MacBook Pro M3 Max)
# [AI] Tokenizer step: a Byte-Pair-Encoding (BPE) tokenizer is trained on raw text. Models never see text,
# [AI] only integer token ids, so the tokenizer sets the vocabulary and how efficiently text is compressed.
# [AI] `nanochat.dataset -n 8` downloads 8 training shards (parquet files of text, each roughly 250M characters,
# [AI] so 8 shards ~ 2B characters, which is what tok_train consumes by default) into NANOCHAT_BASE_DIR.
# [AI] (The validation shard is always downloaded in addition to the n training shards.)
python -m nanochat.dataset -n 8
# [AI] --max-chars=2000000000 : stop reading text after 2 billion characters; BPE training time grows with the
# [AI]                          amount of text, so this caps the cost. (2e9 is also the script's default.)
python -m scripts.tok_train --max-chars=2000000000
# [AI] Report tokenizer quality, e.g. compression ratio (bytes of text per token; higher = fewer tokens needed
# [AI] per document = more text fits in the model's context window and training is cheaper per byte).
python -m scripts.tok_eval

# train a small 6 layer model
# I tuned this run to complete in about 30 minutes on my MacBook Pro M3 Max.
# To get better results, try increasing num_iterations, or get other ideas from your favorite LLM.
#[AI] 
# [AI] Pretraining flags (scripts.base_train), explained one by one:
# [AI]   --depth=6               number of Transformer blocks (layers). In nanochat "depth" is the single dial
# [AI]                           that scales the model: width (model_dim = depth * aspect-ratio, default 64) and
# [AI]                           hence parameter count are derived from it. 6 is tiny (the GPU speedrun uses 24).
# [AI]   --head-dim=64           size of each attention head's vector. Number of heads = model_dim / head_dim.
# [AI]                           Default is 128; with a small model_dim (6*64=384) 64 gives more (6) heads.
# [AI]   --window-pattern=L      per-layer attention span, tiled across layers: L = "long"/full context,
# [AI]                           S = short sliding window (a fraction of the context). Default "SSSL" mixes them
# [AI]                           to save compute. "L" = every layer attends to the full context; this is the
# [AI]                           simple choice here since the context is already tiny (512 tokens), so a
# [AI]                           sliding window would save little.
# [AI]   --max-seq-len=512       context length in tokens (default 2048). Attention cost grows with the square
# [AI]                           of this, and activation memory grows with it, so a short context keeps it cheap.
# [AI]   --device-batch-size=32  sequences processed per forward/backward pass on this one device. Larger =
# [AI]                           better hardware utilization but more memory (activations scale with this value).
# [AI]                           32 * 512 = 16,384 tokens per micro-batch.
# [AI]   --total-batch-size=16384 tokens consumed per optimizer step across all devices (the "real" batch size).
# [AI]                           Here it equals one micro-batch (32*512), so no gradient accumulation is needed.
# [AI]                           If total were larger than device-batch * seq-len * num_devices, the script would
# [AI]                           run several micro-batches and sum their gradients before each update.
# [AI]                           (The GPU speedrun uses ~0.5M tokens/step; this is ~32x smaller.)
# [AI]   --eval-every=100        every 100 optimizer steps, measure validation loss in bits-per-byte (bpb, a
# [AI]                           tokenizer-independent measure of how well the model predicts held-out text).
# [AI]   --eval-tokens=524288    how many validation tokens that measurement uses (524288 = 2**19).
# [AI]   --core-metric-every=-1  -1 disables the CORE benchmark (a suite of downstream tasks); too slow here.
# [AI]   --sample-every=100      every 100 steps, generate some sample text so you can eyeball progress.
# [AI]   --num-iterations=5000   train for exactly 5000 optimizer steps. This overrides the automatic
# [AI]                           "how long to train" rule (--target-param-data-ratio), because we pick a
# [AI]                           fixed budget that fits ~30 minutes. Total tokens seen = 5000 * 16384 ~ 82M.
# [AI]   --run=$WANDB_RUN        wandb run name (see above; "dummy" = no logging).
# [AI] No torchrun here: this is a single process on a single device (CPU/MPS), no distributed training.
python -m scripts.base_train \
    --depth=6 \
    --head-dim=64 \
    --window-pattern=L \
    --max-seq-len=512 \
    --device-batch-size=32 \
    --total-batch-size=16384 \
    --eval-every=100 \
    --eval-tokens=524288 \
    --core-metric-every=-1 \
    --sample-every=100 \
    --num-iterations=5000 \
    --run=$WANDB_RUN
# [AI] Evaluate the pretrained model with a deliberately tiny budget so it finishes quickly on a laptop:
# [AI]   --device-batch-size=1    one sequence at a time (lowest memory use)
# [AI]   --split-tokens=16384     evaluate bpb on only 16,384 tokens of each data split (default is ~21M)
# [AI]   --max-per-task=16        run at most 16 examples per CORE benchmark task (default: all of them)
python -m scripts.base_eval --device-batch-size=1 --split-tokens=16384 --max-per-task=16

# SFT (~10 minutes on my MacBook Pro M3 Max)
# [AI] SFT = supervised finetuning: continue training the pretrained model on conversation-formatted data so it
# [AI] learns to act as a chat assistant instead of just continuing text. It loads the latest base checkpoint
# [AI] and inherits its settings (sequence length, batch sizes, learning rates) unless overridden.
# [AI]   --eval-every=200      measure validation bpb every 200 steps
# [AI]   --eval-tokens=524288  validation tokens used for that measurement
# [AI]   --num-iterations=1500 stop after 1500 steps (default -1 would run one full pass over the SFT data mix)
# [AI]   --run=$WANDB_RUN      wandb run name ("dummy" = no logging)
python -m scripts.chat_sft \
    --eval-every=200 \
    --eval-tokens=524288 \
    --num-iterations=1500 \
    --run=$WANDB_RUN

# Chat with the model over CLI
# The model should be able to say that it is Paris.
# It might even know that the color of the sky is blue.
# Sometimes the model likes it if you first say Hi before you ask it questions.
# [AI] -p gives a single prompt and prints one reply; omit it for an interactive chat session.
# python -m scripts.chat_cli -p "What is the capital of France?"
