#!/bin/bash

# Showing an example run for exercising some of the code paths on the CPU (or MPS on Macbooks)
# This script was last updated/tuned on Jan 17, 2026.

# Run as:
# bash runs/runcpu.sh

# region [Codex] This is a complete small training run.
# To inspect just one update on a Mac, use the much shorter CPU example in
# tutorials/tutorial_oa/README.md. This script resets the cache path below, so training a tokenizer here
# can replace the one used by other checkpoints in that directory.
# endregion

# region [Codex]
# Reuse a project-local Python environment and the same on-disk artifacts across stages.
# The cpu extra supplies the Mac build of PyTorch. Device detection can still choose
# Apple's MPS backend.
# endregion
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra cpu
source .venv/bin/activate
# region [Codex] The trainer recognizes dummy and skips external experiment logging.
# Local progress and checkpoint writes are independent of this setting.
# endregion
if [ -z "$WANDB_RUN" ]; then
    WANDB_RUN=dummy
fi

# region [Codex] Fetch eight training shards plus the held-out shard.
# Learn frequent byte sequences once, then measure compression. Better compression lets a
# fixed token window cover more text.
# endregion
python -m nanochat.dataset -n 8
python -m scripts.tok_train --max-chars=2000000000
python -m scripts.tok_eval

# region [Codex] Depth six with the default aspect ratio gives 384 channels, or six 64-wide heads.
# Full causal attention lets PyTorch use its built-in causal path without constructing a
# window mask.
# endregion
# region [Codex]
# Each pass handles 32 rows of 512 tokens, exactly one 16,384-token update on one device.
# Halving the row count cuts activation memory and requires two passes per update.
# endregion
# region [Codex] Validation and sampled completions add work every 100 steps.
# Defer CORE until the final evaluation.
# endregion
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
# region [Codex] Limit benchmark questions and the number of tokens scored per split.
# A batch of one keeps the vocabulary logits small but processes fewer sequences in parallel.
# endregion
python -m scripts.base_eval --device-batch-size=1 --split-tokens=16384 --max-per-task=16

# region [Codex] Fine-tune the base weights on conversations.
# The loss mask selects assistant replies. Packing complete conversations can leave padding,
# so fewer positions contribute to loss than in pretraining.
# endregion
python -m scripts.chat_sft \
    --eval-every=200 \
    --eval-tokens=524288 \
    --num-iterations=1500 \
    --run=$WANDB_RUN

# region [Codex]
# The CLI loads the chat checkpoint and uses a key/value cache for each generated reply.
# Omit -p for an interactive session. Short training runs can still give incorrect answers.
# endregion
# python -m scripts.chat_cli -p "What is the capital of France?"
