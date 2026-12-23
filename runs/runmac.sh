#!/bin/bash
# Run from the repository root with bash runs/runmac.sh
# This is a longer educational run. See the README for a quick test.
set -euo pipefail

export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
WANDB_RUN="${WANDB_RUN:-dummy}"

# Set up Python from the repository root.
# Reads .python-version, pyproject.toml and uv.lock.
# Creates or updates .venv/, including .venv/bin/activate.
uv sync --locked --inexact

# Reads .venv/bin/activate and sets the shell environment. Writes no files.
source .venv/bin/activate

# Data and checkpoint paths below are relative to $NANOCHAT_BASE_DIR.
# Step numbers assume a fresh run. Each loader picks the highest saved step
# in its d6 directory. Setting WANDB_RUN to a name also enables training logs.

# Download ClimbMix from the Hugging Face dataset karpathy/climbmix-400b-shuffle.
# Reads remote Parquet files and skips any already present locally.
# Writes base_data_climbmix/shard_00000.parquet through shard_00007.parquet
# for training and base_data_climbmix/shard_06542.parquet for validation.
python -m nanochat.dataset -n 8 | tail -n 1000 > runmac_0_dataset.log

# Train the tokenizer on up to two billion characters.
# Reads base_data_climbmix/shard_*.parquet in order, excluding the last
# (validation) shard. Additional cached training shards are eligible too.
# Writes tokenizer/tokenizer.pkl and tokenizer/token_bytes.pt.
python -m scripts.tok_train --max-chars=2000000000 | tail -n 1000 > runmac_1_tok_train.log

# Compare tokenizer compression on sample text and held-out data.
# Reads tokenizer/tokenizer.pkl and the first row group of each of
# base_data_climbmix/shard_00000.parquet and base_data_climbmix/shard_06542.parquet.
# tiktoken fetches and caches vocab.bpe, encoder.json and cl100k_base.tiktoken
# on first use. Prints comparison tables to the terminal. Writes no report file.
python -m scripts.tok_eval | tail -n 1000 > runmac_2_tok_eval.log

# Pretrain a six-layer model from scratch.
# Reads tokenizer/tokenizer.pkl, tokenizer/token_bytes.pt and the training
# and validation shards in base_data_climbmix/shard_*.parquet.
# Writes three files under base_checkpoints/d6/ at step 5,000
#   model_005000.pt         model weights
#   optim_005000_rank0.pt   optimizer state
#   meta_005000.json        configuration, metrics and resume position
python -m scripts.base_train \
    --depth=6 \
    --head-dim=64 \
    --window-pattern=L \
    --max-seq-len=512 \
    --device-batch-size=4 \
    --total-batch-size=16384 \
    --eval-every=100 \
    --eval-tokens=524288 \
    --core-metric-every=-1 \
    --sample-every=100 \
    --num-iterations=5000 \
    --run="$WANDB_RUN" | tail -n 1000 > runmac_3_base_train.log

# Evaluate the base model and print samples and bits per byte.
# Reads base_checkpoints/d6/model_005000.pt and base_checkpoints/d6/meta_005000.json,
# tokenizer/tokenizer.pkl, tokenizer/token_bytes.pt and base_data_climbmix/shard_*.parquet.
# CORE reads eval_bundle/core.yaml, eval_bundle/eval_meta_data.csv and the
# task files in eval_bundle/eval_data/. On first use it downloads eval_bundle.zip
# and extracts those files into eval_bundle/.
# Writes CORE scores to base_eval/base_model_005000.csv.
python -m scripts.base_eval \
    --model-tag=d6 \
    --device-batch-size=1 \
    --split-tokens=16384 \
    --max-per-task=16 | tail -n 1000 > runmac_4_base_eval.log

# Fine-tune the base model on conversations.
# Reads tokenizer/tokenizer.pkl, tokenizer/token_bytes.pt and the files under
# base_checkpoints/d6/ listed above. The optimizer file is optional.
# Reads manifest.json and numbered *.parquet files in each split below,
# downloading and caching them from Hugging Face on first use.
#   task_data/HuggingFaceTB--smol-smoltalk/default/{train,test}/
#   task_data/cais--mmlu/all/{auxiliary_train,test}/
#   task_data/openai--gsm8k/main/{train,test}/
# Writes three files under chatsft_checkpoints/d6/ at step 1,500
#   model_001500.pt, optim_001500_rank0.pt and meta_001500.json
python -m scripts.chat_sft \
    --model-tag=d6 \
    --chatcore-every=-1 \
    --eval-every=200 \
    --eval-tokens=524288 \
    --num-iterations=1500 \
    --run="$WANDB_RUN" | tail -n 1000 > runmac_5_chat_sft.log

# Optional chat example. Remove the leading "# " from the command to run it.
# Reads tokenizer/tokenizer.pkl, chatsft_checkpoints/d6/model_001500.pt and
# chatsft_checkpoints/d6/meta_001500.json. The prompt comes from -p.
# Prints the reply to the terminal. Writes no files.
# python -m scripts.chat_cli --model-tag=d6 -p "What is the capital of France?"
