# nanochat for Apple silicon

![nanochat logo](dev/nanochat.png)

The `macOnly` branch runs on **macOS with native arm64 Python**. It trains and evaluates a GPT model in one process on the Apple GPU using PyTorch's Metal Performance Shaders (MPS) backend. You can also debug on the same Mac with `--device-type cpu`.

## Setup

From this checkout, use [uv](https://docs.astral.sh/uv/) to create the environment. Open a native terminal outside Rosetta if `uname -m` prints `x86_64`.

```bash
uname -m
uv sync --locked
source .venv/bin/activate
python -c "from nanochat.common import compute_init; print(compute_init())"
```

The last command should print `mps`. If MPS is unavailable, model commands report an error unless you explicitly select the CPU. For a first look at a tiny model with no dataset or checkpoint, run the [attention tutorial](tutorials/tutorial_ant/README.md).

```bash
python -m tutorials.tutorial_ant.explore_attention --device mps
```

## Try a short training run

Use a separate directory so the small tokenizer and checkpoints stay together. The download includes one training shard and the validation shard. These 20 updates check the pipeline. Expect mostly random text.

```bash
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat-mac-demo"
python -m nanochat.dataset -n 1
python -m scripts.tok_train --max-chars=10000000 --vocab-size=4096
python -m scripts.base_train --model-tag=demo --depth=2 --max-seq-len=128 \
    --device-batch-size=2 --total-batch-size=256 --num-iterations=20 \
    --eval-every=10 --eval-tokens=1024 --core-metric-every=-1 --sample-every=-1
python -m scripts.base_eval --model-tag=demo --eval=bpb,sample --split-tokens=1024
python -m scripts.infer_bench --model-tag=demo --prompt-tokens=64 --decode-tokens=32
```

The inference benchmark reports time to first token, time per decode step, throughput, and memory allocated to MPS tensors immediately after prefill. Its last line is JSON.

## Train and chat

The longer [Mac recipe](runs/runmac.sh) downloads eight training shards, trains a tokenizer and a six-layer model, evaluates the base model, then fine-tunes it on conversations. Use a fresh cache for each tokenizer. Repeating a run with the same directory, tag and step replaces the matching files.

```bash
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat-mac"
bash runs/runmac.sh
python -m scripts.chat_cli --model-tag=d6
```

The default base model uses six layers, 64 channels per head and a 512-token context. Each optimizer step processes 16,384 tokens in eight microbatches of four sequences. To reduce memory use, lower `--device-batch-size` to 2 or 1. The total batch size must be a multiple of the microbatch size times the context length.

Model computations default to `float32`. To try lower precision, set `NANOCHAT_DTYPE=bfloat16` or `NANOCHAT_DTYPE=float16` before starting Python. Pretraining and supervised fine-tuning use gradient scaling for `float16`. Reinforcement learning does not.

The [step-by-step lab](tutorials/tutorial_oa/README.md) walks through training and chat on tiny examples. For experiments with several model sizes, see [miniseries](runs/miniseries.sh) and [scaling laws](runs/scaling_laws.sh). The [development log](dev/LOG.md) and [leaderboard](dev/LEADERBOARD.md) document upstream experiments on other hardware.

## Tests

```bash
uv sync --locked --group dev
source .venv/bin/activate
python -m pytest -q
```

## Guides

I've published a number of guides that might contain helpful information, most recent to least recent:

- [Feb 1 2026: Beating GPT-2 for <<$100: the nanochat journey](https://github.com/karpathy/nanochat/discussions/481)
- [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) documents the first nanochat miniseries of models.
- To add new abilities to nanochat, see [Guide: counting r in strawberry (and how to add abilities generally)](https://github.com/karpathy/nanochat/discussions/164).
- [Oct 13 2025: original nanochat post](https://github.com/karpathy/nanochat/discussions/1) introducing nanochat, though now it contains some deprecated information and the model is a lot older (with worse results) than current master.

## File structure

```
.
├── LICENSE
├── README.md
├── dev
│   ├── nanochat.png
│   └── repackage_data_reference.py # Pretraining data shard generation
├── nanochat
│   ├── __init__.py                 # Require native Apple silicon
│   ├── attention.py                # Causal and sliding-window attention
│   ├── checkpoint_manager.py       # Save/Load model checkpoints
│   ├── common.py                   # Misc small utilities, quality of life
│   ├── core_eval.py                # Evaluates base model CORE score (DCLM paper)
│   ├── dataloader.py               # Tokenization and batch packing
│   ├── dataset.py                  # Download/read utils for pretraining data
│   ├── engine.py                   # Efficient model inference with KV Cache
│   ├── execution.py                # Allows the LLM to execute Python code as tool
│   ├── gpt.py                      # The GPT nn.Module Transformer
│   ├── loss_eval.py                # Evaluate bits per byte (instead of loss)
│   ├── optim.py                    # AdamW + Muon optimizer
│   └── tokenizer.py                # BPE Tokenizer wrapper in style of GPT-4
├── pyproject.toml
├── runs
│   ├── miniseries.sh               # Miniseries training script
│   ├── runmac.sh                   # Pretrain and fine-tune on Apple silicon
│   └── scaling_laws.sh             # Scaling laws experiments
├── scripts
│   ├── base_eval.py                # Base model: CORE score, bits per byte, samples
│   ├── base_train.py               # Base model: train
│   ├── chat_cli.py                 # Chat model: talk to over CLI
│   ├── chat_eval.py                # Chat model: eval tasks
│   ├── chat_rl.py                  # Chat model: reinforcement learning
│   ├── chat_sft.py                 # Chat model: train SFT
│   ├── infer_bench.py              # MPS inference benchmark
│   ├── tok_eval.py                 # Tokenizer: evaluate compression rate
│   └── tok_train.py                # Tokenizer: train it
├── tasks
│   ├── arc.py                      # Multiple choice science questions
│   ├── common.py                   # TaskMixture | TaskSequence
│   ├── gsm8k.py                    # 8K Grade School Math questions
│   ├── humaneval.py                # Misnomer; Simple Python coding task
│   ├── mmlu.py                     # Multiple choice questions, broad topics
│   └── smoltalk.py                 # Conglomerate dataset of SmolTalk from HF
├── tests
│   ├── test_attention.py           # Attention and cached decoding
│   ├── test_engine.py              # Inference engine, KV cache
│   ├── test_execution.py           # Sandboxed code execution
│   ├── test_mac.py                 # Platform and device selection
│   ├── test_optim.py               # MuonAdamW optimizer
│   ├── test_tasks.py               # Task slicing, mixtures, HubDataset
│   └── test_tokenizer.py           # BPE round-trips, chat rendering
└── uv.lock
```

## Contributing

Current AI policy: disclosure. When submitting a PR, please declare any parts that had substantial LLM contribution and that you have not written or that you do not fully understand.

## Acknowledgements

- The name (nanochat) derives from my earlier project [nanoGPT](https://github.com/karpathy/nanoGPT), which only covered pretraining.
- nanochat is also inspired by [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt), which gamified the nanoGPT repo with clear metrics and a leaderboard, and borrows a lot of its ideas and some implementation for pretraining.
- Thank you to [HuggingFace](https://huggingface.co/) for fineweb and smoltalk.
- Thank you [Lambda](https://lambda.ai/service/gpu-cloud) for the compute used in developing this project.
- Thank you to chief LLM whisperer 🧙‍♂️ Alec Radford for advice/guidance.
- Thank you to the repo czar Sofie [@svlandeg](https://github.com/svlandeg) for help with managing issues, pull requests and discussions of nanochat.

## Cite

If you find nanochat helpful in your research cite simply as:

```bibtex
@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that \$100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```

## License

MIT
