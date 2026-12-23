# Understanding the Transformer through nanochat

*A hands-on tutorial for computer-science students, on macOS*

This tutorial teaches how a GPT-style Transformer works by reading, running, and poking at nanochat. You will:

1. set up a Python development environment on a Mac, in VS Code or Grok Build (formerly Cursor);
2. train a small language model on your Mac's GPU and chat with it;
3. learn the Transformer concepts, with special attention to **queries, keys and values**, and find exactly where each one lives in the code.

**Prerequisites.** You are comfortable with Python; with vectors, dot products and matrix multiplication; and with the idea of a loss function minimized by gradient descent. No deep-learning or PyTorch experience is assumed: PyTorch idioms are explained as they come up.

**How to read it.** Do Part 1, start the training run in Part 2 (it takes a while), and read Parts 3 to 5 while it runs. Part 6 has exercises.

**Tested on** a MacBook Pro M3 Pro (36 GB) with Python 3.10.19, PyTorch 2.9.1 and nanochat commit `92d63d4`. Line numbers refer to commit `b473d7f`, which has the same code plus explanatory comments tagged `[AI]`; if the code has moved since, search for the quoted code instead.

## Contents

- [0. A map of the repository](#0-a-map-of-the-repository)
- [Part 1: Set up your Mac](#part-1-set-up-your-mac)
- [Part 2: Train a model and chat with it](#part-2-train-a-model-and-chat-with-it)
- [Part 3: The Transformer in plain words](#part-3-the-transformer-in-plain-words)
- [Part 4: Query, Key, Value: building the intuition](#part-4-query-key-value-building-the-intuition)
- [Part 5: Code walkthrough: where each concept lives](#part-5-code-walkthrough-where-each-concept-lives)
- [Part 6: Exercises](#part-6-exercises)
- [Part 7: Troubleshooting](#part-7-troubleshooting)
- [Part 8: Further reading and glossary](#part-8-further-reading-and-glossary)

---

## 0. A map of the repository

```
nanochat/
├── nanochat/
│   ├── gpt.py                 ← THE Transformer model (~800 lines with comments). Most of this tutorial is about this file.
│   ├── flash_attention.py     ← the attention kernel call (on a Mac: PyTorch's scaled_dot_product_attention)
│   ├── engine.py              ← fast inference: KV cache + sampling loop
│   ├── tokenizer.py           ← text ⇄ token ids (byte-pair encoding)
│   ├── dataloader.py          ← packs tokenized text into (input, target) batches
│   ├── optim.py               ← the Muon + AdamW optimizer
│   └── checkpoint_manager.py  ← save and load models
├── scripts/
│   ├── tok_train.py           ← train the tokenizer
│   ├── base_train.py          ← pretraining loop
│   ├── base_eval.py           ← evaluate the base model
│   ├── chat_sft.py            ← fine-tune into a chat assistant
│   └── chat_cli.py            ← chat with the model in the terminal
├── runs/runcpu.sh             ← the whole pipeline, sized for a laptop
├── tests/                     ← pytest unit tests
└── tutorials/tutorial_ant/
    ├── README.md              ← this file
    └── explore_attention.py   ← runnable experiments that go with Parts 4 and 5
```

---

## Part 1: Set up your Mac

### 1.1 What you need

- A Mac with Apple Silicon (M1 or newer): Apple menu → About This Mac → Chip. Intel Macs work on the CPU only, and much more slowly.
- A recent macOS. PyTorch's GPU backend for Apple chips, **MPS** (Metal Performance Shaders), needs macOS 12.3 or newer.
- 16 GB of RAM is comfortable (8 GB works with a smaller `--device-batch-size`), and about **4 GB of free disk** for data and checkpoints.
- Network access to github.com, huggingface.co (all of nanochat's datasets are hosted there) and Amazon S3 (one evaluation bundle).

### 1.2 Install the command-line tools and uv

Open Terminal (⌘Space, type "Terminal") and run:

```bash
xcode-select --install        # Apple's developer tools (git, clang). Skip if `xcode-select -p` already prints a path.
curl -LsSf https://astral.sh/uv/install.sh | sh    # or, with Homebrew: brew install uv
exec $SHELL -l                # restart the shell so `uv` is on your PATH
uv --version
```

**What is uv?** One tool that replaces `pyenv` + `venv` + `pip`. It downloads the Python version the project asks for (nanochat pins **3.10** in `.python-version`), creates a virtual environment in `.venv/`, and installs the package versions recorded in `uv.lock`. You don't need to install Python yourself, and the system Python is never touched.

### 1.3 Get the code and create the environment

```bash
mkdir -p ~/AI && cd ~/AI
git clone https://github.com/dj707chen/nanochat.git
cd nanochat
uv sync --extra cpu
source .venv/bin/activate
python -c "import torch; print(torch.__version__, '| MPS available:', torch.backends.mps.is_available())"
```

You should see `2.9.1 | MPS available: True`.

- `--extra cpu` selects the PyTorch build for machines without an NVIDIA GPU. On Apple Silicon that build includes the MPS backend, so despite the name your training runs on the Mac's GPU. (`--extra gpu` is for NVIDIA CUDA machines.)
- `source .venv/bin/activate` makes `python` mean the project's interpreter in this terminal. Do it in every new terminal (the editor does it for you, see below); `deactivate` undoes it.
- Optional developer tools (pytest, matplotlib, a Jupyter kernel): `uv sync --extra cpu --group dev`. uv makes the environment match exactly the flags you pass, so keep passing the same flags; running `uv sync --extra cpu` later without `--group dev` uninstalls those tools again.
- Don't be surprised if `git status` now lists `uv.lock` as modified. The committed lockfile was created with a setting from the author's machine ("exclude packages newer than 7 days"), so uv re-resolves it to newer versions. It's harmless. To get exactly the author's versions instead, restore the file with `git checkout uv.lock` and run `uv sync --extra cpu --frozen`, which installs from the lockfile as-is.

### 1.4 VS Code

1. **Install** VS Code from <https://code.visualstudio.com> (or `brew install --cask visual-studio-code`) and move it to Applications.
2. **Add the `code` command:** open VS Code, press ⇧⌘P to open the Command Palette, and run **Shell Command: Install 'code' command in PATH**.
3. **Open the repository root**, not a sub-folder (the imports depend on it): `cd ~/AI/nanochat && code .`
4. **Install extensions** (⇧⌘X): **Python** by Microsoft (`ms-python.python`). It brings **Pylance** (autocomplete, go-to-definition, type information) and **Python Debugger** (`ms-python.debugpy`) with it. Optional: **Jupyter** (`ms-toolsai.jupyter`) for notebooks and `# %%` cells. From a terminal: `code --install-extension ms-python.python`.
5. **Select the interpreter:** ⇧⌘P → **Python: Select Interpreter** → `./.venv/bin/python` (Python 3.10). The status bar shows the active interpreter. If Pylance underlines `from nanochat.gpt import GPT` as unresolved, the wrong interpreter is selected.
6. **Open a terminal** with Terminal → New Terminal (shortcut ⌃\`). New terminals activate `.venv` automatically; check with `which python`, which should print `…/nanochat/.venv/bin/python`.
7. **Workspace settings.** Create `.vscode/settings.json`:

   ```json
   {
     "python.defaultInterpreterPath": "${workspaceFolder}/.venv/bin/python",
     "python.terminal.activateEnvironment": true,
     "python.testing.pytestEnabled": true,
     "python.testing.pytestArgs": ["tests"],
     "jupyter.notebookFileRoot": "${workspaceFolder}",
     "files.exclude": { "**/__pycache__": true }
   }
   ```

8. **Debug configurations.** Every nanochat program must be started as a *module* from the repository root: `python -m scripts.base_train`, not `python scripts/base_train.py`. With `-m`, Python puts the current directory (the repo root) on its import path, so `import nanochat` works. With a file path it puts `scripts/` on the path instead, and you get `ModuleNotFoundError: No module named 'nanochat'`. That is also why the editor's ▷ "Run Python File" button fails on these scripts. Create `.vscode/launch.json`:

   ```json
   {
     "version": "0.2.0",
     "configurations": [
       {
         "name": "Tutorial: explore_attention",
         "type": "debugpy",
         "request": "launch",
         "module": "tutorials.tutorial_ant.explore_attention",
         "cwd": "${workspaceFolder}",
         "console": "integratedTerminal",
         "justMyCode": false
       },
       {
         "name": "Debug: tiny base_train on CPU (no torch.compile)",
         "type": "debugpy",
         "request": "launch",
         "module": "scripts.base_train",
         "cwd": "${workspaceFolder}",
         "args": [
           "--device-type=cpu", "--depth=2", "--head-dim=64", "--window-pattern=L",
           "--max-seq-len=128", "--device-batch-size=2", "--total-batch-size=256",
           "--eval-every=-1", "--core-metric-every=-1", "--sample-every=-1",
           "--num-iterations=3", "--model-tag=debug"
         ],
         "env": { "TORCH_COMPILE_DISABLE": "1" },
         "console": "integratedTerminal",
         "justMyCode": false
       },
       {
         "name": "Chat with the SFT model",
         "type": "debugpy",
         "request": "launch",
         "module": "scripts.chat_cli",
         "cwd": "${workspaceFolder}",
         "console": "integratedTerminal",
         "justMyCode": false
       }
     ]
   }
   ```

   Why these settings:
   - `"module"` plus `"cwd"` reproduce `python -m …` from the repo root.
   - `"justMyCode": false` lets you step into PyTorch's own source, for example `torch/nn/modules/linear.py`.
   - `TORCH_COMPILE_DISABLE=1`: normal training runs the model through `torch.compile`, which traces your Python once and then executes generated kernels, so breakpoints inside the model stop firing. Disabling compilation runs plain Python ("eager mode"), and breakpoints work. Use it together with `--device-type=cpu`: nanochat's fused optimizer step relies on `torch.compile` when tensors live on the MPS GPU and fails in eager mode there.
   - The tiny `base_train` configuration needs the tokenizer and data from Part 2 (steps 1 and 2). It runs 3 steps in a few seconds and writes a throw-away checkpoint to `~/.cache/nanochat/base_checkpoints/debug/`. Delete that folder when you're done: if it's the only base model present, later scripts would load it.
   - `explore_attention` needs no data and runs the model eagerly, so it is the easiest way to stop inside `CausalSelfAttention.forward`.

9. **Use the debugger to read code.** Open `nanochat/gpt.py` and click in the gutter left of line 151 (`q = self.c_q(x).view(...)`) to set a red breakpoint. Open Run and Debug (⇧⌘D), pick **Tutorial: explore_attention**, and press F5. When execution stops:
   - the **Variables** pane shows `x`, `B`, `T`, `C`, and hovering over a variable shows its value;
   - the **Debug Console** evaluates expressions such as `x.shape`, `self.n_head`, `self.c_q.weight.shape`;
   - F10 steps over a line, F11 steps into a function, ⇧F11 steps out, F5 continues;
   - the **Call Stack** shows how you got here: `CausalSelfAttention.forward` ← `Block.forward` ← `GPT.forward`.

10. **Navigation shortcuts** worth learning now: F12 go to definition (try it on `flash_attn.flash_attn_func`), ⌥F12 peek definition, ⇧F12 find all references, ⇧⌘O jump to a symbol in the current file, ⌘P open a file by name, ⌃- go back.

11. **Interactive exploration** (optional, needs `--group dev` and the Jupyter extension). In any `.py` file, lines starting with `# %%` become runnable cells (click "Run Cell" to send them to the Interactive Window):

    ```python
    # %%
    import torch
    from nanochat.gpt import GPT, GPTConfig
    model = GPT(GPTConfig(sequence_len=64, vocab_size=1024, n_layer=2, n_head=4, n_kv_head=4, n_embd=128))
    model.init_weights()
    print(model)                                      # the module tree
    print(sum(p.numel() for p in model.parameters())) # number of parameters
    # %%
    idx = torch.randint(0, 1024, (1, 8))              # a batch of 1 row with 8 random token ids
    print(model(idx).shape)                           # (1, 8, 1024): a score for every vocabulary entry, at every position
    ```

### 1.5 Grok Build (formerly Cursor)

Grok Build is the editor previously called Cursor, which is built on VS Code. Everything in 1.4 applies unchanged: the same `.vscode/settings.json` and `.vscode/launch.json`, the same debugger, the same shortcuts. The differences:

1. **Install** Grok Build from its official website and move it to Applications.
2. **Shell command:** ⇧⌘P, type `shell command`, and run the **Install … command in PATH** entry. The app ships `cursor` and `grok-build` launchers (in `Grok Build.app/Contents/Resources/app/bin/`). If you installed the `cursor` command back when the app was called Cursor, `/usr/local/bin/cursor` may still point at the old `/Applications/Cursor.app` and fail with "command not found"; re-run the install. `open -a "Grok Build" ~/AI/nanochat` always works.
3. **Extensions** come from Grok Build's own marketplace. Install **Python** (`ms-python.python`) and **Python Debugger** (`ms-python.debugpy`). Microsoft's Pylance only runs in Microsoft's VS Code, so Grok Build ships its own Pyright-based language server (**Cursor Pyright**, `anysphere.cursorpyright`) for autocomplete and go-to-definition; accept it if prompted.
4. **Interpreter:** same as VS Code, ⇧⌘P → **Python: Select Interpreter** → `./.venv/bin/python`.
5. **Use the AI as a tutor, not an oracle.** Select a few lines, for example the body of `CausalSelfAttention.forward`, add them to the chat, and ask specific questions: *"For B=1, T=12, n_head=6, head_dim=64, what is the shape of every tensor on these lines?"* Then check the answer with a breakpoint. Asking for a small experiment, like the ones in `tutorials/tutorial_ant/explore_attention.py`, teaches more than asking for an explanation.
6. **Run long training jobs in your own terminal**, not through an AI agent. Agent commands may run in a sandbox that hides the Mac's GPU; inside such a sandbox `torch.backends.mps.is_available()` returns `False`.

### 1.6 Sanity check

```bash
python -m tutorials.tutorial_ant.explore_attention
```

This takes a couple of seconds on the CPU, needs no data or downloads, and prints four numbered sections. If it does, your environment works. Part 4 explains the output.

---

## Part 2: Train a model and chat with it

### 2.1 The pipeline

```
web text ──► tokenizer ──► pretraining ──► base model ──► SFT ──► chat model ──► chat_cli
(parquet)    tok_train     base_train     "autocomplete"  chat_sft  "assistant"
```

1. **Tokenizer training** learns how to cut text into pieces drawn from a vocabulary of 32,768 tokens.
2. **Pretraining** teaches the Transformer to predict the next token of web text. The result, the *base model*, continues whatever text you give it.
3. **Supervised fine-tuning (SFT)** continues training on conversations, so the model learns to answer like an assistant.
4. **Inference** samples a reply one token at a time.

Everything is written to `~/.cache/nanochat` (set the `NANOCHAT_BASE_DIR` environment variable to put it elsewhere):

```
~/.cache/nanochat/
├── base_data_climbmix/     pretraining text, ~92 MB per shard
├── tokenizer/              tokenizer.pkl, token_bytes.pt
├── base_checkpoints/d6/    model_005000.pt, optim_005000_rank0.pt, meta_005000.json
├── eval_bundle/            CORE benchmark data
├── task_data/              conversation and benchmark datasets for SFT
└── chatsft_checkpoints/d6/
```

**The full-size version.** `runs/speedrun.sh` is the same pipeline sized for 8 H100 GPUs. The diagram shows each step it runs, in order, with the files that step reads and writes. Paths are relative to `~/.cache/nanochat/`, except in step 0, where they are relative to the repo root. `web:` marks a download, which is skipped if the data is already there.

```
reads                             runs/speedrun.sh calls             writes
──────────────────────────────    ───────────────────────────────    ─────────────────────────────
                                  ┌─────────────────────────────┐
pyproject.toml, uv.lock,       ──►│ 0 uv sync --extra gpu       ├──► .venv/
.python-version                   │   installs the packages     │
                                  └──────────────┬──────────────┘
                                                 ▼
                                  ┌─────────────────────────────┐
web: huggingface.co/datasets/  ──►│ 1 nanochat.dataset -n 8     ├──► base_data_climbmix/
karpathy/climbmix-400b-shuffle    │   8 shards + validation     │      shard_00000 … 00007.parquet
                                  └──────────────┬──────────────┘      shard_06542.parquet
                                                 ▼
                                  ┌─────────────────────────────┐
web: same dataset              ──►│ 2 nanochat.dataset -n 170 & ├──► base_data_climbmix/
                                  │   162 more, in background   │      shard_00008 … 00169.parquet
                                  └──────────────┬──────────────┘
                                                 ▼
                                  ┌─────────────────────────────┐
base_data_climbmix/*.parquet   ──►│ 3 scripts.tok_train         ├──► tokenizer/tokenizer.pkl
  (training shards only)          │   learns the vocabulary     │    tokenizer/token_bytes.pt
                                  └──────────────┬──────────────┘
                                                 ▼
                                  ┌─────────────────────────────┐
tokenizer/tokenizer.pkl        ──►│ 4 scripts.tok_eval          │    (no files, prints a table)
base_data_climbmix/               │   measures compression      │
  shard_00000.parquet             └──────────────┬──────────────┘
  shard_06542.parquet                            │
web: GPT-2, GPT-4 tokenizers                     │ wait for step 2
                                                 ▼
                                  ┌─────────────────────────────┐
base_data_climbmix/*.parquet   ──►│ 5 scripts.base_train        ├──► base_checkpoints/d24/
tokenizer/tokenizer.pkl           │   --depth=24, on 8 GPUs     │      model_<step>.pt
tokenizer/token_bytes.pt          │   pretraining               │      meta_<step>.json
web: eval_bundle.zip              └──────────────┬──────────────┘      optim_<step>_rank<0-7>.pt
                                                 │                   eval_bundle.zip, eval_bundle/
                                                 ▼
                                  ┌─────────────────────────────┐
base_checkpoints/d24/          ──►│ 6 scripts.base_eval         ├──► base_eval/
  model_<step>.pt                 │   on 8 GPUs                 │      base_model_<step>.csv
  meta_<step>.json                │   CORE, bits per byte       │
tokenizer/tokenizer.pkl           └──────────────┬──────────────┘
tokenizer/token_bytes.pt                         │
base_data_climbmix/*.parquet                     │
eval_bundle/                                     │
                                                 ▼
                                  ┌─────────────────────────────┐
base_checkpoints/d24/          ──►│ 7 scripts.chat_sft          ├──► chatsft_checkpoints/d24/
  model_<step>.pt                 │   on 8 GPUs                 │      model_<step>.pt
  meta_<step>.json                │   fine-tuning for chat      │      meta_<step>.json
  optim_<step>_rank<0-7>.pt       └──────────────┬──────────────┘      optim_<step>_rank<0-7>.pt
tokenizer/tokenizer.pkl                          │                   task_data/
tokenizer/token_bytes.pt                         │                     <dataset>/<subset>/<split>/
web: huggingface.co/datasets/                    │                       00000.parquet, …
  HuggingFaceTB/smol-smoltalk                    │                       manifest.json
  cais/mmlu, openai/gsm8k                        │
  allenai/ai2_arc                                │
  openai/openai_humaneval                        │
                                                 ▼
                                  ┌─────────────────────────────┐
chatsft_checkpoints/d24/       ──►│ 8 scripts.chat_eval -i sft  │    (no files, prints the scores)
  model_<step>.pt                 │   on 8 GPUs                 │
  meta_<step>.json                │   ChatCORE benchmarks       │
tokenizer/tokenizer.pkl           └─────────────────────────────┘
task_data/
  mmlu, gsm8k, arc, humaneval
```

- `<step>` is the number of the last training step. Each of the 8 GPU processes saves its own part of the optimizer state, hence `rank<0-7>`.
- Steps 6 to 8 aren't told which checkpoint to load. They take the folder with the largest depth (here `d24`) and the highest step in it, so a deeper model left over from an earlier run would be picked instead.
- Steps 4 and 8 only print their results, and the CSV from step 6 holds only the CORE scores. Save the terminal output if you want to keep the rest.
- `eval_bundle.zip` is the CORE benchmark data, from `https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip`.
- On a Mac, `runs/runcpu.sh` makes the same calls with smaller settings, minus steps 2 and 8. The folders are called `d6` instead of `d24`, there is a single `optim_<step>_rank0.pt`, and step 6 downloads the CORE data because step 5 skips that benchmark.

### 2.2 What to expect on a Mac

The laptop configuration from `runs/runcpu.sh` trains a model with 6 layers, a width of 384 and 73.5 million parameters, about two-thirds of which sit in embedding lookup tables. Timings:

| stage | work | M3 Pro | M3 Max (from `runcpu.sh`) |
|---|---|---|---|
| tokenizer | 2 billion characters | about a minute (estimated) | ~34 s |
| pretraining | 5,000 steps × 16,384 tokens | 0.87 s per step (measured): ~80–90 min with evaluations | ~30 min |
| SFT | 1,500 steps | ~25 min of training plus evaluations (estimated) | ~10 min |

The first training step takes about 12 seconds because `torch.compile` compiles the model. After 10 steps the log shows an ETA.

**Expect a toddler, not ChatGPT.** The GPT-2-grade "speedrun" on 8 H100 GPUs uses about 4×10¹⁹ floating-point operations. The Mac run uses about 1.3×10¹⁶ (5,000 steps × 16,384 tokens × 1.5×10⁸ operations per token), roughly 3,000 times less. The model will write English-looking text, know a few facts, and make up many more.

**Disk:** ~0.8 GB of pretraining shards, ~1.1 GB of SFT datasets, 26 MB of evaluation data, and ~0.85 GB per saved checkpoint (0.29 GB of weights plus 0.55 GB of optimizer state).

### 2.3 Option A: everything in one command

```bash
caffeinate -i bash runs/runcpu.sh 2>&1 | tee runcpu.log
```

`caffeinate -i` keeps the Mac awake until the command finishes (keep it plugged in with the lid open); `tee` shows the output and also saves it to `runcpu.log`. To keep the run alive even if you close the terminal or the editor, start it with `nohup caffeinate -i bash runs/runcpu.sh > runcpu.log 2>&1 &` and follow along with `tail -f runcpu.log`.

### 2.4 Option B: step by step (recommended the first time)

Run these from the repo root with the environment activated (`source .venv/bin/activate`).

**Step 1: download the pretraining data.**

```bash
python -m nanochat.dataset -n 8
```

This downloads 8 training shards plus the validation shard (always the last shard, `shard_06542.parquet`). Each shard is a Parquet file with one web document per row.

**Step 2: train and inspect the tokenizer.**

```bash
python -m scripts.tok_train --max-chars=2000000000
python -m scripts.tok_eval      # optional: compares compression with the GPT-2 and GPT-4 tokenizers (downloads them)
```

Look at some tokens:

```bash
python - <<'EOF'
from nanochat.tokenizer import get_tokenizer
tok = get_tokenizer()
ids = tok.encode("The animal didn't cross the street because it was too tired.")
print(len(ids), ids)
print([tok.decode([i]) for i in ids])
EOF
```

Common words are usually a single token that includes the leading space (like `' street'`); rarer words are split into several pieces.

**Step 3: pretrain the base model.** For your first attempt, use `--num-iterations=500` (about 10 minutes on an M3 Pro) to check that everything works end to end, then repeat with 5000. The longer run writes `model_005000.pt` next to `model_000500.pt`, and the later scripts automatically load the highest step.

```bash
caffeinate -i python -m scripts.base_train \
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
    --run=dummy
```

| flag | meaning | concept |
|---|---|---|
| `--depth=6` | number of Transformer blocks; it also sets the width, `n_embd = depth × 64 = 384` | `n_layer`, `n_embd` |
| `--head-dim=64` | size of one attention head, so `n_head = 384 / 64 = 6` | multi-head attention |
| `--window-pattern=L` | every layer sees the whole context. The default `SSSL` uses sliding windows, which PyTorch's fallback attention on a Mac can't do efficiently | attention span |
| `--max-seq-len=512` | context length *T*: tokens per training row | context window |
| `--device-batch-size=32` | rows per forward/backward pass (*B*) | batch |
| `--total-batch-size=16384` | tokens per optimizer step. 32 × 512 = 16,384, so each step is one pass. With a smaller `--device-batch-size`, gradients are accumulated over several passes and the math stays the same | batch |
| `--eval-every`, `--eval-tokens` | every 100 steps, measure the loss on 524,288 held-out tokens | validation |
| `--core-metric-every=-1` | skip the slow CORE benchmark during training | |
| `--sample-every=100` | print continuations of seven prompts every 100 steps, so you can watch the model learn | inference |
| `--num-iterations` | number of optimizer steps | |
| `--run=dummy` | Weights & Biases run name; `dummy` disables logging | |

A log line from a test run on the M3 Pro:

```
step 00030/00040 (75.00%) | loss: 7.959939 | lrm: 0.78 | dt: 877.81ms | tok/sec: 18,664 | bf16_mfu: 0.00 | epoch: 1 pq: 0 rg: 2 | total time: 0.29m | eta: 0.1m
```

- `loss` is the training cross-entropy, smoothed. At step 0 it is about 10.40 = ln 32,768: the untrained model spreads its bet evenly over all 32,768 tokens. Watching it fall is watching the model learn.
- `lrm` is the learning-rate multiplier: linear warm-up over 40 steps, constant, then a linear decay to 5% over the last 65% of training.
- `dt` and `tok/sec` measure speed. `bf16_mfu` (hardware utilization) is only computed on NVIDIA GPUs and reads 0 on a Mac. The same goes for "Peak memory usage: 0.00MiB" at the end.
- `epoch`, `pq`, `rg` give the position in the data: the pass number, the Parquet file, and the row group.
- `Validation bpb` lines report **bits per byte** on held-out text, the main quality metric (lower is better). It divides the loss by the number of bytes of text, so it doesn't depend on the tokenizer's vocabulary size.
- Sample lines start as random tokens, become English-looking text, and with luck end up as "The capital of France is Paris".

Watch memory in Activity Monitor (Memory tab, and Window → GPU History). If memory pressure turns yellow or red, use `--device-batch-size=16` or `8`. The README also reports ~25% less memory with `NANOCHAT_DTYPE=bfloat16` on recent macOS.

**Step 4: evaluate the base model.**

```bash
python -m scripts.base_eval --device-batch-size=1 --split-tokens=16384 --max-per-task=16
```

This prints sample continuations, the training and validation bits per byte, and the CORE score: an average over benchmark tasks where 0 means random guessing and GPT-2 scores 0.2565. The first run downloads the 26 MB CORE bundle; `--eval sample,bpb` skips CORE. Expect a score near zero for a model this small.

**Step 5: raw inference with the base model.** A base model doesn't know the chat format; it simply continues text. This is inference in its rawest form, with no chat template, just next-token sampling:

```bash
python - <<'EOF'
import torch
from nanochat.common import autodetect_device_type
from nanochat.checkpoint_manager import load_model
from nanochat.engine import Engine

device = torch.device(autodetect_device_type())      # "mps" on Apple Silicon
model, tokenizer, meta = load_model("base", device, phase="eval")
engine = Engine(model, tokenizer)
prompt = tokenizer.encode("The capital of France is", prepend=tokenizer.get_bos_token_id())
rows, _ = engine.generate_batch(prompt, num_samples=3, max_tokens=20, temperature=0.8)
for row in rows:
    print(repr(tokenizer.decode(row)))
EOF
```

Try `temperature=0.0` (always take the most likely token, so all three samples are identical) and `temperature=1.2` (more random).

**Step 6: supervised fine-tuning (SFT).**

```bash
caffeinate -i python -m scripts.chat_sft \
    --eval-every=200 \
    --eval-tokens=524288 \
    --num-iterations=1500 \
    --run=dummy
```

- The first run downloads ~1.1 GB of datasets: SmolTalk (general conversations), MMLU (multiple-choice questions) and GSM8K (grade-school math with calculator use), plus ARC and HumanEval for evaluation.
- The batch size and context length are inherited from the base checkpoint.
- Every 200 steps it also runs **ChatCORE** (ARC, MMLU, GSM8K, HumanEval), which is slow on a Mac. Add `--chatcore-every=-1` to skip it, then evaluate once at the end with `python -m scripts.chat_eval -i sft -x 100` (100 problems per task).
- The model and the loss are the same as in pretraining; only the data changes. Conversations are rendered with special tokens (`<|user_start|> … <|user_end|><|assistant_start|> … <|assistant_end|>`), and only the assistant's tokens count toward the loss: all other targets are set to -1, which `cross_entropy(..., ignore_index=-1)` skips. See `render_conversation` in `nanochat/tokenizer.py` and the mask in `scripts/chat_sft.py`.

**Step 7: chat.**

```bash
python -m scripts.chat_cli                                       # interactive: 'clear' starts over, 'quit' exits
python -m scripts.chat_cli -p "What is the capital of France?"   # one question, one answer
python -m scripts.chat_cli -t 0.2 -k 10                          # lower temperature and top-k: more conservative
```

The `runcpu.sh` comments set expectations: "The model should be able to say that it is Paris. It might even know that the color of the sky is blue. Sometimes the model likes it if you first say Hi before you ask it questions."

Under the hood, the conversation becomes tokens, and `Engine.generate` runs the whole prompt through the model once (*prefill*), filling the KV cache. It then produces one token per forward pass (*decode*), reusing the cached keys and values, and stops at `<|assistant_end|>` or after 256 tokens.

### 2.5 Run the unit tests (optional)

```bash
uv sync --extra cpu --group dev
python -m pytest tests/test_attention_fallback.py tests/test_engine.py -v
```

On a Mac, 13 tests pass and 10 are skipped (they compare against Flash Attention 3, which needs an NVIDIA GPU). The editor's Testing panel (beaker icon) shows the same tests.

### 2.6 Clean up

`rm -rf ~/.cache/nanochat` deletes all downloaded data and checkpoints.

---

## Part 3: The Transformer in plain words

### 3.1 The only job: predict the next token

A language model is a function: given the tokens so far, it outputs a probability for every token in the vocabulary being the next one.

```
"The capital of France is"  ──►  model  ──►  " Paris": 0.62   " the": 0.05   " a": 0.03   …   (32,768 numbers that sum to 1)
```

(The probabilities are made up for illustration.)

Training raises the probability of the token that actually came next. The loss for one prediction is −ln p(correct token), the *cross-entropy*. A model that guesses uniformly has p = 1/32,768 and a loss of ln 32,768 ≈ 10.40, exactly the loss you see at step 0.

Generation repeats one step: predict a distribution, pick a token, append it, predict again. That's why these models are called *autoregressive*.

GPT models use only the "decoder" half of the original 2017 Transformer, which was an encoder–decoder model for translation. There is no encoder and no cross-attention, just a stack of identical blocks reading the text so far. If you read *Attention Is All You Need*, focus on the right-hand column of its Figure 1 and ignore the arrow coming in from the encoder.

### 3.2 The whole model on one page

```
token ids          (B, T)         e.g. [<|bos|>, "The", " cat", " sat"]     B = batch rows, T = tokens per row
   │  embedding lookup (wte): one learned C-dimensional vector per vocabulary entry
   ▼
x                  (B, T, C)      C = n_embd = 384 in the Mac model
   │  RMSNorm
   ▼
┌───────────── Block, repeated n_layer = 6 times ──────────────┐
│   x = x + Attention(norm(x))     tokens exchange information │
│   x = x + MLP(norm(x))           each token processes alone  │
└──────────────────────────────────────────────────────────────┘
   │  RMSNorm
   ▼
lm_head (linear)   (B, T, V)      V = 32,768 scores ("logits") per position
   │  softmax
   ▼
P(next token | tokens up to this position), for all T positions at once
```

### 3.3 The building blocks

**Tokens and embeddings.** The tokenizer turns text into integer ids. The embedding table `wte` is a matrix with one row of C numbers per vocabulary entry; "embedding a token" just means looking up its row. The rows start random, and training moves tokens that behave similarly to similar vectors.

**The residual stream.** `x`, of shape (B, T, C), is the model's working memory: one vector per position. Each block *reads* a normalized copy of it and *adds* its result: `x = x + f(norm(x))`. Nothing gets overwritten; contributions accumulate. The addition also gives gradients a direct path from the loss back to the early layers, which is what makes deep stacks trainable.

**Attention: communication between positions.** The only place where position *t* can read information from other positions. Part 4 is devoted to it.

**MLP: computation within a position.** Two linear layers with a non-linearity in between, C → 4C → C (384 → 1,536 → 384), applied to every position independently with the same weights. Attention gathers information; the MLP processes what was gathered. Research suggests much of a model's factual knowledge is stored in its MLP weights.

**Normalization.** `norm(x)` rescales each vector to a root-mean-square of 1: x / sqrt(mean(x²) + ε). This keeps the numbers in a stable range however many contributions the residual stream has accumulated. It is applied *before* each sub-layer ("pre-norm").

**Positions.** Attention by itself treats its inputs as an unordered set: "dog bites man" and "man bites dog" contain the same tokens. Order has to be injected. nanochat uses rotary position embeddings (RoPE), which rotate queries and keys by position-dependent angles (section 5.8).

**Output head and loss.** `lm_head` maps each final vector to V logits; softmax turns logits into probabilities; cross-entropy compares them with the actual next token. In training, the targets are simply the inputs shifted by one position:

```
input :  <|bos|>   The    cat    sat    on
target:    The     cat    sat    on     the
```

so one row of T tokens provides T training examples at once.

**Training loop.** Forward pass (compute the loss), backward pass (`loss.backward()`: PyTorch computes the gradient of the loss with respect to every parameter), optimizer step (nudge each parameter against its gradient), repeat.

**Inference.** At each step, take the logits at the last position, divide them by a *temperature* (lower means sharper), optionally keep only the *top-k* candidates, and sample. A **KV cache** avoids recomputing the past (section 4.8).

---

## Part 4: Query, Key, Value: building the intuition

### 4.1 The problem attention solves

After the embedding lookup, each position knows only its own token. In "The animal didn't cross the street because it was too tired", the vector for " it" doesn't know whether "it" is the animal or the street. In "She rowed across the river and tied the boat to the bank", the vector for " bank" doesn't know whether it's a river bank or a money bank, even though the clues " river" and " boat" appear earlier in the same sentence. To understand a token, the model has to pull in information from *the right* other tokens, and which ones are right depends on the content. A fixed rule like "average all previous tokens" would blur everything together. We want each token to *choose*, based on content, what to read.

### 4.2 A soft dictionary lookup

A Python dict does a *hard* lookup: `table[query]` returns the value whose key equals the query exactly. Attention does a *soft* lookup:

1. compare the query with every key, using a dot product, which is large when the two vectors point in similar directions;
2. turn the scores into weights that are positive and sum to 1 (softmax);
3. return the weighted average of the values.

Every entry matches a little, and good matches dominate. Because every step is smooth arithmetic, gradient descent can learn what the queries, keys and values should be.

### 4.3 Three roles for every token

Every token computes three vectors from its current state `x`, using three learned matrices:

| vector | formula | the question it answers | in nanochat |
|---|---|---|---|
| **Query** q | x · W_q | "What am I looking for?" | `self.c_q(x)` |
| **Key** k | x · W_k | "What do I offer? How can I be found?" | `self.c_k(x)` |
| **Value** v | x · W_v | "What do I hand over if someone attends to me?" | `self.c_v(x)` |

Token *i* then computes score(i, j) = q_i · k_j for every token *j* it can see, applies softmax to the scores, and receives Σ_j weight(i, j) · v_j.

Two analogies:

- **A library.** The query is what you type into the catalog search, the keys are the catalog cards (title, subject tags), and the values are the books' contents. You find a book by its card, but you take home its contents.
- **A classroom.** Every student holds up a sign describing what they know (key), has notes to share (value), and has a question (query). Each student listens to classmates in proportion to how well their sign matches the question.

**Original version.** In "…the animal … because it was too tired", the query of " it" might encode "looking for a singular, animate noun earlier in the sentence". The key of " animal" encodes "singular animate noun"; the key of " street" encodes "singular inanimate noun". " animal" scores highest, so the output for " it" is mostly the value of " animal": the information that lets later layers treat "it" as the animal. Nobody programs these features. They are whatever helps next-token prediction most, discovered by gradient descent.

**Adjusted version (causal attention).** The original version quietly relies on a word that " it" can't see. What makes "it" the animal is "tired": in "…because it was too wide", "it" is the street. But " tired" comes *after* " it", and the causal mask (section 4.8) stops a token from reading later tokens. Both sentences start with "The animal didn't cross the street because it was too", so every position up to " too" computes the same vectors in both, and at " it" the model can only guess, perhaps leaning toward " animal", the subject of the sentence. The animal-or-street question gets settled at " tired" instead. The query of " tired" might encode "looking for something earlier in the sentence that can get tired: an animate noun". The key of " animal" matches and the key of " street" doesn't, so the output for " tired" is mostly the value of " animal". In the other sentence, the query of " wide" looks for something that can be wide, and " street" wins. From then on, the vectors at " tired" and later positions carry the answer; the vector at " it" never finds out. The original version holds in an *encoder*, where every token sees the whole sentence, but not in a causal model like nanochat.

**Why three separate matrices?**

- **K separate from V:** what makes a token relevant (its key) isn't the same as the information it should contribute (its value). The catalog card is not the book.
- **Q separate from K:** relevance is asymmetric. " it" looks for nouns, but " animal" isn't looking for pronouns. If W_q = W_k, then q_i · k_j = q_j · k_i, which would force every relation to be symmetric.
- In *self*-attention all three come from the same sequence. (In the encoder–decoder Transformer, *cross*-attention takes its queries from the decoder and its keys and values from the encoder.)

### 4.4 A worked example you can check by hand

Take a toy 2-dimensional space where axis 1 means "noun-ness" and axis 2 means "verb-ness", three tokens, and one-hot values so the output shows the mixing weights directly:

| token | key k | value v |
|---|---|---|
| cat | [2, 0] | [1, 0, 0] |
| sat | [0, 2] | [0, 1, 0] |
| it | [1, 0] | [0, 0, 1] |

The query of "it" is [2, 0] ("where's a noun?") and d = 2:

| token | q·k | q·k / √2 | e^(score) | softmax |
|---|---|---|---|---|
| cat | 4 | 2.828 | 16.92 | 16.92 / 22.03 = **0.768** |
| sat | 0 | 0.000 | 1.00 | 1.00 / 22.03 = **0.045** |
| it | 2 | 1.414 | 4.11 | 4.11 / 22.03 = **0.187** |

The output for "it" is 0.768 · v_cat + 0.045 · v_sat + 0.187 · v_it = [0.77, 0.05, 0.19]: mostly "cat". Section 1 of `python -m tutorials.tutorial_ant.explore_attention` prints exactly this table.

### 4.5 The same thing with matrices

For one head over a sequence of T tokens, stack the vectors as rows, so Q, K and V are T × d matrices:

```
S = Q Kᵀ / √d          T × T    S[i, j] = how well token i's query matches token j's key
S[i, j] = −∞ if j > i           causal mask: no peeking at the future
A = softmax(S)         T × T    row by row; each row sums to 1
Y = A V                T × d    row i = token i's weighted mix of values
```

The attention matrix A is lower-triangular (numbers made up for illustration):

```
              keys →   <bos>    The    cat    sat
queries ↓
<bos>                   1.00
The                     0.70   0.30
cat                     0.20   0.50   0.30
sat                     0.10   0.15   0.60   0.15
```

Row "sat" reads: while processing "sat", take 60% of the information from "cat".

In PyTorch, with q, k, v of shape (B, H, T, D):

```python
scores = q @ k.transpose(-2, -1) / math.sqrt(D)          # (B, H, T, T)
causal = torch.ones(T, T, dtype=torch.bool).tril()       # True on and below the diagonal
scores = scores.masked_fill(~causal, float("-inf"))      # e^(−∞) = 0, so future tokens get zero weight
weights = scores.softmax(dim=-1)
y = weights @ v                                          # (B, H, T, D)
```

This is exactly what `F.scaled_dot_product_attention(q, k, v, is_causal=True)` computes, in one fused, memory-efficient call. Section 2 of the tutorial script checks that the two agree to within about 10⁻⁶.

### 4.6 Why divide by √d, and what QK-norm adds

If q and k have d independent entries with variance 1, their dot product has variance d. With d = 64 the scores would typically be around ±8, and the softmax of large numbers is nearly one-hot: the model would latch onto a single token, and the gradients for all the others would vanish. Dividing by √d brings the scores back to unit scale.

nanochat goes further with **QK-norm**: it RMS-normalizes every query and key, so each has length √d, and then multiplies both by 1.2. By the Cauchy–Schwarz inequality the score is then bounded: |q·k| / √d ≤ 1.2² · √d, about ±11.5 for d = 64 and ±16.3 for d = 128. Bounded scores can't saturate the softmax, which makes training more stable. The tutorial script prints "RMS of every q vector: 1.200" as evidence.

### 4.7 Multiple heads

One attention pattern per token is limiting: " it" may need its antecedent, the previous word and the verb all at once. So the C = 384 dimensions are split into H = 6 *heads* of D = 64 dimensions each. Each head has its own slice of W_q, W_k and W_v, computes its own T × T attention matrix, and returns its own 64-dimensional result. The six results are concatenated back into 384 numbers and mixed by an output matrix (`c_proj`, usually written W_o).

Researchers who inspect trained models find specialized heads: *previous-token heads* that always look one step back; *induction heads* that find the previous occurrence of the current token and copy what followed it; heads that track brackets, quotes or syntax. Many heads also park unused attention on the first token, `<|bos|>`, an "attention sink" that acts as a do-nothing default. Once you have trained a model, look for these with `python -m tutorials.tutorial_ant.explore_attention --source base`.

In code, splitting into heads costs nothing. It's a reshape: `.view(B, T, n_head, head_dim)`.

### 4.8 Causal masking, parallel training and the KV cache

The causal mask has two big consequences.

1. **Parallel training.** Every position predicts its next token from its own prefix only. So one forward pass over a row of T tokens produces T honest predictions, and the loss averages over all of them. Section 4 of the tutorial script demonstrates it: change the *last* token, and the outputs at every *earlier* position stay exactly the same.
2. **The KV cache.** Because the past never sees the future, the keys and values of earlier tokens never change while text is being generated. So inference computes each token's k and v once and stores them. To produce the next token, the model computes q, k and v for the newest token only, appends its k and v to the cache, and lets the one new query attend over all cached keys. Without a cache, generating n tokens would re-process the whole prefix n times. The tutorial script checks that token-by-token decoding with a cache gives the same logits as the full pass, up to floating-point rounding.

For the Mac model the cache costs 6 layers × 2 (k and v) × 6 heads × 64 dimensions × 4 bytes = 18 KB per token. For large models it reaches gigabytes, which motivates the next idea.

### 4.9 Grouped-query attention (GQA)

GQA uses fewer key/value heads than query heads (`n_kv_head < n_head`): several query heads share one key/value head, which shrinks the KV cache. nanochat supports it (`n_kv_head` in `GPTConfig`, `enable_gqa` in the attention call), but its training script sets `n_kv_head = n_head`, which is ordinary multi-head attention.

### 4.10 Common misconceptions

- *"Q, K and V are three different inputs."* In self-attention all three are computed from the same x. They are three learned views of it.
- *"Attention weights explain the model."* They show where a head read from, not what it did with the information. Large weights on `<|bos|>` often mean "nothing worth reading".
- *"Attention is symmetric."* In general q_i · k_j ≠ q_j · k_i, and with the causal mask an earlier token can't attend to a later one at all.
- *"Position information lives in the values."* With RoPE it lives only in q and k: position decides *whom a token listens to*, not *what it hears*.

---

## Part 5: Code walkthrough: where each concept lives

The whole model is in `nanochat/gpt.py`. The shapes below use the Mac configuration: B = 32 rows, T = 512 tokens, C = 384, H = 6 heads, D = 64, V = 32,768.

### 5.1 Concept → code map

| concept | code | location |
|---|---|---|
| hyperparameters | `GPTConfig` | [gpt.py L44–65](../../nanochat/gpt.py#L44-L65) |
| RMSNorm | `norm()` | [gpt.py L71–74](../../nanochat/gpt.py#L71-L74) |
| linear layer (mixed precision) | `Linear` | [gpt.py L80–86](../../nanochat/gpt.py#L80-L86) |
| rotary position embedding | `apply_rotary_emb`, `_precompute_rotary_embeddings` | [gpt.py L101–114](../../nanochat/gpt.py#L101-L114), [L425–445](../../nanochat/gpt.py#L425-L445) |
| self-attention | `CausalSelfAttention` | [gpt.py L121–219](../../nanochat/gpt.py#L121-L219) |
| ↳ Q, K, V projections and head split | `c_q`, `c_k`, `c_v`, `.view(B, T, H, D)` | [gpt.py L133–135](../../nanochat/gpt.py#L133-L135), [L151–153](../../nanochat/gpt.py#L151-L153) |
| ↳ QK-norm | `norm(q), norm(k)`, `* 1.2` | [gpt.py L173–178](../../nanochat/gpt.py#L173-L178) |
| ↳ softmax(QKᵀ/√d)·V with causal mask | `flash_attn.flash_attn_func(..., causal=True)` | [gpt.py L183–190](../../nanochat/gpt.py#L183-L190); Mac fallback in [flash_attention.py L105–206](../../nanochat/flash_attention.py#L105-L206) |
| ↳ merge heads, output projection W_o | `.view(B, T, -1)`, `c_proj` | [gpt.py L212–218](../../nanochat/gpt.py#L212-L218) |
| feed-forward network | `MLP` | [gpt.py L225–240](../../nanochat/gpt.py#L225-L240) |
| Transformer block (pre-norm, residual) | `Block` | [gpt.py L247–258](../../nanochat/gpt.py#L247-L258) |
| token embedding, block stack, output head | `GPT.__init__` | [gpt.py L288–295](../../nanochat/gpt.py#L288-L295) |
| weight initialization | `init_weights` | [gpt.py L335–419](../../nanochat/gpt.py#L335-L419) |
| full forward pass, logits, loss | `GPT.forward` | [gpt.py L656–749](../../nanochat/gpt.py#L656-L749) |
| naive generation | `GPT.generate` | [gpt.py L753–794](../../nanochat/gpt.py#L753-L794) |
| KV cache, sampling, chat generation | `KVCache`, `sample_next_token`, `Engine.generate` | [engine.py L131–425](../../nanochat/engine.py#L131-L425) |
| targets = inputs shifted by one | `row_buffer[:, :-1]`, `row_buffer[:, 1:]` | [dataloader.py L244–245](../../nanochat/dataloader.py#L244-L245) |
| training step | forward, backward, optimizer | [base_train.py L828–896](../../scripts/base_train.py#L828-L896) |

### 5.2 The skeleton

Strip away the refinements and `GPT.forward` is the textbook GPT. This is pseudocode, not runnable:

```python
def forward(idx, targets):                   # idx: (B, T) token ids
    x = norm(wte(idx))                       # (B, T, C)
    for block in blocks:
        x = x + attn(norm(x))                # communicate
        x = x + mlp(norm(x))                 # compute
    logits = lm_head(norm(x))                # (B, T, V)
    return cross_entropy(logits, targets)

def attn(x):                                 # x: (B, T, C)
    q = (x @ W_q).view(B, T, H, D)
    k = (x @ W_k).view(B, T, H, D)
    v = (x @ W_v).view(B, T, H, D)
    q, k = rope(q), rope(k)                  # inject positions
    q, k = norm(q), norm(k)                  # QK-norm
    y = softmax(q·kᵀ/√D + causal_mask) · v   # per head: (B, T, H, D)
    return y.view(B, T, C) @ W_o

def mlp(x):
    return relu(x @ W_fc) ** 2 @ W_proj      # C → 4C → C
```

Read the real code with this skeleton in mind; everything else is a refinement.

### 5.3 `GPTConfig`, and how `--depth` sets the size

```python
@dataclass
class GPTConfig:
    sequence_len: int = 2048    # T: maximum context length
    vocab_size: int = 32768     # V
    n_layer: int = 12           # number of blocks
    n_head: int = 6             # query heads
    n_kv_head: int = 6          # key/value heads (GQA when smaller than n_head)
    n_embd: int = 768           # C: width of the residual stream
    window_pattern: str = "SSSL"
```

(Comments rewritten for this tutorial.) `scripts/base_train.py` fills it in from `--depth` in `build_model_meta` ([L272–290](../../scripts/base_train.py#L272-L290)): `n_embd = depth × aspect_ratio` (64), rounded up to a multiple of `--head-dim`, and `n_head = n_embd / head_dim`. For `--depth=6 --head-dim=64` that gives n_embd = 384 and n_head = n_kv_head = 6.

### 5.4 `GPT.__init__`: the parts list

```python
self.transformer = nn.ModuleDict({
    "wte": nn.Embedding(padded_vocab_size, config.n_embd),                                  # token embedding table (V, C)
    "h": nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layer)]),  # the blocks
})
self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)                         # unembedding, C → V
```

- `nn.Module` is PyTorch's base class for anything with parameters. Assigning modules as attributes registers their parameters, so `model.parameters()` finds all of them and `print(model)` prints this tree.
- The vocabulary is padded to a multiple of 64 for efficiency (32,768 already is one); the extra logits are sliced off in `forward`.
- `wte` and `lm_head` are separate matrices ("untied"). GPT-2 used one matrix for both.
- The rest of `__init__` creates nanochat's refinements (section 5.12) and precomputes the RoPE tables as *buffers*: tensors that move with the model but aren't trained.
- **The meta device.** The training script builds the model under `torch.device("meta")`, which records shapes and dtypes but allocates no memory. `model.to_empty(device=...)` then allocates real, uninitialized storage, and `init_weights()` fills it ([base_train.py L292–302](../../scripts/base_train.py#L292-L302)). That's why the docstring warns against real computation inside `__init__`.

The code above shows only the textbook part. This is everything `__init__` creates, drawn at the point where `forward` uses it. Every ● or ○ is an attribute of `GPT`, labeled with its type and shape: ● is trained by the optimizer, ○ is fixed. Text outside the boxes is computation in `forward`, where `x[t]` is the vector at position *t* and `[:24]` takes its first 24 numbers.

```
  idx: token ids (B, T)
             │
             ▼
  ┌─────────────────────┐
  │ ● transformer.wte   │
  │   Embedding (V, C)  │
  └──────────┬──────────┘
             │ norm
             ▼                 ┌─────────────────┬──────────────────┐
           smear         ◄─────┤ ● smear_gate    │ ● smear_lambda   │
             │                 │   Linear 24 → 1 │   Parameter (1,) │
             │                 └─────────────────┴──────────────────┘
             │                     gate = smear_lambda · sigmoid(smear_gate(x[t][:24]))
             │                     x[t] = x[t] + gate · x[t−1]
             │
             ├──► x0               kept, so that every layer can blend it back in
             │
┌────────────┼───────────────── repeated for each layer i = 0 … n_layer−1 ─────────────────────┐
│            ▼                 ┌────────────────────────┬────────────────────────┐             │
│       blend in x0      ◄─────┤ ● resid_lambdas        │ ● x0_lambdas           │             │
│            │                 │   Parameter (n_layer,) │   Parameter (n_layer,) │             │
│            │                 └────────────────────────┴────────────────────────┘             │
│            │                     x = resid_lambdas[i] · x + x0_lambdas[i] · x0               │
│            ▼                                                                                 │
│ ┌─────────────────────┐      ┌─────────────────────────┬────────────────┬──────────────────┐ │
│ │ ● transformer.h     │◄─────┤ ● value_embeds          │ ○ cos, sin     │ ○ window_sizes   │ │
│ │   n_layer × Block   │      │   Embedding (V, kv_dim) │   RoPE buffers │   list of tuples │ │
│ │   (attn, then mlp)  │      └─────────────────────────┴────────────────┴──────────────────┘ │
│ └──────────┬──────────┘          looked up from idx,       rotate q and k   how far back     │
│            │                     added to v on every       by position      attention looks  │
│            │                     other layer                                                 │
│            │                                                                                 │
│            ├──► x_backout        kept once, after layer n_layer // 2                         │
└────────────┼─────────────────────────────────────────────────────────────────────────────────┘
             ▼                 ┌──────────────────┐
          backout        ◄─────┤ ● backout_lambda │
             │                 │   Parameter (1,) │
             │                 └──────────────────┘
             │                     x = x − backout_lambda · x_backout
             │ norm
             ▼
  ┌─────────────────────┐
  │ ● lm_head           │
  │   Linear C → V      │
  └──────────┬──────────┘
             ▼
     logits (B, T, V)
```

- The boxes on the left are the textbook GPT of section 5.2. On the right, `cos` and `sin` are the RoPE tables (5.8); everything else is a refinement you can skip on a first read (5.12).
- `value_embeds` has a table for every other layer only, counting back from the last one: layers 1, 3 and 5 in the 6-layer Mac model. `kv_dim` is `n_kv_head × head_dim`, which is 384 here, the same as C.
- Two plain settings are left out: `config`, and `rotary_seq_len`, the number of positions in the `cos` and `sin` tables (10 × `sequence_len`).

### 5.5 `GPT.forward`, step by step

Lightly condensed from L656–749, with shapes added:

```python
B, T = idx.size()                                              # (32, 512)
T0 = 0 if kv_cache is None else kv_cache.get_pos()             # where in the sequence we are
cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T]           # RoPE angles for these positions

x = self.transformer.wte(idx)                                  # (32, 512, 384) embedding lookup
x = x.to(COMPUTE_DTYPE)
x = norm(x)
# ... smear (5.12) ...
x0 = x
for i, block in enumerate(self.transformer.h):
    x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0    # (5.12)
    ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
    x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache) # (32, 512, 384)
# ... backout (5.12) ...
x = norm(x)

logits = self.lm_head(x)                                       # (32, 512, 32768): 2.1 GB in fp32!
logits = logits[..., :self.config.vocab_size]                  # drop the padding
logits = logits.float()
logits = 15 * torch.tanh(logits / 15)                          # soft-cap to (−15, 15)

if targets is not None:
    return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
return logits
```

- Logits for all B × T positions are computed at once. That is the largest tensor in training: 32 × 512 × 32,768 floats ≈ 2.1 GB.
- `view(-1, V)` flattens the logits to (B·T, V), so `cross_entropy` sees 16,384 independent classification problems. `ignore_index=-1` skips masked targets (used by SFT).
- Called without `targets`, `forward` returns the logits: that's the inference path.

### 5.6 `Block`: pre-norm residual

```python
def forward(self, x, ve, cos_sin, window_size, kv_cache):
    x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
    x = x + self.mlp(norm(x))
    return x
```

The whole Transformer block in two lines. The sub-layers see a normalized copy; their outputs are added to the unnormalized stream. (The original 2017 Transformer normalized *after* the addition, "post-norm"; pre-norm trains more reliably in deep stacks.)

### 5.7 `CausalSelfAttention`: Q, K and V in the flesh

The constructor (L122–141), with sizes for the Mac model:

```python
self.head_dim = self.n_embd // self.n_head                                    # D = 384 / 6 = 64
self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)      # W_q: 384 → 384
self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)   # W_k: 384 → 384
self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)   # W_v: 384 → 384
self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)                   # W_o: 384 → 384
```

One matrix per role holds all the heads side by side: head *h* owns output columns 64·h through 64·h + 63.

The forward pass (L143–219), annotated:

```python
B, T, C = x.size()                                                    # (32, 512, 384)
q = self.c_q(x).view(B, T, self.n_head, self.head_dim)                # (32, 512, 6, 64) queries
k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)             # (32, 512, 6, 64) keys
v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)             # (32, 512, 6, 64) values
# ... on alternate layers, value embeddings are mixed into v (5.12) ...
cos, sin = cos_sin
q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)   # positions (5.8)
q, k = norm(q), norm(k)                                               # QK-norm (4.6)
q = q * 1.2
k = k * 1.2
if kv_cache is None:                                                  # training / full pass
    y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)   # (32, 512, 6, 64)
else:                                                                 # generation with a cache (5.11)
    ...
y = y.contiguous().view(B, T, -1)                                     # concatenate the heads: (32, 512, 384)
y = self.c_proj(y)                                                    # mix the heads: W_o
return y
```

Mapping to Part 4: lines 151–153 are q = x·W_q, k = x·W_k, v = x·W_v, plus the split into heads; line 190 is softmax(QKᵀ/√D + mask)·V for all heads at once; lines 216–218 concatenate the heads and apply W_o. `.view()` reinterprets the same memory with a new shape, without copying: the last dimension of 384 is read as 6 × 64.

**What happens inside `flash_attn_func` on a Mac.** `nanochat/flash_attention.py` uses Flash Attention 3, a fused CUDA kernel, on supported NVIDIA GPUs, and falls back to PyTorch's `F.scaled_dot_product_attention` (SDPA) everywhere else, including your Mac:

```python
def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    if USE_FA3:
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)
    q = q.transpose(1, 2)            # (B, T, H, D) → (B, H, T, D): SDPA wants heads before time
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    y = _sdpa_attention(q, k, v, window_size, enable_gqa)
    return y.transpose(1, 2)         # back to (B, T, H, D)
```

(Docstring and comments trimmed.) `_sdpa_attention` calls `F.scaled_dot_product_attention(q, k, v, is_causal=True)` for ordinary causal attention, and builds an explicit boolean mask for sliding windows and for chunked inference. The default scale is 1/√D. The tutorial script's `attention_by_hand` writes the formula out with `einsum` and checks it against this call.

### 5.8 Rotary position embeddings (RoPE)

Excerpted from L425–445 and L101–114:

```python
def _precompute_rotary_embeddings(self, seq_len, head_dim, base=100000, device=None):
    channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (base ** (channel_range / head_dim))    # D/2 frequencies, from 1 rad/token down to ~1.4e-5
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)                          # angle[t, i] = t * inv_freq[i]
    cos, sin = freqs.cos(), freqs.sin()
    ...
    return cos, sin                                           # shaped (1, seq_len, 1, D/2): broadcast over batch and heads

def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]       # pair dimension i with dimension i + D/2
    y1 = x1 * cos + x2 * sin              # rotate each pair by its angle
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)
```

Think of each 64-dimensional head vector as 32 two-dimensional pairs. RoPE rotates pair *i* by the angle t·ωᵢ, where *t* is the token's position. Fast-turning pairs (ω = 1 radian per token) tell neighbors apart; slow ones (ω ≈ 10⁻⁵) still differ across thousands of tokens. Think of clock hands running at many different speeds.

Why it works: rotations compose, R(a)ᵀ R(b) = R(b − a). For a query at position m and a key at position n, (R(m)q) · (R(n)k) = qᵀ R(m)ᵀ R(n) k = qᵀ R(n − m) k. The attention score depends only on *how far apart* the two tokens are, not on where they are. Section 3 of the tutorial script prints q·k for the position pairs (5, 3), (60, 58) and (600, 598), which are identical, and for other distances, which differ.

Design notes:

- RoPE touches only q and k, never v, and nothing is added to the embeddings. GPT-2 instead learned a separate table of position vectors and added it to the token embeddings.
- `rotary_seq_len = 10 × sequence_len` precomputes more positions than training ever uses; during cached generation, `T0` offsets the angles to the current position.
- The comment at L102–103 notes that nanochat rotates by −θ, the transpose of the textbook convention. That changes nothing, because only relative angles matter.
- Rotations preserve length, so applying QK-norm after RoPE gives the same result as applying it before.

### 5.9 `MLP`

```python
self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)     # 384 → 1536
self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)   # 1536 → 384

def forward(self, x):
    x = self.c_fc(x)
    x = F.relu(x).square()        # ReLU²: max(0, x)²
    x = self.c_proj(x)
    return x
```

The MLP is applied to each position separately: a linear layer on a (B, T, C) tensor acts on the last dimension only. The 4× expansion gives the network room to compute, and the non-linearity is what makes it more than one big matrix multiplication. GPT-2 used GELU; nanochat uses ReLU², which the Primer paper (So et al., 2021) found to train faster.

### 5.10 `norm` and `Linear`

```python
def norm(x):
    return F.rms_norm(x, (x.size(-1),))     # x / sqrt(mean(x²) + eps), over the last dimension

class Linear(nn.Linear):
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))
```

- This RMSNorm has no learnable gain, so it is a plain function rather than a module. LayerNorm (used by GPT-2) also subtracts the mean and has a learnable scale and bias.
- `Linear` computes x·Wᵀ with no bias. Casting the weight to the activation's dtype implements mixed precision: weights are stored in fp32 for the optimizer while matrix multiplications run in bf16 on modern NVIDIA GPUs. On a Mac everything is fp32 by default, so the cast does nothing.

### 5.11 Inference: `generate`, `Engine` and `KVCache`

`GPT.generate` (L753–794) is the simplest possible sampler. Lightly condensed:

```python
for _ in range(max_tokens):
    logits = self.forward(ids)                    # re-runs the WHOLE sequence every time
    logits = logits[:, -1, :]                     # only the last position predicts the next token
    if top_k is not None and top_k > 0:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float('Inf')     # keep only the k best candidates
    if temperature > 0:
        probs = F.softmax(logits / temperature, dim=-1)
        next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
    else:
        next_ids = torch.argmax(logits, dim=-1, keepdim=True)
    ids = torch.cat((ids, next_ids), dim=1)
    yield next_ids.item()
```

It is correct, but generating the n-th token costs a full pass over n tokens.

`Engine.generate` in `nanochat/engine.py`, used by `chat_cli` and the evaluations, does it properly:

1. **Prefill.** Run the whole prompt once with a fresh `KVCache`; each layer's attention writes its k and v into the cache (`flash_attn_with_kvcache`, gpt.py L191–210).
2. **Decode.** Feed only the newly sampled token (T = 1). RoPE uses `T0 = kv_cache.get_pos()`, so the new token gets the right angle; its query attends over every cached key; after the last layer, `kv_cache.advance(T)` moves the position forward.
3. **Tool use.** When the model writes `<|python_start|> … <|python_end|>`, the engine evaluates the expression with a tiny calculator and forces the result back into the token stream between `<|output_start|>` and `<|output_end|>`.

The cache holds keys and values in tensors of shape (n_layer, B, T_max, n_kv_head, D) ([engine.py L131–217](../../nanochat/engine.py#L131-L217)). `sample_next_token` (engine.py L228–249) implements temperature and top-k sampling.

### 5.12 nanochat's refinements (skip these on a first read)

Modern tricks layered on top of the textbook design; each takes a few lines.

| refinement | where in gpt.py | what it does |
|---|---|---|
| QK-norm, ×1.2 | L173–178 | bounded, stable attention scores (4.6) |
| logit soft-cap | L730–737 | `15·tanh(logits/15)` keeps logits within (−15, 15) |
| untied embeddings | L289, L295 | separate input table and output matrix |
| ReLU² | L237 | MLP activation |
| no biases, no learnable norm parameters | everywhere | fewer parameters, simpler code |
| sliding windows (`SSSL`) | L447–480 | on GPUs, 3 of every 4 layers attend only to the last quarter of the context (512 of 2,048 tokens); every 4th layer and the last layer see everything. The Mac run uses `L` (full context) everywhere |
| value embeddings | L319, L155–164 | on alternating layers, a per-token embedding is added to v through a learned gate, giving attention direct access to token identity at every depth |
| smear | L676–700 | mixes a gated fraction of the previous token's embedding into each position: cheap two-token (bigram) information before any attention happens |
| `resid_lambdas`, `x0_lambdas` | L302–303, L713 | learned per-layer scalars that rescale the residual stream and blend the initial embedding `x0` back in |
| backout | L312, L719–725 | subtracts a learned fraction of the mid-network residual stream before the final norm |
| zero-initialized output projections | L372–374 | the attention and MLP `c_proj` weights start at 0, so every block initially adds nothing and the network starts out as embedding → lm_head. With `lm_head` also initialized tiny (std 0.001), the first predictions are nearly uniform, hence the loss of ≈ ln V at step 0 |
| Muon optimizer | `nanochat/optim.py` | the 2-D weight matrices in the blocks are updated with Muon (momentum followed by an orthogonalization of the update); embeddings, `lm_head` and scalars use AdamW |

### 5.13 The training loop

Condensed from base_train.py L828–896:

```python
for micro_step in range(grad_accum_steps):
    loss = model(x, y)                    # forward: mean cross-entropy over B×T predictions
    loss = loss / grad_accum_steps        # gradients add up across micro-steps
    loss.backward()                       # backward: fills p.grad for every parameter
    x, y, dataloader_state_dict = next(train_loader)
lrm = get_lr_multiplier(step)
for group in optimizer.param_groups:
    group["lr"] = group["initial_lr"] * lrm
optimizer.step()                          # update the weights
model.zero_grad(set_to_none=True)         # clear the gradients for the next step
```

Every Transformer is trained by some version of these lines. Note the earlier `model = torch.compile(model, dynamic=False)` (L432): it's why breakpoints inside the model don't fire during normal training (section 1.4).

### 5.14 nanochat vs. the original Transformer vs. GPT-2

| | Transformer (2017) | GPT-2 (2019) | nanochat |
|---|---|---|---|
| layout | encoder–decoder | decoder only | decoder only |
| positions | fixed sinusoids added to embeddings | learned table added to embeddings | RoPE on q and k |
| normalization | LayerNorm after each sub-layer | LayerNorm before each sub-layer, plus a final one | parameter-free RMSNorm before each sub-layer, after the embedding, at the end, and on q and k |
| MLP activation | ReLU | GELU | ReLU² |
| biases | yes | yes | none |
| embedding and output weights | shared | shared | separate |
| attention | multi-head | multi-head | multi-head (GQA-capable), optional sliding windows |
| context / vocabulary | — / ~37K BPE | 1,024 / 50,257 | 2,048 (512 on the Mac) / 32,768 |
| regularization | dropout, label smoothing | dropout | none |
| optimizer | Adam | Adam | Muon + AdamW |

---

## Part 6: Exercises

1. **Predict, then run.** Before running `python -m tutorials.tutorial_ant.explore_attention`, compute the softmax weights of section 4.4 by hand. Then predict what happens if the query of "it" is [0, 2] instead, and edit `toy_qkv()` to check. *(Answer: the scores become 0, 2.83, 0, and "sat" wins with weight 0.894.)*

2. **Shapes in the debugger.** Set a breakpoint at gpt.py line 151 and run the **Tutorial: explore_attention** configuration. Write down the shapes of `x`, `q`, `k`, `v`, and of `y` after line 216, and check that C = n_head × head_dim. *(The script's random model has C = 128 and 4 heads of 32, with T = 10.)*

3. **Count the parameters.** For depth 6 (C = 384, V = 32,768), derive each count by hand, then compare with the "Parameter counts" table printed at the start of training:
   - `wte` = V × C = 12,582,912, and `lm_head` the same;
   - each block: attention 4C² = 589,824, MLP 2 · C · 4C = 1,179,648, total 1,769,472; six blocks plus three value-embedding gates of 12 × 6 = 72 parameters each give **10,617,048**;
   - value embeddings on layers 1, 3 and 5: 3 × V × C = 37,748,736;
   - scalars: 6 + 6 + 24 + 1 + 1 = 38;
   - total **73,531,646**.

   Which group is largest, and why does it barely cost any compute? *(Embeddings are lookups: no multiplications.)*

4. **Why does the loss start at 10.40?** Use `init_weights` (L335–419) to explain. *(Hint: what do zero-initialized `c_proj` weights and a tiny `lm_head` imply about the first logits?)*

5. **Sampling knobs.** Ask `chat_cli` the same question with `-t 0` (greedy), `-t 0.6` and `-t 1.5`, then with `-k 1` versus `-k 50`. Explain what you see using `sample_next_token` in `engine.py`.

6. **Look at learned attention.** After pretraining, run `python -m tutorials.tutorial_ant.explore_attention --source base --layer 0`, then `--layer 5`. Find a previous-token head and a head that attends mostly to `<|bos|>`. With `--group dev` installed, add `--plot attention.png` and open the image. Then try a repeated phrase, such as `--text "Harry Potter went to the store. Harry Potter bought milk."`. In later layers, look for a head where tokens in the second sentence attend to the token *after* their first occurrence (the second " Harry" attending to the first " Potter"). That's an induction head, if your model has formed one.

7. **Mini-research: ablations.** Each run takes about 10 minutes with `--num-iterations=500` on an M3 Pro. Compare the final "Validation bpb", and use `--model-tag` to keep runs apart (for example `--model-tag=abl_gelu`). Change one thing at a time, and undo it with `git stash` or `git checkout`. Ideas:
   - replace `F.relu(x).square()` with `F.gelu(x)`;
   - remove the `* 1.2` on q and k, or remove QK-norm entirely;
   - `--depth=4` versus `--depth=8`;
   - `--head-dim=128` (3 heads) versus `--head-dim=32` (12 heads).

   A single short run is noisy, so repeat a run before trusting a small difference.

8. **Write attention yourself.** In `CausalSelfAttention.forward`, temporarily replace the `flash_attn.flash_attn_func(...)` call with the explicit formula: copy `attention_by_hand` from the tutorial script, which takes and returns the (B, T, H, D) layout (keep only its first return value). Run the CPU debug configuration and compare the loss with the original code. Then revert.

---

## Part 7: Troubleshooting

| symptom | cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'nanochat'` | Run from the repo root as a module: `python -m scripts.base_train`, not `python scripts/base_train.py`. In the editor, use the `launch.json` configurations. |
| `MPS available: False` | You need Apple Silicon and an arm64 Python: `python -c "import platform; print(platform.machine())"` must print `arm64`, not `x86_64` (Rosetta). Sandboxed shells, such as an AI agent's sandbox, can also hide the GPU; run in your own terminal. |
| Downloads fail with `403 Client Error: Forbidden`, or return a "Blocked Site" page | A network filter (a company web proxy or a campus firewall) is blocking huggingface.co, where all of nanochat's datasets live. Ask your IT department for access, or use a machine and network where it is allowed. |
| `RuntimeError: Tensor for argument #3 'weight' is on CPU, but expected it to be on GPU` | You set `TORCH_COMPILE_DISABLE=1` while training on MPS; the fused optimizer step needs `torch.compile` there. Debug on the CPU (`--device-type=cpu`) or leave compilation on. |
| Breakpoints inside `gpt.py` never hit during training | `torch.compile` is running the model. Use the `explore_attention` configuration or the CPU debug configuration (section 1.4). |
| Training is slow, or stops when the laptop sleeps | Use `caffeinate -i …`, keep the charger plugged in and the lid open, and close other GPU-heavy apps. |
| Memory pressure, swapping | Use `--device-batch-size=16` or `8` (same results, via gradient accumulation), or `NANOCHAT_DTYPE=bfloat16`. |
| `bf16_mfu: 0.00`, `Peak memory usage: 0.00MiB` | These statistics are only measured on NVIDIA GPUs. |
| "Flash Attention 3 not available, using PyTorch SDPA fallback" | Expected on a Mac. |
| `python -m nanochat.engine` crashes | Its self-test calls `torch.cuda.synchronize()`. Use `chat_cli` or the base-model snippet in Part 2 step 5. |
| `git status` shows `uv.lock` as modified | Harmless; see the note in section 1.3. For the exact committed versions: `git checkout uv.lock`, then `uv sync --extra cpu --frozen`. |
| `code` or `cursor`: command not found | Install the shell command from the Command Palette (sections 1.4 and 1.5). After the Cursor → Grok Build rename, an old `/usr/local/bin/cursor` link may point at an app that no longer exists. |

---

## Part 8: Further reading and glossary

### Reading list

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017): the original Transformer.
- Jay Alammar, [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): a picture for every step.
- 3Blue1Brown, [Attention in transformers](https://www.3blue1brown.com/lessons/attention): the best visual intuition for queries, keys and values.
- Andrej Karpathy, [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY), and [nanoGPT](https://github.com/karpathy/nanoGPT), nanochat's predecessor.
- Harvard NLP, [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/): the paper as runnable code.
- Su et al., [RoFormer](https://arxiv.org/abs/2104.09864): rotary position embeddings.
- Ainslie et al., [GQA](https://arxiv.org/abs/2305.13245): grouped-query attention.
- Zhang and Sennrich, [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467): RMSNorm.
- So et al., [Primer](https://arxiv.org/abs/2109.08668): the ReLU² activation.
- Keller Jordan, [Muon](https://kellerjordan.github.io/posts/muon/): the optimizer used for the weight matrices.
- nanochat's own guides, linked from the [README](../../README.md#guides), and [dev/LOG.md](../../dev/LOG.md), the experiment log behind many of the design decisions.

### Glossary

| term | meaning |
|---|---|
| token | a piece of text (word, sub-word or byte sequence) with an integer id |
| vocabulary | the set of all tokens; 32,768 in nanochat |
| embedding | the learned vector for a token, looked up from the table `wte` |
| residual stream | the per-position vector `x` that every block reads from and adds to |
| query / key / value | three learned projections of each token: what it looks for, how it can be found, what it passes on |
| attention head | one independent query/key/value attention computation over a slice of the dimensions |
| causal mask | blocks attention to later positions, so each prediction only uses the past |
| MLP | the per-position feed-forward network inside each block |
| RMSNorm | rescales a vector to root-mean-square 1 |
| RoPE | rotary position embedding: rotates q and k by position-dependent angles |
| logits | unnormalized scores, one per vocabulary entry; softmax turns them into probabilities |
| cross-entropy | the loss −ln p(correct next token) |
| bits per byte (bpb) | the loss expressed per byte of text, independent of the tokenizer |
| KV cache | stored keys and values of past tokens, reused during generation |
| prefill / decode | processing the prompt in one pass / generating one token per pass |
| temperature, top-k | sampling controls: sharpen or flatten the distribution / keep only the k best tokens |
| base model | the pretrained next-token predictor |
| SFT | supervised fine-tuning on conversations, producing the chat model |
| MPS | Metal Performance Shaders, PyTorch's GPU backend on Apple Silicon |
| SDPA | `torch.nn.functional.scaled_dot_product_attention`, PyTorch's built-in fused attention |
| FA3 | Flash Attention 3, a fast attention kernel for recent NVIDIA GPUs |
| `torch.compile` | turns a model's Python code into optimized kernels; faster, but hides the code from the debugger |
| checkpoint | saved weights (`model_*.pt`), optimizer state (`optim_*.pt`) and metadata (`meta_*.json`) |
