# Inside NanoChat’s Transformer on a Mac

Which word belongs in each blank?

```text
red  dot is ___
blue dot is ___
```

A predictor that only sees `is` must make the same guess twice. A Transformer can use the first word to make two different guesses. **How does information from the first position reach the third, and how does the program learn to use it?** We will follow that information through the actual Python implementation, measure one attention head, and see what changes after one optimizer update.

You need Python functions, classes, loops and basic arrays. A **tensor** is a multidimensional array. A **parameter** is a number the model can learn. An **activation** is a number it computes for a particular input. You can follow the examples without having trained a neural network.

| Route | What you will do |
|---|---|
| [1. Set up macOS](#1-set-up-macos) | Use one Python environment in VS Code or Grok Build. |
| [2. Run the five-token lab](#2-run-the-five-token-lab) | Train on two sentences without downloading any text. Set breakpoints. |
| [3. Follow the tensors](#3-follow-the-tensors) | Go from IDs to predictions with the [GPT.forward diagram](gpt-forward.svg). |
| [4. Calculate attention](#4-calculate-attention) | Work out Q, K, V and a causal mask by hand, then compare with a real head. |
| [5. Read a block](#5-read-a-block) | Separate residual addition, RMSNorm and the feed-forward network. |
| [6. Follow the gradient](#6-follow-the-gradient) | Understand the loss, backpropagation and the first update. |
| [7. Pretrain on text](#7-pretrain-on-text) | Train a tokenizer, run the repository trainer and save a checkpoint on CPU or MPS. |
| [8. Generate text](#8-generate-text) | Inspect probabilities and step through cached inference. |
| [9. Teach two chat replies](#9-teach-two-chat-replies) | Fine-tune the checkpoint locally and test the actual chat CLI. |
| [10. Check your understanding](#10-check-your-understanding) | Try small experiments and troubleshoot common errors. |
| [Speedrun file paths](#speedrun-file-paths) | Trace the eight-GPU recipe from downloads to checkpoints and evaluation results. |

For the shortest working route, do sections 1, 2, 7 and 8. Section 9 is optional. All commands start in the repository root. The line numbers below refer to the annotated files in this checkout. The model computations match [upstream revision 92d63d4](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd). The three Python files in this folder are teaching examples. Keep them with this checkout. Source links are relative to it. In the editor, use **⌘P** and enter a location such as `nanochat/gpt.py:198` if a link opens at the top of a file.

**Folding the notes.** Search for `[Codex]` with **⇧⌘F** to find the teaching notes. In VS Code or Cursor, hover over the gutter beside the opening `"""[Codex]` or `# region [Codex]` and click the folding arrow. Click again to expand. Single-line notes keep the `# [Codex]` marker.

In Python, triple quotes create a string. At the start of a function, class or module it can serve as a docstring. Elsewhere these notes are standalone strings whose values the program discards. Shell scripts use `# region` and `# endregion` so the shell treats the entire note as comments. The [conversation](conversation.md) records how the guide was made.

## 1. Set up macOS

### Create one Python environment

Open Terminal. In an interactive **zsh** session, first run `setopt interactivecomments` on its own so pasted lines starting with `#` are treated as comments. Repeat that in each new zsh terminal, including the editor’s terminal. Bash already accepts the comments by default.

If you already have this checkout under `~/AI/nanochat`, use the command below. Otherwise type `cd `, drag the folder containing `pyproject.toml` from Finder into Terminal and press Return. Check the files before continuing.

```bash
# region [Codex] Work from the project root so Python can import the local modules.
# Check the files before installing anything.
# endregion
cd "$HOME/AI/nanochat"
pwd
ls pyproject.toml uv.lock nanochat/gpt.py tutorials/tutorial_oa/trace.py
# [Codex] Apple silicon uses arm64. The locked PyTorch wheel needs this architecture.
uname -m
```

These instructions target **Apple silicon**. Expect `arm64`. The pinned PyTorch 2.9.1 macOS wheels in [uv.lock](../../uv.lock) are ARM64. If an Apple silicon Mac reports `x86_64`, open a native Terminal outside Rosetta. On an Intel Mac use a supported Linux environment for this exact dependency set. Selecting CPU changes where tensor operations run after installation. It cannot supply a missing Intel macOS wheel.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if `uv --version` fails. With Homebrew, run `brew install uv`. Without Homebrew, use Astral’s installer below, then open a new terminal if needed.

```bash
# [Codex] Install uv from Astral if needed. This pipes the downloaded installer to sh.
curl -LsSf https://astral.sh/uv/install.sh | sh
# [Codex] Make the user-local executable visible in this terminal immediately.
export PATH="$HOME/.local/bin:$PATH"
```

From the root, create the local environment and check it.

```bash
# region [Codex] Use the project’s Python version.
# The locked sync reuses cached packages and creates .venv with a Mac-compatible PyTorch
# build.
# endregion
uv --version
uv python install 3.10
uv sync --locked --extra cpu
# [Codex] Activate that interpreter for the remaining commands in this terminal.
source .venv/bin/activate
# region [Codex] Run a short Python probe.
# Importing GPT catches missing dependencies before a training run.
# endregion
python - <<'PY'
import platform, sys, torch
from nanochat.gpt import GPT
"""[Codex] Check the actual interpreter and hardware.
    The MPS flag reports whether PyTorch can use the Apple GPU."""
print(sys.executable)
print(platform.machine(), sys.version.split()[0], torch.__version__)
print("Apple GPU available", torch.backends.mps.is_available())
PY
```

- [`.python-version`](../../.python-version) selects Python 3.10. [`pyproject.toml`](../../pyproject.toml) pins PyTorch 2.9.1. The executable should end in `nanochat/.venv/bin/python`. [Locked sync](https://docs.astral.sh/uv/concepts/projects/sync/) checks the dependency lock and brings `.venv` into sync. If you maintain extra packages there, use `--inexact` to retain them.
- Use `--extra cpu` on this Mac even when you intend to run on Apple’s GPU. The Mac build supports [PyTorch’s MPS backend](https://docs.pytorch.org/docs/2.9/notes/mps.html), which uses Metal. The repository’s `gpu` extra selects CUDA wheels. If the last line says `False`, use the CPU instructions.
- The exercises use the normal dependencies. To add this repository’s development tools, including pytest and the Jupyter kernel, use `uv sync --locked --extra cpu --group dev`.

### Connect your editor

Choose either editor. Both can use the same `.venv` and the same terminal commands.

**Visual Studio Code**

1. [Install VS Code for macOS](https://code.visualstudio.com/docs/setup/mac), move it into Applications, and open it. Use **File → Open Folder** to select the repository root.
2. Press **⇧⌘X**. Install Microsoft’s **Python** extension and check that **Python Debugger** is enabled. Pylance provides type hints and navigation.
3. Press **⇧⌘P**, run **Python: Select Interpreter**, and select the workspace `.venv`. If it is missing, choose **Enter interpreter path** and paste the output of `echo "$PWD/.venv/bin/python"` from the repository root. See [VS Code’s environment guide](https://code.visualstudio.com/docs/python/environments).

**Cursor / Grok Build**

1. [Cursor is now Grok Build](https://grok.com/news/cursor-is-now-grok-build). Use the [desktop app](https://grok.com/help/getting-started/install), sign in if prompted and open the project folder in the **editor**. An existing installation may still say Cursor.
2. Press **⇧⌘X**. Install or enable Python language support and a Python debugger with `debugpy` support. Check the publisher and description in this editor’s [extension registry](https://grok.com/help/customization/extensions). Available extension names can differ from VS Code.
3. In **⇧⌘P**, run **Python: Select Interpreter** and choose the same `.venv/bin/python`. If the command is absent, open `tutorials/tutorial_oa/trace.py` to activate the Python extension and reload the window. Section 2 also gives a terminal debugger that works without an editor extension.

**Check either editor.** Choose **Terminal → New Terminal**. If the shell did not activate the environment, use `source .venv/bin/activate`. Run `python -c 'import sys, nanochat.gpt; print(sys.executable)'` and compare with Terminal. The selected debugger interpreter and a previously opened shell can differ. Use `python -m ...` from the root so Python can resolve both `nanochat` and `scripts`.

## 2. Run the five-token lab

```bash
# region [Codex] Train on two four-token rows in memory.
# Tiny inputs let us inspect every attention weight without downloading data.
# endregion
python -m tutorials.tutorial_oa.trace
```

[`trace.py`](trace.py) uses NanoChat’s actual `GPT`, `Block`, attention, optimizer and cache. Its entire vocabulary is `["red", "blue", "dot", "is", "."]`. It runs 40 CPU updates in memory. It needs no dataset, API key or checkpoint. It deliberately repeats the same two examples to make the effect of learning visible.

Here are selected lines from one Mac run. Small numerical differences are fine.

```text
Before update  1  loss=1.60881  ||grad c_proj||=0.003425  ||grad c_q||=0.000000
Before update  2  loss=1.45654  ||grad c_proj||=0.041188  ||grad c_q||=0.001203
Before update 40  loss=0.00845  ||grad c_proj||=0.006939  ||grad c_q||=0.000897
Manual attention matches CausalSelfAttention.forward.
Logits shape: (2, 4, 5)
red dot is -> red (p=0.9897)
blue dot is -> blue (p=0.9877)
Changing the future left the first three rows of logits unchanged.
Cached and full predictions agree at 'is'. Cache length: 3
```

Two clues matter. The model gives different answers at the same word, and `c_q` has zero gradient on the first pass. We will account for both. The two answers demonstrate memorization. We have made no measurement on unseen sentences.

### Step through the code

For a repeatable [debug launch](https://code.visualstudio.com/docs/python/debugging), create `.vscode/launch.json` at the root with the following content. If it already exists, add just the inner launch object to its `configurations` list. The `module` field runs the equivalent of `python -m tutorials.tutorial_oa.trace`. `cwd` makes imports resolve from the repository root. `justMyCode` keeps individual steps in project code. The integrated terminal shows the lab output. Keep this JSON free of comments.

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Trace one NanoChat block",
      "type": "debugpy",
      "request": "launch",
      "module": "tutorials.tutorial_oa.trace",
      "cwd": "${workspaceFolder}",
      "console": "integratedTerminal",
      "justMyCode": true
    }
  ]
}
```

Click the gutter next to one of these lines, select **Trace one NanoChat block** in **Run and Debug** and press **F5**. A breakpoint stops **before** its line executes. **F10** steps over, **F11** steps in and **F5** continues. Some Mac keyboards need **fn**. Use one or two breakpoints at a time. Inside a block, the same line runs many times.

| Where to pause | Evaluate in the Debug Console | What it tells you |
|---|---|---|
| [`tutorials/tutorial_oa/trace.py:142`](trace.py#L142) | `x[0].tolist(), y[0].tolist()` | How targets shift by one place |
| [`nanochat/gpt.py:572`](../../nanochat/gpt.py#L572) | `idx.shape, x.shape` | Each ID has become a 32-component vector |
| [`nanochat/gpt.py:140`](../../nanochat/gpt.py#L140) | `self.layer_idx, q.shape, k.shape, v.shape` | The head axis is separate from the feature axis |
| [`tutorials/tutorial_oa/trace.py:153`](trace.py#L153) | `step, attn.c_q.weight.grad.norm().item()` | Gradient before the optimizer changes a weight |
| [`tutorials/tutorial_oa/trace.py:58`](trace.py#L58) | `weights[0, 0, 2].tolist()` | One query’s distribution after training |
| [`tutorials/tutorial_oa/trace.py:107`](trace.py#L107) | `cache.get_pos(), decoded.shape` | Three cached positions, one fresh prediction |

For the terminal equivalent, run `python -m pdb -m tutorials.tutorial_oa.trace`. At the `(Pdb)` prompt, enter these lines one at a time. `b` sets the breakpoint, `c` continues to the next stop, `p` prints the current step and gradient norm, and `q` quits. Stopping twice lets you compare the gradients before the first and second updates.

```text
b tutorials/tutorial_oa/trace.py:153
c
p step, attn.c_q.weight.grad.norm().item()
c
p step, attn.c_q.weight.grad.norm().item()
q
```

## 3. Follow the tensors

### One sentence supplies four training examples

[`trace.py:121–127`](trace.py#L121-L127) starts with `[0, 2, 3, 0, 4]`, our encoding of `red dot is red .`. Drop the last ID for the inputs and the first ID for the targets.

| Position `t` | Input `x[t]` | Prefix the model may use | Correct next token `y[t]` |
|---|---|---|---|
| 0 | red | red | dot |
| 1 | dot | red dot | is |
| **2** | **is** | **red dot is** | **red** |
| 3 | red | red dot is red | . |

The second sentence replaces both occurrences of `red` with `blue`. The answer appears in the input at position 3. We can train the four predictions together only if we stop position 2 from reading position 3. This is the job of the **causal mask**. At generation time we only have the prefix, so we must choose the next ID before predicting the one after it.

NanoChat is a **decoder-only Transformer**. The same sequence provides both the context and the positions making predictions. There is no separate encoder or cross-attention to another sequence. If you open [the original Transformer paper](https://arxiv.org/abs/1706.03762), focus first on masked self-attention and the feed-forward layers in the decoder.

### From `GPT.__init__` to a prediction

[`GPT.__init__`](../../nanochat/gpt.py#L207-L258) builds the parts once. [`GPT.forward`](../../nanochat/gpt.py#L551-L638) uses them each time you call the model. Read down the left side of the diagram. The arrows from the right show what each operation needs. The diagram omits the `self.` prefix. For example, look for `self.lm_head` in `GPT` and `self.attn` inside `Block`. The function `norm(x)` applies RMSNorm.

[![NanoChat GPT component diagram. The token embedding feeds the previous-token mix, repeated attention and MLP blocks, a scaled subtraction and the vocabulary head. Dashed arrows carry the saved features x0 and x_backout.](gpt-init.svg)](gpt-init.svg)

[Open the diagram at full size](gpt-init.svg) · [Inspect one block](../../nanochat/gpt.py#L187-L202) · [See how the parameters are initialized](../../nanochat/gpt.py#L260-L333)

**Follow `is` at position 2.** [`smear_gate`](../../nanochat/gpt.py#L574-L581) reads the first 24 features of `is`. The model applies a sigmoid and multiplies by `smear_lambda` to decide how much of `dot` to add. At initialization `smear_lambda` is zero, so this path adds nothing. The mixed sequence becomes `x0`.

**Follow the dashed arrows.** Each layer [mixes the current `x` with that same `x0`](../../nanochat/gpt.py#L600-L612) using its own `resid_lambdas[i]` and `x0_lambdas[i]`. The second saved tensor, `x_backout`, is used only once, [after the last block](../../nanochat/gpt.py#L613-L627). Both saved tensors belong to this forward pass. The learned multipliers persist across calls.

### Read the forward pass from the outside in

Calling `model(x, y)` asks PyTorch to invoke this module’s forward pass with `idx=x` and `targets=y`. Inside `GPT.forward`, the name `x` is reused for floating-point vectors. In the training script `x` holds integer IDs. Check the dtype when you change stack frames.

**Read the dashed purple lines as shortcuts.** In each block, put a finger on `x` before the attention call. Its normalized copy takes the path through Q, K and V. The original travels down the dashed line to the first plus sign. The **sum** now becomes the input to both paths around the MLP.

[![GPT.forward from token IDs to next-token scores or loss. Each box names a call and shows tensor shapes. Dashed arrows trace the two residual additions. The last panel lists the tensors updated in the optional cache.](gpt-forward.svg)](gpt-forward.svg)

[Open the full-size diagram](gpt-forward.svg) · [GPT.forward](../../nanochat/gpt.py#L551-L638) · [Block.forward](../../nanochat/gpt.py#L193-L203) · [KVCache](../../nanochat/engine.py#L86-L129)

**Which tensor comes back?** `targets` selects the return value even in evaluation mode. Without labels, you get a row of next-token scores for every input position. With labels, you get the loss. Supplying a cache lets attention reuse earlier keys and values. The same cache object holds the updates after the call.

**Follow `is` through two ways of predicting the next word.** In [the lab](trace.py#L72-L108), `T0` counts tokens already stored, and `T` counts tokens supplied now. The table shows the first sentence. The second runs alongside it, so `B = 2`.

| Call | First input row | `T0` | `T` | Query shape in one block | Return shape |
|---|---|---|---|---|---|
| `logits = model(x)` | `red dot is red` | 0 | 4 | `[2,4,2,16]` | `[2,4,5]` |
| `model(x[:, :2], kv_cache=cache)` | `red dot` | 0 | 2 | `[2,2,2,16]` | `[2,2,5]` |
| `decoded = model(x[:, 2:3], kv_cache=cache)` | `is` | 2 | 1 | `[2,1,2,16]` | `[2,1,5]` |

Compare `decoded[0, 0]` with `logits[0, 2]`. Both contain five scores for the word **after** `is`. In the full pass the causal mask hides the last `red`. In the cached pass the model has only seen `red dot is`. Position 0 of this one-token call uses rotary position `T0 + 0 = 2`, so the two computations agree up to rounding.

<details>
<summary>Trace the diagram in the debugger with exact calls, shapes and source links</summary>

**Names in the diagram.** `L = config.n_layer`, `C = config.n_embd`, `H = config.n_head`, `Hkv = config.n_kv_head` and `D = C // H`. The lab uses `L = 2`, `C = 32`, `H = Hkv = 2` and `D = 16`. The actual vocabulary has `Vocab = 5` entries. Its padded size is `P = 64`. The cache has room for `S = 4` positions per sequence.

| Location | Variable or call | What to inspect |
|---|---|---|
| [Arguments](../../nanochat/gpt.py#L551-L555) | `B, T = idx.size()` | `self` is the GPT instance. `idx` holds integer IDs in `[B,T]`. The [caller shifts the labels](trace.py#L121-L126) so `targets[b,t]` names the token that follows `idx[b,t]`. |
| [Positions](../../nanochat/gpt.py#L564-L565) | `T0 = 0 if kv_cache is None else kv_cache.get_pos()` | `cos_sin` is a pair of slices, `self.cos[:, T0:T0+T]` and its sine counterpart. Each is `[1,T,1,D/2]`. Batch elements and heads share the same rotations. |
| [Lookup](../../nanochat/gpt.py#L570-L572) | `self.transformer.wte(idx)`, `x.to(COMPUTE_DTYPE)`, `norm(x)` | All three produce `[B,T,C]`. The first gathers rows, the second selects the arithmetic precision, and [RMSNorm](../../nanochat/gpt.py#L45-L49) rescales the last axis. |
| [Previous token](../../nanochat/gpt.py#L577-L595) | `self.smear_gate(x[:, 1:, :24])` | With `T > 1`, the sigmoid and `self.smear_lambda` give a weight `gate` of shape `[B,T-1,1]`. `torch.cat` preserves the first vector and adds a weighted predecessor at each later position. An uncached call requires `T > 1`. |
| [One-token case](../../nanochat/gpt.py#L586-L595) | `x_pre_smear = kv_cache.prev_embedding` | Save the new `x[:, -1:, :]` for next time. With `T = 1` and a saved predecessor, `self.smear_gate(x[:, :, :24])` gives one weight per sequence, `[B,1,1]`. With an empty cache, skip the addition. |
| [Block input](../../nanochat/gpt.py#L600-L610) | `x0 = x`, then `x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0` | Two learned scalars blend current and starting features. Both streams have shape `[B,T,C]`. The [window](../../nanochat/gpt.py#L354-L383) for block `i` is a pair `(left, 0)` limiting how far back each query reads. |
| [Value lookup](../../nanochat/gpt.py#L608-L610) | `self.value_embeds[str(i)](idx).to(x.dtype)` | `ve` holds extra token features `[B,T,Hkv*D]` on [alternating layers](../../nanochat/gpt.py#L62-L67). In the lab, `ve` is `None` in block 0 and `[2,4,32]` in block 1 for a full pass. |

**Inside `block(x, ve, cos_sin, self.window_sizes[i], kv_cache)`.** Watch the selected Python frame. Both [calls inside the block](../../nanochat/gpt.py#L193-L203) pass `norm(x)` to a submodule. In that submodule, the local name `x` already holds the normalized features.

| Location | Variable or call | What to inspect |
|---|---|---|
| [Projections](../../nanochat/gpt.py#L114-L116) | `self.c_q(x)`, `self.c_k(x)`, `self.c_v(x)` | Each `.view` splits off the head axis. `q` has shape `[B,T,H,D]`. Both `k` and `v` have shape `[B,T,Hkv,D]`. When `Hkv < H`, multiple queries share a key/value head. |
| [Extra values](../../nanochat/gpt.py#L121-L124) | `gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))` | If `ve` exists, reshape it like `v`. This second `gate` reads 12 features and produces weights `[B,T,Hkv]`. `gate.unsqueeze(-1) * ve` scales each head’s extra message before adding it to `v`. |
| [Matching](../../nanochat/gpt.py#L128-L135) | `apply_rotary_emb(q, cos, sin)` and `apply_rotary_emb(k, cos, sin)` | The two rotations encode relative position. `norm` rescales each head across `D` channels, then each vector is multiplied by 1.2. Shapes stay fixed. |
| [Attention](../../nanochat/gpt.py#L140-L160) | `flash_attn.flash_attn_func` or `flash_attn.flash_attn_with_kvcache` | Both get `causal=True` and `window_size=window_size`. The cached call also uses `kv_cache.get_layer_cache(self.layer_idx)`, the new `k` and `v`, and `cache_seqlens`. Only the last layer advances the shared lengths by `T`. |
| [Mac attention path](../../nanochat/flash_attention.py#L178-L204) | `k_full`, `v_full`, then [`F.scaled_dot_product_attention`](../../nanochat/flash_attention.py#L81-L122) | The filled cache views have shape `[B,T0+T,Hkv,D]`. PyTorch takes heads before time. The wrapper transposes the result back to `y` with shape `[B,T,H,D]`. The full score grid in the diagram is conceptual. The backend can skip storing it. |
| [Attention output](../../nanochat/gpt.py#L162-L167) | `y.contiguous().view(B, T, -1)`, then `self.c_proj(y)` | Join the heads and mix their messages. The result `[B,T,C]` fits the first residual addition at [line 198](../../nanochat/gpt.py#L198). |
| [MLP](../../nanochat/gpt.py#L176-L184) | `self.c_fc(x)`, `F.relu(x).square()`, `self.c_proj(x)` | Expand each token to `4C` features, zero negatives, square and project to `C` again. This MLP has its own projection. The second addition at [line 202](../../nanochat/gpt.py#L202) returns `[B,T,C]`. |

**Back in `GPT.forward`.** The loop index starts at zero. In this two-block model `n_layer // 2` is 1, so the saved tensor comes from the last block.

| Location | Variable or call | What to inspect |
|---|---|---|
| [Saved features](../../nanochat/gpt.py#L611-L618) | `x_backout = x` when `i == backout_layer` | Save the block output `[B,T,C]` once. After the loop, subtract `self.backout_lambda.to(x.dtype) * x_backout` and apply `norm(x)`. |
| [Vocabulary](../../nanochat/gpt.py#L623-L627) | `logits = self.lm_head(x)` | The full lab pass gives `[2,4,64]`. Slicing to `self.config.vocab_size` leaves `[2,4,5]`. `logits.float()` and `softcap * torch.tanh(logits / softcap)` smoothly limit scores in float32 with `softcap = 15`. |
| [Scores](../../nanochat/gpt.py#L636-L638) | `return logits` | When `targets is None`, the caller receives all `[B,T,Vocab]` scores. `logits[:, -1, :]` selects the last row for each sequence. Sampling happens outside this function. |
| [Loss](../../nanochat/gpt.py#L629-L635) | `F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)` | The lab pairs eight rows with eight labels. `'mean'` and `'sum'` return a scalar `[]`. For `'none'`, element `b*T+t` in the flat `[8]` result is the loss for `targets[b,t]`. A label of `-1` gives zero there and is excluded from the mean. |

</details>

**Shape key for a full pass.** Each batch contains `B` independent sequences of length `T`. Each position carries `C` features. Attention splits those features across `H` heads of width `D = C / H`. Both examples below use `Hkv = H`. We use `Vocab` for vocabulary size to leave `V` free for the attention values. Indexing starts at zero.

| Stage | Shape | Five-token lab | Text run in section 7 |
|---|---|---|---|
| Input IDs and targets, each | `[B,T]` | `[2,4]` | `[2,128]` |
| Embeddings and block output | `[B,T,C]` | `[2,4,32]` | `[2,128,128]` |
| Each of Q, K, V in `gpt.py` | `[B,T,H,D]` | `[2,4,2,16]` | `[2,128,2,64]` |
| Conceptual attention weights | `[B,H,T,T]` | `[2,2,4,4]` | `[2,2,128,128]` |
| Expanded MLP | `[B,T,4C]` | `[2,4,128]` | `[2,128,512]` |
| Final scores, called logits | `[B,T,Vocab]` | `[2,4,5]` | `[2,128,4096]` |
| Mean loss with targets | scalar | one number | one number |

### How an ID becomes a vector

The [`transformer` module dictionary](../../nanochat/gpt.py#L226-L229) contains `transformer.wte`, a table with one learned row per token ID, and `transformer.h`, an ordered list of blocks. `self.transformer.wte(idx)` gathers rows. If `idx[0,2] == 3`, position 2 starts with row 3, the embedding for `is`. Larger ID numbers have no special meaning. During backpropagation repeated uses of the same row contribute to the same row’s gradient.

At lookup, the two occurrences of `red` start identically. Later, the second can use the previous words. The first can only use itself. A large part of the network’s job is turning the same starting representation into different **contextual representations**.

The output map `lm_head` has independent weights. NanoChat rounds the internal vocabulary up to a multiple of 64, so you will see a message about padding 5 to 64. [The final slice](../../nanochat/gpt.py#L620-L627) discards the unused columns before computing loss or returning scores. There are still only five possible answers.

**Try it.** Break at `gpt.py:572` on the first pass. Evaluate `torch.equal(x[0,0], x[0,3])`. Now inspect `x[0,0]` and `x[0,3]` at line 624 after several updates. What changed between those two lines?

## 4. Calculate attention

### Three jobs for each token

Think of a lookup in a dictionary. In Python, one key usually returns one value. Attention implements a **weighted lookup**. A query can partly match several keys. Each match determines how much of the corresponding value to read. Self-attention means every position in the sequence can supply all three roles.

| Vector | Question it answers | In the `red dot is` example |
|---|---|---|
| **Query** `qᵢ` | What would help position `i` now? | A head at `is` could look for a color. |
| **Key** `kⱼ` | How well does position `j` match that request? | The key at the first `red` could align well with that query. |
| **Value** `vⱼ` | What information should position `j` contribute if selected? | The value at `red` could carry features that distinguish red from blue. |

The questions are an interpretation. The code learns three matrices through prediction errors. None of the coordinates has a predefined meaning like “color.” A useful way to distinguish them is to hold two fixed. Change a key and the attention weights can move. Change only a value and those weights stay fixed, but the information received can change. Change the query and it can rank all the keys differently.

[`CausalSelfAttention.forward`, lines 105–135](../../nanochat/gpt.py#L105-L135) receives normalized features. Here are its three projections.

```python
"""[Codex] Each matrix maps the same token features to a different role.
    A view splits channels into heads without copying the projection."""
q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
"""[Codex] Each key can match a query.
    Fewer KV heads let groups of query heads reuse stored keys and values."""
k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
# [Codex] The value carries the features that the attention weights will mix.
v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
```

Each bias-free `Linear` computes `x @ weight.T` on the last axis, using the same learned matrix at every position. `.view` splits the projected features into heads. No tokens have exchanged information in these three lines. Our runs have equally many query and key/value heads. [The constructor](../../nanochat/gpt.py#L82-L103) also supports grouped-query attention, where several query heads share one set of K and V heads.

### One head, one row, by hand

[Open the interactive attention example](one-attention-head.html) in a browser. If you are reading on GitHub, open the local HTML file from your checkout. Try changing the query and watch which source positions get more weight.

Use two-dimensional vectors so every operation fits on paper. These are invented inputs to the attention calculation. We will read the trained 16-dimensional head below. Let the query at `is` be `[√2, 0]` and let `D = 2`.

| Source position | Key | Value | Dot product divided by √2 | Score after masking | Weight |
|---|---|---|---:|---:|---:|
| 0 · red | `[2, 0]` | `[1, 0]` | 2 | 2 | 0.7870 |
| 1 · dot | `[0, 1]` | `[0, 1]` | 0 | 0 | 0.1065 |
| 2 · is | `[0, -1]` | `[0, 0]` | 0 | 0 | 0.1065 |
| 3 · red | `[5, 0]` | `[1, 0]` | 5 | −∞ | 0 |

1. **Compare.** Multiply corresponding coordinates and add. For the first key, `(√2 × 2 + 0 × 0) / √2 = 2`. The division by `√D` keeps scores from typically growing too large as we add more dimensions.
2. **Mask.** The strongest raw match is in the future. Replace its score with negative infinity. Zero would be wrong here because `exp(0) = 1`.
3. **Normalize the row.** Softmax exponentiates each score and divides by their sum. The first weight is `exp(2) / (exp(2) + 1 + 1) ≈ 0.787`. The row sums to one.
4. **Read.** Multiply each **value** by its weight and add the results. The head returns `0.787[1,0] + 0.1065[0,1] + 0.1065[0,0] = [0.787, 0.1065]`. This is a feature vector. The decision about the next token still lies ahead.

**Predict a change.** Double the first value to `[2,0]`. The answer becomes `[1.574, 0.1065]` with identical weights. Instead, restore the value and change the first key to `[0,0]`. All three visible scores become equal. Each gets one third and the result becomes `[1/3, 1/3]`.

### All positions at once

For one head, stacking query vectors as rows makes `Q` a `T × D` matrix. Multiplying by `Kᵀ` gives a `T × T` matrix. Row `i` asks a question and column `j` offers an answer. A causal mask allows the diagonal since the task is to predict the **next** token.

```text
                  key position
                  0    1    2    3
query  0  red     ✓    ·    ·    ·
       1  dot     ✓    ✓    ·    ·
       2  is      ✓    ✓    ✓    ·
       3  red     ✓    ✓    ✓    ✓
```

In [`trace.py:46–62`](trace.py#L46-L62), `Q`, `K` and `V` have shape `[B,H,T,D]`. PyTorch applies `@` to the final two dimensions independently for every example and head.

```python
"""[Codex] Compute all query/key similarities. Scaling by the square root of head width
    limits score growth. The explicit score table needs B × H × T² elements."""
scores = (Q @ K.transpose(-1, -2)) / math.sqrt(D)
"""[Codex] Broadcast one triangular mask across examples and heads.
    Every column after the query is forbidden."""
future = torch.ones(T, T, dtype=torch.bool).triu(diagonal=1)
"""[Codex] Negative infinity gives forbidden entries zero probability.
    Each row sums to one over visible source positions."""
weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
"""[Codex] Each query receives a weighted sum of values, producing one D-component
    message per head."""
messages = weights @ V
```

`triu(diagonal=1)` selects entries strictly above the diagonal. `softmax(dim=-1)` normalizes across the candidate source positions for each query. Multiplying `[T,T] @ [T,D]` gives `[T,D]`. The code joins the heads and applies `c_proj` to mix their outputs back into the model’s `C` features.

**Where is this in the real model?** Follow [`gpt.py:137–167`](../../nanochat/gpt.py#L137-L167) into [`flash_attention.py:127–151`](../../nanochat/flash_attention.py#L127-L151). On a Mac the wrapper transposes `[B,T,H,D]` to `[B,H,T,D]` and calls [`_sdpa_attention`](../../nanochat/flash_attention.py#L81-L122). For this full sequence it delegates to PyTorch’s [scaled dot-product attention](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html) with `is_causal=True`. That function returns the mixed values directly. The lab uses a *forward hook*, a function run after a module returns, to recompute the weights from that module’s inputs and verify the entire projected result.

### Read the actual head

After training, the lab printed these rounded rows from the first block for the first sentence. Use `weights[0, :, 2, :]` to find them.

| Query at `is` | red, position 0 | dot | is | red, position 3 |
|---|---:|---:|---:|---:|
| Head 0 | 0.9654 | 0.0004 | 0.0343 | 0.0000 |
| Head 1 | 0.0009 | 0.8436 | 0.1556 | 0.0000 |

Head 0 reads mostly from the earlier color. Head 1 reads mostly from `dot`. Different heads can supply different information to the same position. **0.9654 is a weight on a source position.** The model’s probability for the word `red` was 0.9897, computed much later over the vocabulary. A large attention weight alone cannot establish which feature a value carries or how much it affects the answer.

The lab also replaces the future word with a period and compares every earlier logit. This checks causality through the whole network, including paths outside attention.

### What NanoChat adds before the dot products

- **Rotary position embeddings (RoPE).** [`apply_rotary_emb`](../../nanochat/gpt.py#L69-L80) rotates pairs of coordinates in Q and K by angles that depend on position. If both arrows rotate equally, their dot product is unchanged. A difference in angles changes the comparison, giving the head a signal about relative distance. [The cached sines and cosines](../../nanochat/gpt.py#L335-L352) supply different frequencies. V is left unrotated. See [RoFormer](https://arxiv.org/abs/2104.09864).
- **QK normalization.** [Lines 126–135](../../nanochat/gpt.py#L126-L135) RMS-normalize each query and key within each head and multiply both by 1.2. Together these factors multiply the normalized dot products by 1.44 before the usual `1/√D` scaling. This makes the larger scores stand out more in softmax.
- **Extra value embeddings.** [`has_ve`](../../nanochat/gpt.py#L62-L67) selects alternating layers including the last. [Lines 118–124](../../nanochat/gpt.py#L118-L124) add a learned token-specific vector to V, scaled by an input-dependent gate for each head. In our two blocks only block 1 gets it. This is why the lab reconstructs block 0.
- **Context windows.** [`_compute_window_sizes`](../../nanochat/gpt.py#L354-L383) tiles the pattern across layers. `L` covers the training context. `S` uses roughly a quarter of it rounded up to a 128-token multiple. The last layer is always long. Both examples use `L`, so only the causal boundary matters.

## 5. Read a block

Open [`Block.forward` in gpt.py:193–203](../../nanochat/gpt.py#L193-L203). These two lines are the center of the architecture.

```python
"""[Codex] Normalize just the attention input.
    The addition preserves a direct path for the old features and their gradients."""
x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
"""[Codex] Read the updated state. The same MLP runs independently at every position, so
    its work grows linearly with sequence length."""
x = x + self.mlp(norm(x))
```

The second line reads the **updated** `x`. It helps to give the intermediate states different names.

```text
x ──┬─────────────────────────→ + ──→ u
    └── RMSNorm → attention ────┘

u ──┬─────────────────────────→ + ──→ output
    └── RMSNorm → MLP ──────────┘
```

### Residual addition and RMSNorm do different work

The term “residual norm” can obscure two operations. A **residual connection** is the `+`. **RMSNorm** is the `norm(x)` inside the branch. NanoChat uses *pre-normalization*, meaning that the branch gets a normalized copy while the skip path carries the original vector.

**Residual connection.** Imagine the vector at `is` contains `[3,4]`. If attention proposes an update `[0.5,-1]`, the sum is `[3.5,3]`. If it proposes zero, both features survive. This lets a branch learn a correction without simultaneously relearning how to copy everything worth keeping. The sequence of vectors passed along these additions is called the **residual stream**.

**RMSNorm.** A branch should get inputs on a manageable scale even after many additions. [`norm` at gpt.py:48–49](../../nanochat/gpt.py#L48-L49) calls `F.rms_norm` over the last axis, with no learned gain or bias. For one vector of length `C` the computation is

```text
rms = sqrt((x₁² + ... + x_C²) / C + ε)
normalized component i = xᵢ / rms
```

The small `ε` prevents division by zero. For `[3,4]` the RMS is about 3.536, so the branch sees about `[0.849,1.131]`. Scaling the input to `[30,40]` gives almost the same normalized vector. The skip path still carries the larger numbers. RMSNorm preserves the direction, leaves the mean uncentered and makes the mean square close to one for typical inputs. See [PyTorch’s RMSNorm definition](https://docs.pytorch.org/docs/2.9/generated/torch.nn.RMSNorm.html).

At the block input, the last axis spans `C` features for **one token**. In QK normalization, it spans `D` features for **one head of one token**. Neither operation averages over other positions or other sentences. You can check the first case directly.

```bash
# region [Codex] Run a two-row experiment on the CPU.
# No model weights or data files are needed.
# endregion
python - <<'PY'
import torch
from nanochat.gpt import norm
"""[Codex] The second vector is ten times the first.
    RMSNorm divides each by its own root mean square, preserving the direction."""
x = torch.tensor([[3., 4.], [30., 40.]])
print(norm(x))
"""[Codex] Average squared components along the feature axis.
    Expect both results to be near one, up to epsilon and rounding."""
print(norm(x).square().mean(dim=-1))
PY
```

### What the MLP contributes

Attention routes information **between positions**. The multilayer perceptron, or **MLP**, transforms the features **within each position** using the same weights at every position. [`MLP.forward`](../../nanochat/gpt.py#L170-L184) expands 32 channels to 128 in the lab, applies `relu(x).square()`, and projects back to 32. The expansion gives the branch space to form combinations of features. The nonlinearity turns `[-2,0,3]` into `[0,0,9]`. Without a nonlinearity, two successive linear transformations could collapse into one.

A useful mental test is to swap the first word. Before any cross-position mixing, an MLP looking only at the identical `is` vectors has no way to tell the sentences apart. Once attention brings in color information, the MLP at `is` can respond to the combination of the current word and the color.

### What happens around each block

After the two-line block makes sense, return to [`GPT.forward`, lines 567–618](../../nanochat/gpt.py#L567-L618). These details explain differences from a minimal textbook decoder.

| Code | Effect |
|---|---|
| `x = norm(self.transformer.wte(idx))`, simplified | Starts from normalized token embeddings. |
| `smear_gate` and `smear_lambda` | Mix a gated amount of the previous position’s normalized embedding into the current one. The learned multiplier starts at zero. This provides a short path for neighboring words. |
| `x0 = x` | Saves the starting stream after the previous-token mix. |
| `resid_lambdas[i] * x + x0_lambdas[i] * x0` | Rescales the evolving stream and reintroduces some starting features before each block. |
| `x_backout` and `backout_lambda` | Save the stream after block index `n_layer // 2` and subtract a learned fraction before the final normalization. |

Read [`init_weights`](../../nanochat/gpt.py#L276-L320) for the starting values. For two blocks the residual multipliers start at 1.15 and 1.05, and the `x0` multipliers at 0.20 and 0.05. A small indexing surprise is that `2 // 2 = 1`, the **last** block here. Subtracting `0.2 * x_backout` initially leaves `0.8 * x` in this two-block case. The following RMSNorm largely cancels that positive rescaling. With more blocks, the saved and final vectors can differ in direction.

## 6. Follow the gradient

### From a score to a loss

After the final normalization, [`lm_head` and the loss code](../../nanochat/gpt.py#L620-L638) give each candidate token a score. NanoChat crops vocabulary padding and applies `15 * tanh(score / 15)` to smoothly limit extreme logits. There are two ways to call the same model.

```python
"""[Codex] These are alternative calls.
    Running both performs the forward pass twice. During training the loss call alone is enough."""
logits = model(x)       # [Codex] [B,T,Vocab] for inspection or generation
loss = model(x, y)      # [Codex] one scalar with the default mean reduction
```

Softmax now acts across the **vocabulary**. For a single prediction, cross-entropy is `-ln(p_correct)`. A correct token with probability 0.1 costs about 2.303, and with probability 0.9 costs about 0.105. A uniform guess among five tokens costs `ln(5) ≈ 1.609`. This explains the lab’s initial loss of 1.60881. The loss is continuous even when the most likely word stays the same.

`F.cross_entropy` accepts logits directly and handles the log-softmax internally. The code flattens `[B,T,Vocab]` into `[B*T,Vocab]` and `y` into `[B*T]`. Every score row stays aligned with its shifted target. A target of `-1` excludes that position from the loss. This becomes important for chat.

### What does backward compute?

A gradient answers a local question. If one parameter increases slightly and everything else stays fixed, which way does the loss move, and by how much? Backpropagation efficiently computes those sensitivities for all parameters by following the forward operations in reverse and applying the chain rule.

For one target, the derivative of cross-entropy with respect to a final logit is `pᵢ - 1` for the correct token and `pᵢ` for any other token. Suppose the correct word is `red`, but the probabilities for `[red, blue, dot, is, .]` are `[0.2, 0.5, 0.1, 0.1, 0.1]`. The gradient at these logits is `[-0.8, 0.5, 0.1, 0.1, 0.1]`. Raising the red logit a little would reduce loss. Raising the blue logit would increase it. With mean reduction each contribution is divided by the number of supervised positions.

For a concrete chain rule, suppose the red logit is `z = w × h` and `h = 3`. Then `dL/dw = (dL/dz) × (dz/dw) = -0.8 × 3 = -2.4`. A simple gradient descent step of size 0.01 would add 0.024 to `w`. In the real model the graph also contains the soft cap, normalization, MLP, attention and embeddings. PyTorch records the operations during the forward pass and [autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) handles their derivatives. Contributions add wherever a weight is reused.

At attention, gradients reach V through the weighted sum. They also reach Q and K through the weights, softmax and dot products. That is how the model can learn **what to read** and **where to look** from a next-token loss alone.

### Why do residual connections help backward?

Use a scalar version of one branch, `u = x + f(x)`. Then `dL/dx = dL/du × (1 + f′(x))`. The `1` comes from the direct path. If the branch derivative is 0.01 and the incoming gradient is 2, the branch contributes 0.02 and the direct path contributes 2. This provides a route for a gradient through many layers even when a branch has a small derivative. It cannot guarantee stability, since the two terms can also cancel.

### Why does the first query gradient equal zero?

Return to the first two lines of the lab output. [`gpt.py:285–295`](../../nanochat/gpt.py#L285-L295) initializes both attention and MLP output projection matrices to zero. In simplified scalar notation the attention branch returns `r = w_out × message`.

- The derivative with respect to `w_out` is `message`. Even at `w_out = 0`, the output weight can receive a gradient.
- The derivative with respect to `message` is `w_out`. Initially it is zero. The branch passes no training signal back to its query projection on that pass.
- After the first optimizer update, the output projection can transmit a gradient. In the lab the first block’s `c_q` gradient norm changed from zero to about 0.00120.

The `.norm()` printed by the debugger summarizes the size of a gradient matrix. RMSNorm acts on activations during the forward pass. These are separate uses of the word *norm*.

### Match the four operations to the trainer

| Operation | In [`trace.py`](trace.py#L145-L161) | In [`scripts/base_train.py`](../../scripts/base_train.py#L568-L616) |
|---|---|---|
| Compute predictions and loss | `loss = model(x, y)` | Line 576. A detached copy is used for logging. |
| Accumulate sensitivities in `.grad` | `loss.backward()` | Lines 578–588. Divide by the number of microbatches before accumulating. |
| Update weights | `optimizer.step()` | Line 613 on the normal float32 Mac path, after setting the learning rates. |
| Clear old gradients | `model.zero_grad(set_to_none=True)` | Line 616. The next update starts fresh. |

**Pause on line 153 of the lab.** Inspect `attn.c_proj.weight.norm().item()` and `attn.c_proj.weight.grad.norm().item()`. The weight is still zero while its gradient is already nonzero. Continue to line 161, just after the update, and inspect them again. Stepping over line 161 sets `.grad` to `None`.

[`GPT.setup_optimizer`](../../nanochat/gpt.py#L505-L549) groups block matrices for **Muon**, which transforms matrix updates using momentum and approximate orthogonalization. Embeddings, the vocabulary head and special parameters use **AdamW**, which adapts updates using running gradient statistics. [`MuonAdamW.step`](../../nanochat/optim.py#L467-L498) dispatches the groups. The simple gradient descent calculation above explains the sign of a derivative. The optimizer determines the actual change to each parameter.

## 7. Pretrain on text

For an overview of how the full GPU run connects the stages, see the [speedrun file diagram](#speedrun-file-paths). The Mac exercise below uses a smaller model and a separate cache.

The first lab made the answer easy to inspect. Now use the repository’s data loader and training script. This run trains a fresh model with 1,966,134 parameters on 5,120 target tokens. It is large enough to test the pipeline and far too small to teach fluent English.

### Choose a device and a separate directory

In **each new terminal** start at the repository root. These settings keep the teaching tokenizer and weights separate from the normal `~/.cache/nanochat` directory used by [`get_base_dir`](../../nanochat/common.py#L75-L86).

```bash
# region [Codex]
# Use the project interpreter and a lab-only directory so the tokenizer and
# checkpoints stay together.
# endregion
source .venv/bin/activate
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat-transformer-lab"
# region [Codex] Float32 uses four bytes per number.
# Eager CPU execution avoids compilation overhead and keeps Python breakpoints easy to follow.
# endregion
export NANOCHAT_DTYPE=float32
export DEVICE=cpu
export TORCH_COMPILE_DISABLE=1
# region [Codex] Create the cache if absent.
# Existing experiments in this folder remain in place.
# endregion
mkdir -p "$NANOCHAT_BASE_DIR"
```

CPU is a good first run. Disabling `torch.compile` keeps it easy to debug. **For Apple GPU training**, if the section 1 probe returned `True`, also run the following two lines in that terminal before starting the trainer.

```bash
# region [Codex] Select the Apple GPU for commands that use $DEVICE.
# Restore compilation for the optimizer. The first update may take longer while PyTorch
# prepares kernels.
# endregion
export DEVICE=mps
unset TORCH_COMPILE_DISABLE
```

Leave compilation enabled on MPS. In this checkout with PyTorch 2.9.1, disabling it produced a CPU/GPU mismatch inside [the optimizer’s `lerp_`](../../nanochat/optim.py#L54) on the first MPS update. The compiled run succeeded. A pause on the first iteration is normal. For debugging use the CPU settings. `DEVICE` is a shell variable we explicitly pass to the scripts with `--device-type`.

### Get one training shard and a validation shard

**Optional shortcut for an existing NanoChat installation.** If you already have both shards in the default cache, copy them first. Otherwise skip this block.

```bash
# region [Codex]
# Reuse a local training shard and the reserved validation shard to save
# network time. The -n flag on cp keeps existing destination files.
# endregion
mkdir -p "$NANOCHAT_BASE_DIR/base_data_climbmix"
cp -n "$HOME/.cache/nanochat/base_data_climbmix/"shard_{00000,06542}.parquet \
  "$NANOCHAT_BASE_DIR/base_data_climbmix/"
```

Run the downloader in either case. It skips existing files.

```bash
# region [Codex] Fetch one training shard plus validation.
# Cached files let later runs skip the same downloads.
# endregion
python -m nanochat.dataset -n 1
# [Codex] Inspect file sizes before starting the tokenizer.
ls -lh "$NANOCHAT_BASE_DIR/base_data_climbmix"
```

Check for **both** `shard_00000.parquet` and `shard_06542.parquet` and a `2/2` result. Together they take about 184 MB in the tested dataset. [`dataset.py:149–175`](../../nanochat/dataset.py#L149-L175) adds the validation shard automatically. The loader reserves the last sorted file for validation. With just one file it has no training data. Keep the `-n 1` flag, as omitting it requests the entire collection.

### Learn a vocabulary

```bash
# region [Codex] Cap the training text to keep the BPE exercise small.
# A 4,096-entry vocabulary also bounds the width of the model’s output layer.
# endregion
python -m scripts.tok_train --max-chars=5000000 --vocab-size=4096
# region [Codex]
# Confirm that the tokenizer and token-size data were written under the lab
# directory.
# endregion
ls "$NANOCHAT_BASE_DIR/tokenizer"
```

[`scripts/tok_train.py`](../../scripts/tok_train.py#L30-L107) feeds training text to [`RustBPETokenizer.train_from_iterator`](../../nanochat/tokenizer.py#L41-L65). Byte-pair encoding (BPE) starts with bytes and repeatedly merges frequent adjacent pieces. It can represent an unfamiliar word with several tokens. This step learns how to split text. The Transformer weights are still untrained.

Expect `tokenizer.pkl` and `token_bytes.pt`. The second file stores token byte lengths for evaluation. The 4,096 entries include nine special tokens, such as `<|bos|>` for the beginning of a document. **Keep this tokenizer with its checkpoints.** Relearning a vocabulary in the same directory can change which text each ID represents, even if the vocabulary size stays the same. Use a fresh `NANOCHAT_BASE_DIR` for a new tokenizer.

[`dataloader.py:107–182`](../../nanochat/dataloader.py#L107-L182) prepends a beginning-of-sequence token, packs or crops documents into `T+1` IDs, then takes `row_buffer[:, :-1]` for inputs and `row_buffer[:, 1:]` for targets. This is the same shift as the red and blue sentences. Inspect a real row before training.

```bash
# [Codex] Inspect a CPU batch before paying the cost of a training loop.
python - <<'PY'
import torch
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.tokenizer import get_tokenizer
"""[Codex] Load the lab vocabulary and request two rows.
    The first next() triggers reading, tokenizing and packing the source documents."""
tok = get_tokenizer()
loader = tokenizing_distributed_data_loader_bos_bestfit(tok, 2, 128, "train", device="cpu")
x, y = next(loader)
"""[Codex] Check that each input has a target.
    A one-position shift teaches the model to predict the following token."""
print(x.shape, y.shape)
print("First input ID is BOS", x[0, 0].item() == tok.get_bos_token_id())
print("Shift verified", torch.equal(x[:, 1:], y[:, :-1]))
"""[Codex] Decode just a few IDs for inspection.
    Per-token Python calls are slow for a whole corpus."""
print("First few input pieces", [tok.decode([i]) for i in x[0, :8].tolist()])
PY
```

### Run 20 optimization steps

Use the following command as a unit. Repeating it with the same directory, tag and step replaces the lab checkpoint. If you want to preserve both device runs, use a separate lab directory for each.

```bash
# region [Codex] Use two 64-wide heads in each of two layers.
# Full attention is inexpensive at 128 positions. Two rows give 256 targets per step, so one
# microbatch fills an update.
# endregion
# region [Codex] Stop after 20 updates.
# Small validation runs track progress while skipping the more expensive CORE benchmark and
# periodic text generation.
# endregion
python -m scripts.base_train \
  --device-type="$DEVICE" --run=dummy --model-tag=mac2 \
  --depth=2 --aspect-ratio=64 --head-dim=64 --window-pattern=L \
  --max-seq-len=128 --device-batch-size=2 --total-batch-size=256 \
  --num-iterations=20 --warmup-steps=2 \
  --eval-every=10 --eval-tokens=1024 \
  --core-metric-every=-1 --sample-every=-1
```

| Setting | Why this value works |
|---|---|
| `--depth=2 --aspect-ratio=64 --head-dim=64` | [`build_model_meta`](../../scripts/base_train.py#L142-L171) computes width `2 × 64 = 128` and rounds up to a multiple of 64. That gives two heads of 64 features each. The script allocates storage with `to_empty` and fills it with `init_weights`. |
| `--window-pattern=L` | Every query can use its entire prefix. The Mac’s PyTorch SDPA fallback warning is expected. |
| `--max-seq-len=128 --device-batch-size=2` | One forward/backward pass processes two rows of 128 predictions. |
| `--total-batch-size=256` | Measured in **tokens**. On one Mac, `256 / (2 × 128) = 1` microbatch per optimizer step. [The divisibility check](../../scripts/base_train.py#L455-L465) enforces a whole number. |
| `--num-iterations=20 --warmup-steps=2` | Twenty updates, including two steps of learning-rate warmup. Total training targets are `20 × 256 = 5120`. |
| `--eval-every=10 --eval-tokens=1024` | Validate at steps 0, 10 and 20 using four small batches each time. |
| `--core-metric-every=-1 --sample-every=-1 --run=dummy` | Skip the larger benchmark, periodic text generation and external experiment logging. We generate separately. |

**Read the logs.** Here is one run per device on an Apple silicon Mac with Python 3.10.19 and PyTorch 2.9.1. It used the two cached ClimbMix shards named above.

| Validation bits per byte | Before training | After 10 updates | After 20 updates |
|---|---:|---:|---:|
| CPU, compilation disabled | 3.941746 | 3.932550 | 3.922247 |
| MPS, compilation enabled | 3.941857 | 3.933328 | 3.923401 |

The printed training loss is smoothed and uses natural logarithms per token. [Validation bits per byte](../../nanochat/loss_eval.py#L11-L75) converts the summed loss to bits and divides by the number of represented bytes, excluding special and ignored targets. Compare like metrics. Lower validation values mean the model assigned more probability to this held-out text overall. This tiny validation sample gives little evidence about general language ability.

[The training loop](../../scripts/base_train.py#L468-L492) numbers updates from zero. A final training line at `00019/00020` followed by validation and saving at 20 is correct. [`save_checkpoint`](../../nanochat/checkpoint_manager.py#L41-L63) writes three files.

```bash
# region [Codex] Check the saved step numbers and sizes.
# Inference needs the model and metadata. Optimizer state is used when resuming training.
# endregion
ls -lh "$NANOCHAT_BASE_DIR/base_checkpoints/mac2"
```

- `model_000020.pt` contains the learned parameters.
- `meta_000020.json` describes the architecture, step, data loader and training settings.
- `optim_000020_rank0.pt` contains the optimizer state for resuming training. Generation only needs the model, metadata and corresponding tokenizer.

For deeper experiments, first change one variable. For example, use `--total-batch-size=512` and `--model-tag=mac2-accum`. You should see two microbatches per update. The trainer divides the loss by two and accumulates both gradients before stepping. This doubles the tokens seen in 20 updates and also changes the trainer’s batch-dependent scaling. Keep the original `mac2` tag for the remaining examples.

## 8. Generate text

### Ask for a completion

Keep the terminal settings from section 7. Our [`complete.py`](complete.py) loads exactly the `mac2` base checkpoint at step 20. It shows the prompt tokenization, the five most likely next pieces and a continuation of at most 24 new tokens.

```bash
# region [Codex] Inspect the top five probabilities, then choose the largest logit at each step.
# The engine caches earlier keys and values.
# endregion
python -m tutorials.tutorial_oa.complete "The sky is" --device-type="$DEVICE"
# region [Codex] Reload the same checkpoint and sample with a fixed seed.
# Temperature changes the sampling distribution without changing the weights.
# endregion
python -m tutorials.tutorial_oa.complete "The sky is" --device-type="$DEVICE" --temperature=0.8
```

The CPU run began like this.

```text
Prompt IDs [4087, 482, 898, 121, 306]
Pieces ['<|bos|>', 'The', ' sk', 'y', ' is']
Logits shape (1, 5, 4096)
Top five next tokens before temperature scaling
0.000349  ' a'
0.000311  ' one'
0.000309  ' made'
0.000308  ' the'
0.000307  ' ever'
```

The three words became four text pieces plus BOS. The leading spaces belong to the pieces. One row of 4,096 scores exists for each of the five positions. The last row predicts what follows ` is`. The largest probability, about 0.00035, is only slightly above a uniform guess of `1/4096 ≈ 0.00024`. Expect jumbled continuations. The successful result is an interpretable sequence of computations and a checkpoint you can reload.

To run the repository’s [built-in sampling and evaluation](../../scripts/base_eval.py#L183-L241) with its own prompts, use the following. It also samples from BOS alone and prints training and validation bits per byte. Selecting the modes explicitly avoids the larger CORE evaluation.

```bash
# region [Codex] Evaluate the saved weights on a small text budget and generate samples.
# Skipping CORE avoids downloading the downstream benchmark suite.
# endregion
python -m scripts.base_eval --device-type="$DEVICE" --model-tag=mac2 --step=20 \
  --eval=bpb,sample --device-batch-size=2 --split-tokens=1024
```

### Trace a single generation step

1. [`load_model`](../../nanochat/checkpoint_manager.py#L166-L191) selects the `base_checkpoints` directory. [`build_model`](../../nanochat/checkpoint_manager.py#L83-L129) reconstructs `GPTConfig`, restores weights, selects evaluation mode and loads the tokenizer. `model.eval()` selects inference behavior for mode-sensitive modules. `torch.inference_mode()` separately turns off autograd bookkeeping.
2. [`complete.py`](complete.py#L37-L56) encodes the prompt and calls `model(ids_tensor)` without targets. `logits[0, -1]` means example zero, last position, all candidate tokens. Softmax converts those 4,096 scores into probabilities for display.
3. [`sample_next_token`](../../nanochat/engine.py#L152-L175) chooses the highest score at temperature zero. At positive temperature it divides logits by temperature, then samples from softmax. Values below 1 sharpen the distribution. The helper shows the **same unscaled** top five for both commands and uses seed 42. It does not restrict sampling to those five.
4. Append the chosen ID to the prefix. Repeat. A text-generating model is **autoregressive** because each generated token becomes input for the next prediction. [`GPT.generate`](../../nanochat/gpt.py#L640-L680) is the short, uncached version to read first. [`Engine.generate_batch`](../../nanochat/engine.py#L313-L338) returns the prompt and completion together, so the helper slices off `len(ids)` before decoding.

### Why cache keys and values?

After reading `red dot`, the model receives `is`. Causality guarantees that appending it cannot change the earlier representations. The new query needs the earlier keys to calculate matches and the earlier values to collect information. Earlier queries have finished producing their own outputs.

| Phase | Fresh input | Keys and values available | Prediction to read |
|---|---|---|---|
| Prefill | `red dot` | positions 0, 1 | after `dot` |
| Decode | `is` | positions 0, 1, 2 | after `is` |
| Decode | generated `red` | positions 0, 1, 2, 3 | after the new `red` |

[`KVCache`](../../nanochat/engine.py#L86-L148) stores two tensors shaped `[layers,B,capacity,KV heads,D]` and the previous normalized embedding needed by the smear path. [`Engine.generate`](../../nanochat/engine.py#L217-L244) processes the prompt once and prepares the decode cache. Then it [passes one new ID per row](../../nanochat/engine.py#L304-L311). [`gpt.py:561–565`](../../nanochat/gpt.py#L561-L565) offsets RoPE by the cache position. The last attention layer advances that position **once per forward call**, so every layer writes to the same time slots.

On Mac, [`flash_attention.py:178–204`](../../nanochat/flash_attention.py#L178-L204) writes the new K and V into the cache and reads only the populated prefix. For a single new query [line 105](../../nanochat/flash_attention.py#L96-L105) uses `is_causal=False`. Why is this safe? The keys supplied to that call already end at the current position. There is no future key to mask.

Caching trades memory for computation. Within a full window, one new query compares against about `T` keys per head instead of recomputing the whole `T × T` table. The [last check in the first lab](trace.py#L96-L108) verifies the prediction at `is` agrees with the full calculation to floating-point tolerance.

## 9. Teach two chat replies

The `mac2` base model learned to continue text. Chat introduces a sequence format with boundaries for the user and assistant. **Supervised fine-tuning (SFT)** starts from existing weights and trains the model on desired replies. We can see this happen without downloading a second dataset.

### Inspect an example before training

[`tutorials/tutorial_oa/fit_chat.py`](fit_chat.py) loads `mac2` at step 20 on CPU. It creates two examples, one for red and one for blue. [`render_conversation`](../../nanochat/tokenizer.py#L153-L246) encodes the messages and produces a flag for each token. Consider a simplified case in which `red` is a single token.

```text
piece     BOS  user_start  question…  user_end  assistant_start  red  assistant_end
flag       0       0          0          0            0           1         1
```

In [`make_example`](fit_chat.py#L12-L31) the input ends one token early, while the targets **and their flags** start one token late.

```python
"""[Codex] Drop the last input and first target so input position t predicts token t+1.
    The outer list creates one batch row."""
x = torch.tensor([ids[:-1]])
y = torch.tensor([ids[1:]])
"""[Codex] Shift the supervision flags with the labels.
    Ignored targets still occupy context and incur computation, but add no direct loss."""
y[torch.tensor([mask[1:]]) == 0] = -1
```

At `assistant_start`, the target is `red`. At `red`, the target is `assistant_end`. The model learns both the answer and when to stop. The question remains available as context. Its own tokens contribute no direct prediction loss, but the model can receive gradients through their influence on the answer.

| Mask | Question it controls | Implementation |
|---|---|---|
| Causal attention mask | May this query read that position? | Block future scores before softmax. |
| SFT loss mask | Should a wrong prediction of this target add to the loss? | Set that target to `-1`, the cross-entropy `ignore_index`. |

### Fit and test

With the section 7 environment still active, run the following. The teaching script uses CPU even if you pretrained on MPS. It averages two per-conversation losses, updates all weights with PyTorch AdamW for 40 steps and saves a small inference checkpoint under `chatsft_checkpoints/dots`. Running it again replaces those two output files. The `mac2` base checkpoint stays intact.

```bash
# region [Codex] Train only on two conversations for 40 CPU updates.
# The dots checkpoint keeps these weights separate from the base model.
# endregion
python -m tutorials.tutorial_oa.fit_chat
# region [Codex] Use greedy decoding to make the two checks repeatable.
# Each new CLI process pays the cost of loading the checkpoint.
# endregion
python -m scripts.chat_cli --source=sft --model-tag=dots --step=40 \
  --device-type=cpu --temperature=0 --prompt="What color is the red dot?"
# [Codex] Change only the color in the prompt and check that the reply changes with it.
python -m scripts.chat_cli --source=sft --model-tag=dots --step=40 \
  --device-type=cpu --temperature=0 --prompt="What color is the blue dot?"
```

On the tested tokenizer, `red` was one token and `blue` split into `b`, `l` and `ue`. Both the CPU-trained and MPS-trained starting checkpoints gave these responses after the exercise.

```text
Assistant: red<|assistant_end|>
Assistant: blue<|assistant_end|>
```

[`chat_cli.py:82–114`](../../scripts/chat_cli.py#L82-L114) wraps user text in the chat markers, appends the assistant start marker and streams IDs until completion. The end marker may be printed. To type your own messages, omit `--prompt`.

```bash
# region [Codex] Keep one process open for several turns to avoid repeated checkpoint loads.
# Longer histories leave less room for new tokens.
# endregion
python -m scripts.chat_cli --source=sft --model-tag=dots --step=40 \
  --device-type=cpu --temperature=0
```

Enter `What color is the red dot?` first. Enter `clear`, then try `What color is the green dot?`. Enter `quit` to exit. Clearing resets the context between trials. The first question tests recall. The second tests whether the learned behavior transfers. In the CPU run, the model answered **red** to the green question even though it had answered both training questions correctly. The low training loss told us how well it fit those two conversations.

### Find the full SFT implementation

The teaching exercise uses a short loop to make the loss mask visible. For the repository’s full path, read [`scripts/chat_sft.py:100–162`](../../scripts/chat_sft.py#L100-L162) for loading base parameters and optimizer state, [lines 174–189](../../scripts/chat_sft.py#L174-L189) for SmolTalk, MMLU and GSM8K, [lines 237–330](../../scripts/chat_sft.py#L237-L330) for packing and masking, and [lines 431–479](../../scripts/chat_sft.py#L431-L479) for saving and learning. Use `python -m scripts.chat_sft --help` to inspect its options.

That trainer loads the larger datasets and packs complete conversations. The 128-token lab context is too short for many of them. If no queued conversation fits, the loader can produce a row consisting entirely of padding. Use a longer-context base run for that project. [`runs/runcpu.sh`](../../runs/runcpu.sh) gives a larger training recipe. Read it before running it, since it sets the default cache path explicitly, retrains a tokenizer and schedules thousands of updates.

## 10. Check your understanding

### Predict, run, explain

1. **Remove the clue.** At [`trace.py:83`](trace.py#L83), evaluate `model(x[:, 1:3])[:, -1].softmax(-1)`. The two prefixes now both say `dot is`. Can their probabilities differ?
2. **Test the mask.** At line 58 compare `scores[0,0,2].softmax(-1)` with `weights[0,0,2]`. Which column becomes exactly zero? Why can a raw score of zero still receive weight?
3. **Check the residual.** Break at [`gpt.py:198`](../../nanochat/gpt.py#L198) on the first training pass. Store `before = x.detach().clone()` in the Debug Console and step over the attention line. Evaluate `(x - before).abs().max().item()`. Repeat after an update.
4. **Estimate memory.** Hold the number of heads and batch size fixed. If `T` doubles, what happens to the size of a materialized attention score table? What about the K/V cache?
5. **Distinguish training from inference.** At the end of `check_predictions`, why can we pass a single input ID with `kv_cache`, while `model(x[:, :1])` without a cache triggers an assertion?

**Answers**

1. No. This model in evaluation mode sees identical prefixes in both rows. It has lost the evidence distinguishing the colors.
2. Column 3 is the future answer. A finite score of zero contributes `exp(0) = 1` before normalization. The negative-infinity mask contributes zero.
3. Initially the difference is zero because `attn.c_proj` starts at zero. After optimization it can be nonzero. This observation concerns the branch inside the block, after the outer residual rescaling.
4. The table grows fourfold because it has two time axes. The cache grows twofold because it stores one K and one V per position per layer. Optimized attention kernels can avoid storing the full table.
5. [`GPT.forward`](../../nanochat/gpt.py#L574-L595) expects `T > 1` on the uncached previous-token mixing path. The cached path keeps the previous embedding and handles one new ID. A prompt consisting only of BOS works through the engine.

### Troubleshooting

| Symptom | What to check |
|---|---|
| `No module named nanochat` or `tutorials.tutorial_oa` | Open the directory containing `pyproject.toml` and `tutorials/tutorial_oa/`. Check `pwd` and `which python`. Run `python -m tutorials.tutorial_oa.trace` from that directory. |
| Editor imports are underlined but Terminal works | Compare the editor’s Python path with `python -c 'import sys; print(sys.executable)'`. Reselect `.venv/bin/python` and open a fresh terminal. |
| A wheel cannot be installed | Check `uname -m` and Python architecture. Use native ARM64, Python 3.10, `uv sync --locked --extra cpu` and this checkout’s lockfile. |
| MPS unavailable, compilation error or device mismatch | Return to `export DEVICE=cpu` and `export TORCH_COMPILE_DISABLE=1` in the same shell. Rerun the training command. |
| Missing data or tokenizer files, or training stalls before step 0 | Print `echo "$NANOCHAT_BASE_DIR"`. Confirm both Parquet files and both tokenizer files. Retry `python -m nanochat.dataset -n 1` if a shard is missing. |
| `total_batch_size ... must be a multiple` | On one Mac divide the total token count by `device_batch_size × max_seq_len`. The quotient must be a positive integer. |
| Out of memory | Reduce `--device-batch-size` from 2 to 1 while keeping the total batch at 256. The trainer will accumulate two passes. Keep `--eval-tokens` at least as large as one microbatch. |
| No checkpoint found | Check the cache path, stage, tag and step. Base completion uses `base/mac2/20`. Chat uses `sft/dots/40`. Always pair a checkpoint with the tokenizer that produced its IDs. |
| `0.00MiB` peak memory or a warning about Flash Attention 3 | [The trainer’s memory counter](../../scripts/base_train.py#L92-L105) reports zero on non-CUDA devices. The SDPA path is expected on a Mac. |
| The generated text is incoherent | Check the target shift, finite loss and saved checkpoint first. Twenty updates on web text are a pipeline check. Use the tiny memorization experiments to observe a clear learned behavior. |

If you can trace a single prediction, you have the core idea. The query at `is` compares with earlier keys. The resulting weights mix values into the current position. Residual additions preserve earlier features, the MLP transforms the combination, and the final head scores possible next tokens. During training the loss sends a signal back through those same operations. During generation the selected token extends the sequence.

## Speedrun file paths

[`runs/speedrun.sh`](../../runs/speedrun.sh#L17-L107) is the full eight-GPU recipe. You can follow the diagram without running it on your Mac. Read down for execution order and across for the files each command uses. The two branches run concurrently until [`wait`](../../runs/speedrun.sh#L55-L79).

[![NanoChat speedrun file flow. The background ClimbMix download overlaps tokenizer training and evaluation. Base training produces a checkpoint used by both base evaluation and chat fine-tuning. Chat evaluation reads the separate SFT checkpoint.](speedrun.svg)](speedrun.svg)

[Open the full-size diagram](speedrun.svg) · [Python environment](../../runs/speedrun.sh#L17-L45) · [Tokenizer stages](../../runs/speedrun.sh#L50-L79) · [Training and evaluation](../../runs/speedrun.sh#L81-L107)

**Follow the weights.** The first file to look for after pretraining is `$HOME/.cache/nanochat/base_checkpoints/d24/model_005568.pt`. Both `scripts.base_eval` and `scripts.chat_sft` read that file. Evaluation writes its scores to a separate CSV. Fine-tuning starts from the weights and writes a new checkpoint under `chatsft_checkpoints/d24/`. The `-i sft` flag tells `scripts.chat_eval` to load that second checkpoint.

**Check the cache before running.** The script sets `NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"` inside the shell, overriding the Mac lab’s directory. Training the tokenizer again can replace the vocabulary used by an older checkpoint. The diagram assumes an empty cache and a successful run. In a shared cache, the [automatic checkpoint selector](../../nanochat/checkpoint_manager.py#L132-L191) prefers the largest numeric depth and then the latest step for that tag. The [data loader](../../nanochat/dataloader.py#L35-L42) also sees any extra shards already present.

<details>
<summary>Exact inputs and outputs for each command</summary>

Paths in the table are relative to `$HOME/.cache/nanochat/`. A leading `./` marks a repository path. `{r}` is a GPU worker rank from 0 through 7. `{s}` is the final fine-tuning step padded to six digits. The shell uses `python -m` for the first four module calls and `torchrun --standalone --nproc_per_node=8 -m` for the final four.

| Command | Reads | Writes or prints |
|---|---|---|
| [Environment setup](../../runs/speedrun.sh#L17-L33) | `./.python-version`, `./pyproject.toml`, `./uv.lock`. If `uv` is missing, the script fetches `https://astral.sh/uv/install.sh`. | Creates the cache directory. Creates or syncs `./.venv/` with the GPU extra and sources `./.venv/bin/activate`. |
| [`nanochat.dataset -n 8`](../../nanochat/dataset.py#L149-L175) | [ClimbMix shard URLs](../../nanochat/dataset.py#L23-L27) ending in `shard_NNNNN.parquet`. | `base_data_climbmix/shard_00000.parquet` through `shard_00007.parquet` and the validation file `base_data_climbmix/shard_06542.parquet`. |
| [`nanochat.dataset -n 170 &`](../../nanochat/dataset.py#L90-L122) | Same source. Checks for existing files first. | Adds `base_data_climbmix/shard_00008.parquet` through `shard_00169.parquet`. Each download uses a temporary `.tmp` suffix until complete. The number 170 is the total training shard count requested. |
| [`scripts.tok_train`](../../scripts/tok_train.py#L18-L106) | Training files from `base_data_climbmix/*.parquet`, stopping at about two billion characters. The [split logic](../../nanochat/dataset.py#L69-L87) holds out the last sorted file. | [`tokenizer/tokenizer.pkl`](../../nanochat/tokenizer.py#L145-L151) maps between text and IDs. `tokenizer/token_bytes.pt` stores the byte counts used to score bits per byte. |
| [`scripts.tok_eval`](../../scripts/tok_eval.py#L149-L184) | `tokenizer/tokenizer.pkl`, the first row group of each split, examples inside `./scripts/tok_eval.py` and the `gpt2` and `cl100k_base` encodings from tiktoken. | Prints [compression comparisons](../../scripts/tok_eval.py#L251-L255) to the terminal. The reference vocabularies use tiktoken’s own cache. |
| [`scripts.base_train`](../../scripts/base_train.py#L534-L561) | `base_data_climbmix/*.parquet`, both files under `tokenizer/` and the CORE bundle for [periodic evaluation](../../scripts/base_train.py#L494-L504). | Under `base_checkpoints/d24/`, writes `model_005568.pt`, `meta_005568.json` and `optim_005568_rank{r}.pt`. |
| [`scripts.base_eval`](../../scripts/base_eval.py#L164-L171) | `base_checkpoints/d24/model_005568.pt` and `meta_005568.json`, both tokenizer files, train and validation shards, and the CORE bundle. | Writes [`base_eval/base_model_005568.csv`](../../scripts/base_eval.py#L245-L265) with task and aggregate CORE scores. Prints samples, bits per byte and CORE. |
| [`scripts.chat_sft`](../../scripts/chat_sft.py#L100-L162) | Same base weights and metadata, each worker’s optimizer file if present, both tokenizer files and the chat task files below. | Under [`chatsft_checkpoints/d24/`](../../scripts/chat_sft.py#L431-L457), writes `model_{s}.pt`, `meta_{s}.json` and `optim_{s}_rank{r}.pt`. |
| [`scripts.chat_eval -i sft`](../../scripts/chat_eval.py#L220-L264) | `chatsft_checkpoints/d24/model_{s}.pt` and `meta_{s}.json`, `tokenizer/tokenizer.pkl` and the five benchmark test sets below. | Prints per-task accuracies and ChatCORE. There is no default chat results file. |

**Why `005568`?** With depth 24 and 32,768 vocabulary entries, the [trainer’s sizing rule](../../scripts/base_train.py#L294-L321) counts 729,810,624 parameters in the blocks and output head. The script requests eight training tokens per counted parameter, giving 5,838,484,992 tokens. [Integer division](../../scripts/base_train.py#L385-L399) by 1,048,576 tokens per update gives 5,568 updates. The [checkpoint writer](../../nanochat/checkpoint_manager.py#L41-L62) pads that number to six digits. Rank 0 writes the weights and metadata. Each rank saves its own optimizer file. Fine-tuning [stops when its packed data runs out](../../scripts/chat_sft.py#L287-L303), so its final step can differ.

**Optional output.** The [`screen -L` example](../../runs/speedrun.sh#L6-L11) records terminal output in `./runs/speedrun.log`. An ordinary Bash launch leaves it on the terminal. External experiment logging defaults to `WANDB_RUN=dummy`. The final [`scripts.chat_cli` example](../../runs/speedrun.sh#L106-L107) is commented out.

</details>

<details>
<summary>Files that training and evaluation download on first use</summary>

**ClimbMix.** Both download commands request files from `https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main/shard_NNNNN.parquet`. The five digits match the local filename.

**Reference tokenizers.** For the compression comparison, tiktoken fetches `vocab.bpe` and `encoder.json` for GPT-2 and `cl100k_base.tiktoken` for the other reference. The locked version caches these under `TIKTOKEN_CACHE_DIR`, then `DATA_GYM_CACHE_DIR` if set instead, or `data-gym-cache/` in the system temporary directory by default. It derives local filenames from the download URLs.

**CORE.** Both base stages call [`evaluate_core`](../../scripts/base_eval.py#L59-L107). The first call downloads `eval_bundle.zip` from [the configured source](../../scripts/base_eval.py#L42-L55) and unpacks `eval_bundle/`. The evaluator reads `eval_bundle/core.yaml`, `eval_bundle/eval_meta_data.csv` and `eval_bundle/eval_data/{dataset_uri}`. The YAML supplies each `dataset_uri`, for example `language_understanding/hellaswag.jsonl`.

**Chat tasks.** The [dataset helper](../../tasks/common.py#L50-L95) replaces the slash in each Hugging Face repository ID with `--`. It caches a `manifest.json` and numbered files such as `00000.parquet` under `task_data/{slug}/{subset}/{split}/`. For example, `task_data/openai--gsm8k/main/train/00000.parquet` supplies math conversations for fine-tuning.

| Path under `task_data/` | Training split | Validation or benchmark split |
|---|---|---|
| `HuggingFaceTB--smol-smoltalk/default/` | `train/` | `test/` for SFT validation |
| `cais--mmlu/all/` | `auxiliary_train/` | `test/` for validation and ChatCORE |
| `openai--gsm8k/main/` | `train/` | `test/` for validation and ChatCORE |
| `allenai--ai2_arc/ARC-Easy/` | — | `test/` for ChatCORE |
| `allenai--ai2_arc/ARC-Challenge/` | — | `test/` for ChatCORE |
| `openai--openai_humaneval/openai_humaneval/` | — | `test/` for ChatCORE |

[Fine-tuning](../../scripts/chat_sft.py#L174-L189) uses three datasets for training and validation. It also [checks ChatCORE during training](../../scripts/chat_sft.py#L397-L416), so the [five benchmark test sets](../../scripts/chat_eval.py#L179-L190) can already be cached when the final evaluation starts.

</details>
