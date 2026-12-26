# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Engine for efficient inference of our models.

Everything works around token sequences:
- The user can send token sequences to the engine
- The engine returns the next token

Notes:
- The engine knows nothing about tokenization, it's purely token id sequences.

The whole thing is made as efficient as possible.
"""

import torch
import torch.nn.functional as F
import signal
import warnings
from contextlib import contextmanager
from collections import deque
from collections.abc import Iterator
from types import FrameType
from typing import Any
from torch import Tensor
from nanochat.common import compute_init, autodetect_device_type, COMPUTE_DTYPE
from nanochat.checkpoint_manager import load_model
from nanochat.gpt import GPT
from nanochat.tokenizer import RustBPETokenizer

# -----------------------------------------------------------------------------
# Calculator tool helpers
#[AI] 
# [AI] CONCEPT (tool use): the model can learn to emit "<|python_start|> 12*7 <|python_end|>" in its output. The
# [AI] Engine below spots this, runs the expression with the helpers in this section, and injects the answer back
# [AI] into the token stream. This lets a small model get exact arithmetic / letter counting "for free" instead of
# [AI] having to memorize it in its weights.
# [AI] These helpers are a lightweight guard (not a hardened sandbox): the expression is filtered by a character
# [AI] whitelist and a deny-list below, and is evaluated with a wall-clock timeout.

"""
[AI] A context manager that raises an exception if the body takes longer than `duration` seconds.
HOW: uses a Unix SIGALRM timer (signal.alarm); when it fires, the handler raises in the main thread, which
interrupts the running eval(). Unix-only and main-thread-only (limitations of the signal module).
"""
@contextmanager
def timeout(duration: int, formula: str) -> Iterator[None]:
    def timeout_handler(signum: int, frame: FrameType | None) -> None:
        raise Exception(f"'{formula}': timed out after {duration} seconds")

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(duration)
    yield
    # [AI] cancel the pending alarm if the body finished in time (alarm(0) = "disarm")
    signal.alarm(0)

"""
[AI] Evaluate `formula` with Python's eval under a time limit; returns None on ANY failure (bad syntax, timeout,
division by zero, ...). A wrong calculator call by the model is simply ignored rather than crashing
generation.
"""
def eval_with_timeout(formula: str, max_time: int = 3) -> Any:
    try:
        with timeout(max_time, formula):
            with warnings.catch_warnings():
                """
                [AI] malformed model output (e.g. "3(4)") can make the compiler emit SyntaxWarnings;
                keep logs clean
                """
                warnings.simplefilter("ignore", SyntaxWarning)
                # [AI] empty __builtins__ and empty locals: the expression cannot call open(), __import__(), etc.
                return eval(formula, {"__builtins__": {}}, {})
    except Exception as e:
        # [AI] make sure a still-armed alarm (e.g. from an exception raised mid-body) can't fire later
        signal.alarm(0)
        # print(f"Warning: Failed to eval {formula}, exception: {e}") # it's ok ignore wrong calculator usage
        return None

"""
[AI] Entry point used by the Engine: decide whether `expr` (decoded text the model wrote between the python
tokens) is something we are willing to evaluate, and if so evaluate it. Returns the result, or None to refuse.
Two kinds of expressions are supported: (1) pure arithmetic, (2) a string method call like "abc".count("a").
"""
def use_calculator(expr: str) -> Any:
    """
    Evaluate a Python expression safely.
    Supports both math expressions and string operations like .count()
    """
    # Remove commas from numbers
    # [AI] (models often write "1,234"; commas would otherwise be a syntax error / build a tuple)
    expr = expr.replace(",", "")

    # Check if it's a pure math expression (old behavior)
    """
    [AI] Whitelist approach: only digits, operators, dots, parentheses and spaces are allowed, so no names or
    function calls can appear at all.
    """
    if all([x in "0123456789*+-/.() " for x in expr]):
        if "**" in expr:  # disallow power operator
            # [AI] (a tiny expression like 9**9**9 could burn huge CPU/memory before the timeout helps)
            return None
        return eval_with_timeout(expr)

    # Check if it's a string operation we support
    # Allow: strings (single/double quotes), .count(), letters, numbers, spaces, parens
    allowed_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'\"()._ "
    if not all([x in allowed_chars for x in expr]):
        return None

    # Disallow dangerous patterns
    """
    [AI] Defense in depth: substring deny-list of names that could reach files, the interpreter, or object
    internals (the "__" entry blocks dunder-attribute tricks like ().__class__).
    """
    dangerous_patterns = ['__', 'import', 'exec', 'eval', 'compile', 'open', 'file',
                         'input', 'raw_input', 'globals', 'locals', 'vars', 'dir',
                         'getattr', 'setattr', 'delattr', 'hasattr']
    expr_lower = expr.lower()
    if any(pattern in expr_lower for pattern in dangerous_patterns):
        return None

    # Only allow .count() method for now (can expand later)
    if '.count(' not in expr:
        return None

    # Evaluate with timeout
    return eval_with_timeout(expr)

# -----------------------------------------------------------------------------
"""
[AI] CONCEPT (KV cache): in a Transformer, each new token's attention needs the Keys and Values of ALL previous
tokens at every layer. Without a cache you'd recompute K and V for the whole prefix on every step, so
generating n tokens would cost O(n^2) token-forward-passes in total. With a cache, each step only computes
K/V for the single new token and appends them, so each decode step processes 1 token (attention still reads
the whole cache, i.e. O(n) per step, but the expensive matmuls are not repeated).
Trade-off: the cache costs memory ~ 2 (K and V) * n_layers * batch * seq_len * n_kv_heads * head_dim * bytes.
"""
class KVCache:
    """
    KV Cache designed for Flash Attention 3's flash_attn_with_kvcache API.

    Key differences from FA2-style cache:
    - Tensors are (B, T, H, D) not (B, H, T, D)
    - FA3 updates the cache in-place during flash_attn_with_kvcache
    - Position tracked per batch element via cache_seqlens tensor
    """

    def __init__(
        self,
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int,
        num_layers: int,
        device: str | torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        # Pre-allocate cache tensors: (n_layers, B, T, H, D)
        """
        [AI] Allocating the full max length up front (zeros) avoids re-allocating / concatenating on every decode
        step. Only the first cache_seqlens[b] positions of row b hold valid data; the rest is ignored.
        NOTE: H here is the number of KV heads (n_kv_head, may be < number of query heads), which shrinks
        the cache when the model uses grouped-query attention.
        """
        self.k_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        self.v_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        # Current sequence length per batch element (FA3 needs int32)
        """
        [AI] This is the "write pointer": the attention kernel writes new K/V at index cache_seqlens[b] and
        attends over [0, cache_seqlens[b] + new_tokens).
        """
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        # Previous token's normalized embedding for smear (set by model forward pass)
        """
        [AI] The "smear" mixes info from the previous token's embedding into the current one. During
        incremental decoding the model only sees 1 token at a time, so it must remember the last one here.
        """
        self.prev_embedding: Tensor | None = None

    def reset(self) -> None:
        """Reset cache to empty state."""
        # [AI] Just rewinding the pointers is enough; stale K/V values past the pointer are never read.
        self.cache_seqlens.zero_()
        self.prev_embedding = None

    def get_pos(self) -> int:
        """Get current position (assumes all batch elements at same position)."""
        # [AI] .item() copies a GPU scalar to the CPU (forces a sync); fine here since it's called once per forward.
        return self.cache_seqlens[0].item()

    def get_layer_cache(self, layer_idx: int) -> tuple[Tensor, Tensor]:
        """Return (k_cache, v_cache) views for a specific layer."""
        # [AI] Indexing the first dim returns views (no copy), so the attention kernel can write in place.
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def advance(self, num_tokens: int) -> None:
        """Advance the cache position by num_tokens."""
        """
        [AI] The model calls this once per forward pass (after the last layer) so every layer sees the same
        pre-advance position while it is processing the current tokens.
        """
        self.cache_seqlens += num_tokens

    """
    [AI] INTENT: sampling several completions of the same prompt. CONCEPT: the prompt (prefill) is identical for
    all samples, so we compute it once with batch size 1 and copy the resulting K/V into every batch row,
    instead of running the (expensive, compute-bound) prompt pass num_samples times.
    """
    def prefill(self, other: "KVCache") -> None:
        """
        Copy cached KV from another cache into this one.
        Used when we do batch=1 prefill and then want to generate multiple samples in parallel.
        """
        assert self.get_pos() == 0, "Cannot prefill a non-empty KV cache"
        assert self.n_layers == other.n_layers and self.n_heads == other.n_heads and self.head_dim == other.head_dim
        assert self.max_seq_len >= other.max_seq_len
        other_pos = other.get_pos()
        """
        [AI] Slice assignment broadcasts the batch=1 source across all B rows of the destination
        (shapes: (L, 1, :pos, H, D) -> (L, B, :pos, H, D)). Only the filled prefix is copied.
        """
        self.k_cache[:, :, :other_pos, :, :] = other.k_cache[:, :, :other_pos, :, :]
        self.v_cache[:, :, :other_pos, :, :] = other.v_cache[:, :, :other_pos, :, :]
        self.cache_seqlens.fill_(other_pos)
        # Copy smear state: expand batch=1 prev_embedding to num_samples
        # [AI] expand() is a zero-copy broadcast view; .clone() makes it a real tensor so rows can diverge later.
        if other.prev_embedding is not None:
            self.prev_embedding = other.prev_embedding.expand(self.batch_size, -1, -1).clone()

# -----------------------------------------------------------------------------
"""
[AI] CONCEPT (sampling): the model outputs "logits", one unnormalized score per vocabulary token. To pick the
next token we turn them into a probability distribution and sample from it.
- temperature T: probs = softmax(logits / T). T < 1 sharpens the distribution (more deterministic),
  T > 1 flattens it (more random). T == 0 is treated as the limit T -> 0, i.e. greedy argmax.
- top-k: keep only the k highest-scoring tokens and renormalize, so very unlikely tokens can never be picked.
The caller passes a torch.Generator (`rng`) so sampling is reproducible for a given seed.
"""
@torch.inference_mode()
def sample_next_token(logits: Tensor, rng: torch.Generator, temperature: float = 1.0, top_k: int | None = None) -> Tensor:
    """Sample a single next token from given logits of shape (B, vocab_size). Returns (B, 1)."""
    assert temperature >= 0.0, "temperature must be non-negative"
    if temperature == 0.0:
        # [AI] greedy decoding: deterministic, always the single most likely token. (B, vocab) -> (B, 1)
        return torch.argmax(logits, dim=-1, keepdim=True)
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        # [AI] vals, idx: (B, k) top scores (sorted descending) and their vocabulary ids
        vals, idx = torch.topk(logits, k, dim=-1)
        vals = vals / temperature
        # [AI] softmax only over the k survivors => this is the renormalization step of top-k sampling
        probs = F.softmax(vals, dim=-1)
        # [AI] `choice` is a position within the top-k list, (B, 1); map it back to a real vocabulary id
        choice = torch.multinomial(probs, num_samples=1, generator=rng)
        return idx.gather(1, choice)
    else:
        # [AI] plain sampling from the full vocabulary distribution
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=rng)

# -----------------------------------------------------------------------------

"""
[AI] One RowState per sample in the batch. Rows in a batch can be in different situations at the same time (one
may be in the middle of a calculator call, another already finished), so this bookkeeping is kept per row.
"""
class RowState:
    # Per-row state tracking during generation
    def __init__(self, current_tokens: list[int] | None = None) -> None:
        self.current_tokens = current_tokens or [] # Current token sequence for this row
        self.forced_tokens: deque[int] = deque() # Queue of tokens to force inject
        self.in_python_block = False # Whether we are inside a python block
        self.python_expr_tokens: list[int] = [] # Tokens of the current python expression
        self.completed = False # Whether this row has completed generation

"""
[AI] The Engine drives autoregressive generation: repeatedly feed tokens to the model, sample one new token per
row, append, and repeat. It wraps the KV cache, sampling, and the calculator tool-use state machine.
"""
class Engine:

    def __init__(self, model: GPT, tokenizer: RustBPETokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer # needed for tool use

    """
    [AI] This is a Python generator: it `yield`s one (token_column, token_masks) per step so callers can stream
    output as it is produced. torch.inference_mode() disables autograd bookkeeping (no graph, no saved
    activations), which saves memory and a bit of time since we never call backward() here.
    """
    @torch.inference_mode()
    def generate(
        self,
        tokens: list[int],
        num_samples: int = 1,
        max_tokens: int | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        seed: int = 42,
    ) -> Iterator[tuple[list[int], list[int]]]:
        """Same as generate, but does single prefill and then clones the KV cache."""
        assert isinstance(tokens, list) and isinstance(tokens[0], int), "expecting list of ints"
        device = self.model.get_device()
        # Allocate the KV cache in the compute dtype so it matches what the forward pass emits
        dtype = COMPUTE_DTYPE
        # [AI] dedicated RNG so sampling is reproducible and doesn't disturb the global torch random state
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)

        # Get the special tokens we need to coordinate the tool use state machine
        # [AI] (these ids are learned/used during chat finetuning; see render_conversation in tokenizer.py)
        get_special = lambda s: self.tokenizer.encode_special(s)
        python_start = get_special("<|python_start|>")
        python_end = get_special("<|python_end|>")
        output_start = get_special("<|output_start|>")
        output_end = get_special("<|output_end|>")
        assistant_end = get_special("<|assistant_end|>") # if sampled, ends row
        bos = self.tokenizer.get_bos_token_id() # if sampled, ends row

        # 1) Run a batch 1 prefill of the prompt tokens
        """
        [AI] CONCEPT (prefill vs decode): inference has two phases. PREFILL processes the whole prompt in a single
        forward pass (all prompt tokens in parallel, so it keeps the GPU busy) and fills the KV cache.
        DECODE then generates one token at a time, reading the cache; each step handles a single token per
        row, so it is typically limited by memory bandwidth (reading weights + cache) rather than compute.
        """
        m = self.model.config
        """
        [AI] n_kv_head can be smaller than n_head (grouped-query attention) => smaller cache;
        head_dim = embedding width split evenly across the query heads
        """
        kv_model_kwargs = {"num_heads": m.n_kv_head, "head_dim": m.n_embd // m.n_head, "num_layers": m.n_layer}
        kv_cache_prefill = KVCache(
            batch_size=1,
            seq_len=len(tokens),
            device=device,
            dtype=dtype,
            **kv_model_kwargs,
        )
        ids = torch.tensor([tokens], dtype=torch.long, device=device)  # [AI] (1, T_prompt) token ids
        logits = self.model.forward(ids, kv_cache=kv_cache_prefill)  # [AI] (1, T_prompt, vocab_size)
        """
        [AI] Only the logits at the LAST prompt position predict the first new token. expand() broadcasts the
        single row to num_samples rows without copying memory (each sample then samples independently).
        """
        logits = logits[:, -1, :].expand(num_samples, -1)  # (num_samples, vocab_size)

        # 2) Replicate the KV cache for each sample/row
        """
        [AI] Size the decode cache to prompt + max_tokens when known (smaller allocation => less memory);
        otherwise fall back to the model's maximum context length.
        """
        kv_length_hint = (len(tokens) + max_tokens) if max_tokens is not None else self.model.config.sequence_len
        kv_cache_decode = KVCache(
            batch_size=num_samples,
            seq_len=kv_length_hint,
            device=device,
            dtype=dtype,
            **kv_model_kwargs,
        )
        # [AI] Prompt is computed once (batch=1) and copied to all rows, rather than recomputed num_samples times
        kv_cache_decode.prefill(kv_cache_prefill)
        del kv_cache_prefill # no need to keep this memory around

        # 3) Initialize states for each sample
        row_states = [RowState(tokens.copy()) for _ in range(num_samples)]

        # 4) Main generation loop
        """
        [AI] Each iteration = one decode step: sample from the current logits, handle tool-use logic on the CPU,
        then run the model on the chosen tokens (1 token per row) to get logits for the next iteration.
        """
        num_generated = 0
        while True:
            # Stop condition: we've reached max tokens
            if max_tokens is not None and num_generated >= max_tokens:
                break
            # Stop condition: all rows are completed
            if all(state.completed for state in row_states):
                break

            # Sample the next token for each row
            next_ids = sample_next_token(logits, rng, temperature, top_k)  # (B, 1)
            # [AI] .tolist() moves the (B,) ids to the CPU in one transfer so the per-row Python logic below is cheap
            sampled_tokens = next_ids[:, 0].tolist()

            # Process each row: choose the next token, update state, optional tool use
            """
            [AI] CONCEPT (tool-use state machine): per row we track whether we're inside
            <|python_start|> ... <|python_end|>. On python_end we run the calculator on the collected tokens
            and queue "<|output_start|> result <|output_end|>" in `forced_tokens`. Those are then emitted
            on subsequent steps INSTEAD of the sampled token (the model is "told" the result), and the
            mask records 0 for them so training code (e.g. RL) knows they were not sampled by the model.
            """
            token_column: list[int] = [] # contains the next token id along each row
            token_masks: list[int] = [] # contains the mask (was it sampled (1) or forced (0)?) along each row
            for i, state in enumerate(row_states):
                # Select the next token in this row
                is_forced = len(state.forced_tokens) > 0 # are there tokens waiting to be forced in deque?
                token_masks.append(0 if is_forced else 1) # mask is 0 if forced, 1 if sampled
                next_token = state.forced_tokens.popleft() if is_forced else sampled_tokens[i]
                token_column.append(next_token)
                # Update the state of this row to include the next token
                state.current_tokens.append(next_token)
                # On <|assistant_end|> or <|bos|>, mark the row as completed
                if next_token == assistant_end or next_token == bos:
                    state.completed = True
                # Handle tool logic
                if next_token == python_start:
                    state.in_python_block = True
                    state.python_expr_tokens = []
                elif next_token == python_end and state.in_python_block:
                    state.in_python_block = False
                    if state.python_expr_tokens:
                        expr = self.tokenizer.decode(state.python_expr_tokens)
                        result = use_calculator(expr)
                        """
                        [AI] result is None when the expression was refused / invalid: then nothing is injected
                        and the model just keeps generating on its own
                        """
                        if result is not None:
                            result_tokens = self.tokenizer.encode(str(result))
                            state.forced_tokens.append(output_start)
                            state.forced_tokens.extend(result_tokens)
                            state.forced_tokens.append(output_end)
                    state.python_expr_tokens = []
                elif state.in_python_block:
                    state.python_expr_tokens.append(next_token)

            # Yield the token column
            # [AI] (generator: execution pauses here until the caller asks for the next step => streaming output)
            yield token_column, token_masks
            num_generated += 1

            # Prepare logits for next iteration
            """
            [AI] Decode step: feed ONLY the new token of each row, shape (B, 1). The KV cache supplies all earlier
            context, so this costs one token of compute per row rather than re-running the whole sequence.
            Note rows that already finished keep being fed tokens until all rows are done (batch stays
            rectangular), their output is just ignored by the callers.
            """
            ids = torch.tensor(token_column, dtype=torch.long, device=device).unsqueeze(1)
            logits = self.model.forward(ids, kv_cache=kv_cache_decode)[:, -1, :]  # (B, vocab_size)

    """
    [AI] Convenience wrapper around the streaming generator: consume it fully and return finished sequences.
    Returns (results, masks): per-sample token lists including the prompt, and a parallel 0/1 list marking
    which tokens were sampled by the model (1) vs. part of the prompt or forced by the tool (0).
    """
    def generate_batch(self, tokens: list[int], num_samples: int = 1, **kwargs: Any) -> tuple[list[list[int]], list[list[int]]]:
        """
        Non-streaming batch generation that just returns the final token sequences.
        Returns a list of token sequences (list of lists of ints).
        Terminal tokens (assistant_end, bos) are not included in the results.
        """
        assistant_end = self.tokenizer.encode_special("<|assistant_end|>")
        bos = self.tokenizer.get_bos_token_id()
        results = [tokens.copy() for _ in range(num_samples)]
        masks = [[0] * len(tokens) for _ in range(num_samples)]
        completed = [False] * num_samples
        """
        [AI] Rows finish at different times; once a row has seen a terminator we stop appending to it
        (the terminator itself is not stored).
        """
        for token_column, token_masks in self.generate(tokens, num_samples, **kwargs):
            for i, (token, mask) in enumerate(zip(token_column, token_masks)):
                if not completed[i]:
                    if token == assistant_end or token == bos:
                        completed[i] = True
                    else:
                        results[i].append(token)
                        masks[i].append(mask)
            # Stop if all rows are completed
            if all(completed):
                break
        return results, masks


if __name__ == "__main__":
    """
    Quick inline test to make sure that the naive/slow model.generate function
    is equivalent to the faster Engine.generate function here.
    """
    import time
    # init compute
    device_type = autodetect_device_type()
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    # load the model and tokenizer
    model, tokenizer, meta = load_model("base", device, phase="eval")
    bos_token_id = tokenizer.get_bos_token_id()
    # common hyperparameters
    kwargs: dict[str, Any] = dict(max_tokens=64, temperature=0.0)
    # set the starting prompt
    prompt_tokens = tokenizer.encode("The chemical formula of water is", prepend=bos_token_id)
    # generate the reference sequence using the model.generate() function
    generated_tokens = []
    # [AI] CUDA kernels run asynchronously; synchronize() before reading the clock so timings are accurate
    torch.cuda.synchronize()
    t0 = time.time()
    stream = model.generate(prompt_tokens, **kwargs)
    for token in stream:
        generated_tokens.append(token)
        chunk = tokenizer.decode([token])
        print(chunk, end="", flush=True)
    print()
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"Reference time: {t1 - t0:.2f}s")
    reference_ids = generated_tokens
    # generate tokens with Engine
    generated_tokens = []
    engine = Engine(model, tokenizer)
    stream = engine.generate(prompt_tokens, num_samples=1, **kwargs) # note: runs in fp32
    torch.cuda.synchronize()
    t0 = time.time()
    for token_column, token_masks in stream:
        token = token_column[0] # only print out the first row
        generated_tokens.append(token)
        chunk = tokenizer.decode([token])
        print(chunk, end="", flush=True)
    print()
    torch.cuda.synchronize()
    t1 = time.time()
    print(f"Engine time: {t1 - t0:.2f}s")
    # compare the two sequences
    """
    [AI] With temperature=0 (greedy) both paths are deterministic, so they should produce identical tokens
    if the KV-cache implementation is correct.
    """
    for i in range(len(reference_ids)):
        if reference_ids[i] != generated_tokens[i]:
            print(f"Mismatch at {i}: {reference_ids[i]} != {generated_tokens[i]}")
            break
    print(f"Match: {reference_ids == generated_tokens}")
