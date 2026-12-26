"""
Engine for efficient inference of our models.

Everything works around token sequences:
- The user can send token sequences to the engine
- The engine returns the next token

Notes:
- The engine knows nothing about tokenization, it's purely token id sequences.

The whole thing is made as efficient as possible.
"""

from __future__ import annotations

import signal
import warnings
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType
from typing import Protocol, TypedDict

import torch
import torch.nn.functional as F
from torch import Tensor

from nanochat.common import compute_init, autodetect_device_type, COMPUTE_DTYPE
from nanochat.checkpoint_manager import load_model

# -----------------------------------------------------------------------------
# Calculator tool helpers
"""[Codex] The calculator runs synchronously in the generation loop. Bound the wait for a malformed
    expression so one row does not indefinitely delay the rest of the batch."""
@contextmanager
def timeout(duration: int, formula: str) -> Iterator[None]:
    def timeout_handler(signum: int, frame: FrameType | None) -> None:
        raise Exception(f"'{formula}': timed out after {duration} seconds")

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(duration)
    yield
    signal.alarm(0)

def eval_with_timeout(formula: str, max_time: int = 3) -> object | None:
    try:
        with timeout(max_time, formula):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                return eval(formula, {"__builtins__": {}}, {})
    except Exception as e:
        signal.alarm(0)
        # print(f"Warning: Failed to eval {formula}, exception: {e}") # it's ok ignore wrong calculator usage
        return None

def use_calculator(expr: str) -> object | None:
    """
    Evaluate a Python expression safely.
    Supports both math expressions and string operations like .count()
    """
    """[Codex] Normalize thousands separators before testing the limited calculator syntax.
        The checks and alarm below reduce accidental misuse. They do not isolate arbitrary Python
        code."""
    expr = expr.replace(",", "")

    # Check if it's a pure math expression (old behavior)
    if all([x in "0123456789*+-/.() " for x in expr]):
        if "**" in expr:  # disallow power operator
            return None
        return eval_with_timeout(expr)

    # Check if it's a string operation we support
    # Allow: strings (single/double quotes), .count(), letters, numbers, spaces, parens
    allowed_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'\"()._ "
    if not all([x in allowed_chars for x in expr]):
        return None

    # Disallow dangerous patterns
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
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        """[Codex] Reserve one key and one value per layer, sequence, position and K/V head.
            Fixed capacity avoids concatenating the prefix at every step. Both arrays together
            cost 2*layers*B*T*heads*head_dim elements."""
        self.k_cache: Tensor = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        self.v_cache: Tensor = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        # Current sequence length per batch element (FA3 needs int32)
        self.cache_seqlens: Tensor = torch.zeros(batch_size, dtype=torch.int32, device=device)
        # Previous token's normalized embedding for smear (set by model forward pass)
        self.prev_embedding: Tensor | None = None

    def reset(self) -> None:
        """Reset cache to empty state."""
        """[Codex] Invalidate old slots by rewinding the length. Future calls overwrite them before
            reading, so reset need not zero the large K and V arrays."""
        self.cache_seqlens.zero_()
        self.prev_embedding = None

    def get_pos(self) -> int:
        """Get current position (assumes all batch elements at same position)."""
        return int(self.cache_seqlens[0].item())

    def get_layer_cache(self, layer_idx: int) -> tuple[Tensor, Tensor]:
        """Return (k_cache, v_cache) views for a specific layer."""
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def advance(self, num_tokens: int) -> None:
        """Advance the cache position by num_tokens."""
        self.cache_seqlens += num_tokens

    def prefill(self, other: KVCache) -> None:
        """
        Copy cached KV from another cache into this one.
        Used when we do batch=1 prefill and then want to generate multiple samples in parallel.
        """
        assert self.get_pos() == 0, "Cannot prefill a non-empty KV cache"
        assert self.n_layers == other.n_layers and self.n_heads == other.n_heads and self.head_dim == other.head_dim
        assert self.max_seq_len >= other.max_seq_len
        """[Codex] Broadcast a single prefilled prefix into the destination rows.
            Each row gets independent storage for its future tokens. Copying the prompt once per
            sample avoids rerunning the Transformer for every identical prompt."""
        other_pos = other.get_pos()
        self.k_cache[:, :, :other_pos, :, :] = other.k_cache[:, :, :other_pos, :, :]
        self.v_cache[:, :, :other_pos, :, :] = other.v_cache[:, :, :other_pos, :, :]
        self.cache_seqlens.fill_(other_pos)
        # Copy smear state: expand batch=1 prev_embedding to num_samples
        if other.prev_embedding is not None:
            self.prev_embedding = other.prev_embedding.expand(self.batch_size, -1, -1).clone()

# -----------------------------------------------------------------------------
@torch.inference_mode()
def sample_next_token(
    logits: Tensor,
    rng: torch.Generator | None,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> Tensor:
    """Sample a single next token from given logits of shape (B, vocab_size). Returns (B, 1)."""
    assert temperature >= 0.0, "temperature must be non-negative"
    """[Codex] Temperature zero chooses the maximum directly. Softmax preserves the ordering, so
        there is no need to form probabilities or draw a random sample in this case."""
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    if top_k is not None and top_k > 0:
        """[Codex] Find the k highest scores first.
            Normalization and sampling then operate on only k candidates. gather maps the sampled
            position in this shortlist back to a vocabulary ID."""
        k = min(top_k, logits.size(-1))
        vals, idx = torch.topk(logits, k, dim=-1)
        vals = vals / temperature
        probs = F.softmax(vals, dim=-1)
        choice = torch.multinomial(probs, num_samples=1, generator=rng)
        return idx.gather(1, choice)
    else:
        """[Codex] The unrestricted path samples from the whole vocabulary.
            Lower positive temperature magnifies score differences and concentrates mass on a
            smaller set of likely tokens."""
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=rng)

# -----------------------------------------------------------------------------

class RowState:
    """[Codex] Batched decoding advances all rows one token at a time.
        Each row can nevertheless be inside a different tool call. A deque keeps insertion and
        removal of forced IDs cheap."""
    def __init__(self, current_tokens: list[int] | None = None) -> None:
        self.current_tokens: list[int] = current_tokens or [] # Current token sequence for this row
        self.forced_tokens: deque[int] = deque() # Queue of tokens to force inject
        self.in_python_block = False # Whether we are inside a python block
        self.python_expr_tokens: list[int] = [] # Tokens of the current python expression
        self.completed = False # Whether this row has completed generation


class InferenceConfig(Protocol):
    n_head: int
    n_kv_head: int
    n_embd: int
    n_layer: int
    sequence_len: int


class InferenceModel(Protocol):
    """The part of GPT needed to generate tokens, also implemented by test models."""

    @property
    def config(self) -> InferenceConfig: ...
    def get_device(self) -> torch.device: ...
    def forward(self, ids: Tensor, /, *, kv_cache: KVCache) -> Tensor: ...


class InferenceTokenizer(Protocol):
    def encode_special(self, text: str, /) -> int: ...
    def get_bos_token_id(self) -> int: ...
    def encode(self, text: str, /) -> list[int]: ...
    def decode(self, tokens: list[int], /) -> str: ...


class Engine:

    def __init__(self, model: InferenceModel, tokenizer: InferenceTokenizer) -> None:
        self.model: InferenceModel = model
        self.tokenizer: InferenceTokenizer = tokenizer # needed for tool use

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
        """Yield one token ID and one sampling mask per row at each decoding step.

        The two lists have length num_samples. Each mask is 1 for a sampled token
        and 0 for a token supplied by the calculator.
        """
        assert isinstance(tokens, list) and isinstance(tokens[0], int), "expecting list of ints"
        device = self.model.get_device()
        # Allocate the KV cache in the compute dtype so it matches what the forward pass emits
        dtype = COMPUTE_DTYPE
        """[Codex] Keep the sampling stream separate from parameter initialization and use the
            device that owns the logits so sampling can run there."""
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)

        # Get the special tokens we need to coordinate the tool use state machine
        get_special = self.tokenizer.encode_special
        python_start = get_special("<|python_start|>")
        python_end = get_special("<|python_end|>")
        output_start = get_special("<|output_start|>")
        output_end = get_special("<|output_end|>")
        assistant_end = get_special("<|assistant_end|>") # if sampled, ends row
        bos = self.tokenizer.get_bos_token_id() # if sampled, ends row

        """[Codex] Prefill computes every prompt position in parallel. The final distribution is
            shared by all requested completions until their first sampled IDs diverge."""
        m = self.model.config
        kv_model_kwargs = {"num_heads": m.n_kv_head, "head_dim": m.n_embd // m.n_head, "num_layers": m.n_layer}
        kv_cache_prefill = KVCache(
            batch_size=1,
            seq_len=len(tokens),
            device=device,
            dtype=dtype,
            **kv_model_kwargs,
        )
        ids: Tensor = torch.tensor([tokens], dtype=torch.long, device=device)
        logits: Tensor = self.model.forward(ids, kv_cache=kv_cache_prefill)
        logits = logits[:, -1, :].expand(num_samples, -1)  # [Codex] expand shares storage for the initial scores.

        """[Codex] Reserve room for the prompt and new tokens.
            Increasing either the generation limit or sample count increases peak cache memory
            even when the model stops early."""
        kv_length_hint = (len(tokens) + max_tokens) if max_tokens is not None else self.model.config.sequence_len
        kv_cache_decode = KVCache(
            batch_size=num_samples,
            seq_len=kv_length_hint,
            device=device,
            dtype=dtype,
            **kv_model_kwargs,
        )
        kv_cache_decode.prefill(kv_cache_prefill)
        del kv_cache_prefill # no need to keep this memory around

        # 3) Initialize states for each sample
        row_states: list[RowState] = [RowState(tokens.copy()) for _ in range(num_samples)]

        # 4) Main generation loop
        num_generated = 0
        while True:
            # Stop condition: we've reached max tokens
            if max_tokens is not None and num_generated >= max_tokens:
                break
            """[Codex] Stop when the longest row finishes.
                Completed rows still occupy batch slots while others continue, so widely varying
                completion lengths can waste computation."""
            if all(state.completed for state in row_states):
                break

            # Sample the next token for each row
            next_ids = sample_next_token(logits, rng, temperature, top_k)  # (B, 1)
            """[Codex] One device-to-host read supplies the Python control flow for all rows.
                It may synchronize the accelerator, but avoids a separate item() call for each
                sample."""
            sampled_tokens: list[int] = next_ids[:, 0].tolist()

            # Process each row: choose the next token, update state, optional tool use
            token_column: list[int] = [] # contains the next token id along each row
            token_masks: list[int] = [] # contains the mask (was it sampled (1) or forced (0)?) along each row
            for i, state in enumerate(row_states):
                """[Codex] A tool result takes precedence over sampling.
                    Mark forced tokens with zero so policy training can use them as context
                    without rewarding the model for producing them."""
                is_forced = len(state.forced_tokens) > 0 # are there tokens waiting to be forced in deque?
                token_masks.append(0 if is_forced else 1) # mask is 0 if forced, 1 if sampled
                next_token = state.forced_tokens.popleft() if is_forced else sampled_tokens[i]
                token_column.append(next_token)
                # Update the state of this row to include the next token
                state.current_tokens.append(next_token)
                # On <|assistant_end|> or <|bos|>, mark the row as completed
                if next_token == assistant_end or next_token == bos:
                    state.completed = True
                """[Codex] Collect IDs until a closing marker arrives.
                    Decode and evaluate the complete expression once, then feed the result back
                    through the same cache one token at a time."""
                if next_token == python_start:
                    state.in_python_block = True
                    state.python_expr_tokens = []
                elif next_token == python_end and state.in_python_block:
                    state.in_python_block = False
                    if state.python_expr_tokens:
                        expr = self.tokenizer.decode(state.python_expr_tokens)
                        result = use_calculator(expr)
                        if result is not None:
                            result_tokens = self.tokenizer.encode(str(result))
                            state.forced_tokens.append(output_start)
                            state.forced_tokens.extend(result_tokens)
                            state.forced_tokens.append(output_end)
                    state.python_expr_tokens = []
                elif state.in_python_block:
                    state.python_expr_tokens.append(next_token)

            # Yield the token column
            yield token_column, token_masks
            num_generated += 1

            """[Codex] A [B,1] input projects only the latest token. The cached keys and values
                supply the history that would otherwise be recomputed by GPT.generate."""
            ids = torch.tensor(token_column, dtype=torch.long, device=device).unsqueeze(1)
            logits = self.model.forward(ids, kv_cache=kv_cache_decode)[:, -1, :]  # (B, vocab_size)

    def generate_batch(
        self,
        tokens: list[int],
        num_samples: int = 1,
        *,
        max_tokens: int | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        seed: int = 42,
    ) -> tuple[list[list[int]], list[list[int]]]:
        """
        Non-streaming batch generation that just returns the final token sequences.
        Returns token sequences and matching sampling masks, one row per sample.
        Terminal tokens (assistant_end, bos) are not included in the results.
        """
        assistant_end = self.tokenizer.encode_special("<|assistant_end|>")
        bos = self.tokenizer.get_bos_token_id()
        """[Codex] Accumulate only the portion through each row's first stop marker.
            Prompt IDs have zero mask entries, and the caller can slice them off using the
            original prompt length."""
        results: list[list[int]] = [tokens.copy() for _ in range(num_samples)]
        masks: list[list[int]] = [[0] * len(tokens) for _ in range(num_samples)]
        completed = [False] * num_samples
        for token_column, token_masks in self.generate(
            tokens, num_samples, max_tokens=max_tokens, temperature=temperature, top_k=top_k, seed=seed,
        ):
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

    class GenerationSettings(TypedDict):
        max_tokens: int
        temperature: float

    kwargs: GenerationSettings = {"max_tokens": 64, "temperature": 0.0}
    # set the starting prompt
    prompt_tokens = tokenizer.encode("The chemical formula of water is", prepend=bos_token_id)
    """[Codex] Compare greedy token IDs to remove sampling noise. These timers synchronize CUDA and
        include decoding and terminal output, so they measure more than kernel time."""
    generated_tokens: list[int] = []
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
    for i in range(len(reference_ids)):
        if reference_ids[i] != generated_tokens[i]:
            print(f"Mismatch at {i}: {reference_ids[i]} != {generated_tokens[i]}")
            break
    print(f"Match: {reference_ids == generated_tokens}")
