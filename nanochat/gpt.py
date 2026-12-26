"""
GPT model (rewrite, a lot simpler)
Notable features:
- rotary embeddings (and no positional embeddings)
- QK norm
- untied weights for token embedding and lm_head
- relu^2 activation in MLP
- norm after token embedding
- no learnable params in rmsnorm
- no bias in linear layers
- Group-Query Attention (GQA) support for more efficient inference
- Flash Attention 3 integration
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast, overload

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import print0, COMPUTE_DTYPE
from nanochat.optim import MuonAdamW, ParamGroup

# Our custom Flash Attention module that automatically uses FA3 when compatible and SDPA fallback otherwise
from nanochat.flash_attention import flash_attn

if TYPE_CHECKING:
    from nanochat.engine import KVCache

"""[Codex] The trainer overrides these defaults.
    With width C and H query heads, each head works on D = C/H channels. Depth repeats the block,
    while sequence_len sets the training context and the basis for the attention windows."""
@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6 # number of query heads
    n_kv_head: int = 6 # number of key/value heads (GQA)
    n_embd: int = 768
    # Sliding window attention pattern string, tiled across layers. Final layer always L.
    # Characters: L=long (full context), S=short (quarter context)
    # Examples: "L"=all full context, "SL"=alternating, "SSL"=two short then one long
    window_pattern: str = "SSSL"


"""[Codex] Divide each vector by sqrt(mean(x**2) + epsilon).
    Reducing only the last axis keeps examples and positions independent. That axis spans C
    features in the residual stream or D in a head. No learned scale or bias is needed here."""
def norm(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.size(-1),))  # [Codex] The result keeps the input shape.

class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward.
    Replaces autocast: master weights stay fp32 for optimizer precision,
    but matmuls run in the activation dtype (typically bf16 from embeddings)."""
    # Keep nanochat's x keyword. The parent class names this parameter input.
    def forward(self, x: Tensor) -> Tensor:  # pyright: ignore[reportIncompatibleMethodOverride]
        """[Codex] A matching dtype makes to() a no-op.
            Otherwise this cast lets a lower-precision matrix multiply use the same trainable
            weight without maintaining a second persistent copy."""
        return F.linear(x, self.weight.to(dtype=x.dtype))

    if TYPE_CHECKING:
        # nn.Module.__call__ runs hooks and dispatches to forward at runtime.
        def __call__(self, x: Tensor) -> Tensor: ...


def has_ve(layer_idx: int, n_layer: int) -> bool:
    """Returns True if GPT layer should have Value Embedding (alternating, last layer always included)."""
    """[Codex] Count backward from the final block.
        Each selected layer needs a separate vocabulary-sized lookup table, so alternating layers
        trades extra token information for parameter memory."""
    return layer_idx % 2 == (n_layer - 1) % 2

def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # note: this rotates by -theta, the transpose of the textbook convention. Functionally
    # equivalent (only the relative q/k rotation matters), kept for checkpoint compatibility.
    assert x.ndim == 4  # multihead attention
    """[Codex] Pair channel i with i + D/2. The same two sine/cosine arrays broadcast over every
        batch element and head. Q and K rotate by their own positions, so their dot product
        depends on the angle difference between those positions."""
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:] # split up last dim into two halves
    y1 = x1 * cos + x2 * sin # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)

class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        """[Codex] Grouped-query attention shares one K/V head across an integer number of queries.
            Fewer K/V heads shrink the two projections and the cache in proportion to their
            count. All query heads still compute attention."""
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        """[Codex] Only a small slice of the input predicts one gate per K/V head.
            This avoids a second full-width projection just to control how much token information
            enters the values."""
        self.ve_gate_channels = 12
        self.ve_gate: Linear | None = (
            Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None
        )

    def forward(
        self,
        x: Tensor,
        ve: Tensor | None,
        cos_sin: tuple[Tensor, Tensor],
        window_size: tuple[int, int],
        kv_cache: KVCache | None,
    ) -> Tensor:
        B, T, C = x.size()

        """[Codex] Think of a weighted lookup.
            Query i asks what it needs, key j describes what may match, and value j is the
            message to read. Each projection uses the same weights at every position."""
        """[Codex] Project all heads together in one matrix multiply per role.
            The views split the last dimension into [heads, head width] without copying. No
            positions have mixed in these three lines."""
        q: Tensor = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k: Tensor = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v: Tensor = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        """[Codex] On selected layers add a second value path from the original token ID.
            Broadcasting one gate over each head's channels changes what gets read, while the Q/K
            scores in this layer stay the same."""
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            assert self.ve_gate is not None
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))  # (B, T, n_kv_head), range (0, 3)
            v = v + gate.unsqueeze(-1) * ve

        """[Codex] Give the matching vectors relative position information. Keep V in its original
            feature coordinates so values from different positions can be added directly."""
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        """[Codex] Normalize within each head.
            Scaling both vectors by 1.2 multiplies each normalized score by 1.44, sharpening the
            distribution after the backend divides by sqrt(head_dim)."""
        q, k = norm(q), norm(k) # QK norm
        q = q * 1.2  # [Codex] The key below gets the same factor.
        k = k * 1.2

        """[Codex] For each query the backend computes softmax(Q @ K.T / sqrt(D) + mask) @ V.
            The mask gives future positions zero weight and can also exclude distant history. See
            tutorials/tutorial_oa/trace.py for the expanded calculation on a four-token example."""
        if kv_cache is None:
            """[Codex] Training and uncached inference process all T queries at once.
                Full attention compares quadratically many pairs, though fused kernels can avoid
                storing the complete score table."""
            y: Tensor = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        else:
            """[Codex] At decode time only the new tokens need projections.
                Each new query can read earlier K/V vectors from this layer's cache, trading
                persistent memory for less repeated arithmetic."""
            k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache,
                k=k, v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=True,
                window_size=window_size,
            )
            """[Codex] All layers write the same positions. Moving the shared cursor after each
                layer would leave gaps and give the next layer the wrong context."""
            if self.layer_idx == kv_cache.n_layers - 1:
                kv_cache.advance(T)

        """[Codex] Restore [B,T,C] so the branch can be added to the residual stream.
            contiguous() copies only when the backend's strides require it. c_proj learns to
            combine messages across heads."""
        y = y.contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y

    if TYPE_CHECKING:
        def __call__(
            self,
            x: Tensor,
            ve: Tensor | None,
            cos_sin: tuple[Tensor, Tensor],
            window_size: tuple[int, int],
            kv_cache: KVCache | None,
        ) -> Tensor: ...


class MLP(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """[Codex] Each position now processes its own features.
            Expand C to 4C, suppress negative responses and square the positive ones, then
            compress back to C. The two large matrix multiplies cost O(B*T*C^2) and the hidden
            activation holds 4*B*T*C numbers."""
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x

    if TYPE_CHECKING:
        def __call__(self, x: Tensor) -> Tensor: ...


class Block(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(
        self,
        x: Tensor,
        ve: Tensor | None,
        cos_sin: tuple[Tensor, Tensor],
        window_size: tuple[int, int],
        kv_cache: KVCache | None,
    ) -> Tensor:
        """[Codex] Pre-normalization scales the branch input while the shortcut carries x unchanged.
            A zero branch leaves x intact. During backpropagation the addition sends the
            incoming gradient down both paths, including a direct route to the preceding
            layer."""
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        """[Codex] Normalize the updated stream so the MLP can react to information just retrieved
            by attention. Both branches return [B,T,C], allowing elementwise addition without
            extra projections."""
        x = x + self.mlp(norm(x))
        return x

    if TYPE_CHECKING:
        def __call__(
            self,
            x: Tensor,
            ve: Tensor | None,
            cos_sin: tuple[Tensor, Tensor],
            window_size: tuple[int, int],
            kv_cache: KVCache | None,
        ) -> Tensor: ...


if TYPE_CHECKING:
    # ModuleDict registers these entries as attributes. Describe their specific types
    # so model.transformer.h[i] exposes the attention and MLP of a Block.
    class _BlockList(nn.ModuleList):
        def __iter__(self) -> Iterator[Block]: ...

        @overload
        def __getitem__(self, idx: slice) -> nn.ModuleList: ...
        @overload
        def __getitem__(self, idx: int) -> Block: ...
        def __getitem__(self, idx: slice | int) -> nn.ModuleList | Block: ...

    class _Transformer(nn.ModuleDict):
        wte: nn.Embedding
        h: _BlockList


class GPT(nn.Module):
    cos: Tensor
    sin: Tensor

    def __init__(self, config: GPTConfig, pad_vocab_size_to: int = 64) -> None:
        """
        NOTE a major footgun: this __init__ function runs in meta device context (!!)
        Therefore, any calculations inside here are shapes and dtypes only, no actual data.
        => We actually initialize all data (parameters, buffers, etc.) in init_weights() instead.
        """
        super().__init__()
        self.config: GPTConfig = config
        # Compute per-layer window sizes for sliding window attention
        # window_size is (left, right) tuple: (-1, 0) for full context, (N, 0) for sliding window
        self.window_sizes: list[tuple[int, int]] = self._compute_window_sizes(config)
        # Pad vocab for efficiency (DDP, tensor cores). This is just an optimization - outputs are cropped in forward().
        # https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} for efficiency")
        """[Codex] Register the lookup table and every block as child modules.
            This lets PyTorch discover their parameters for optimization, device moves and
            checkpointing. Each layer has its own weights."""
        self.transformer = cast("_Transformer", nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),                                 # Embedding table: each token ID maps to a learned vector. The name(Weight/Word Token Embedding) also comes from familiar GPT implementations, such as GPT-2’s transformer.wte.
            "h": nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layer)]), # hidden/layer stack, Block: one Transformer layer
        }))
        """[Codex] The output vocabulary projection has independent weights.
            The input table reads one row per ID, while the output layer scores every vocabulary
            row for each position."""
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False) #  language-model head: the final projection that turns each hidden-state vector into logits for every token in the vocabulary
        """[Codex] Learn two scalars per layer. One rescales the current stream and one reintroduces
            the starting features. Their separate parameter groups receive different update
            rates. The values below are placeholders until init_weights runs."""
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))   # fake init, real init in init_weights()
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))     # fake init, real init in init_weights()
        # Smear: mix previous token's embedding into current token (cheap bigram-like info)
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        # Backout: subtract cached mid-layer residual before final norm to remove low-level features
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        """[Codex] A selected layer stores one vector per vocabulary entry, with exactly enough
            channels to reshape into its K/V heads. Increasing the vocabulary grows each of
            these tables."""
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded_vocab_size, kv_dim) for i in range(config.n_layer) if has_ve(i, config.n_layer)})
        """[Codex] Compute the rotation tables once and reuse slices in all blocks.
            Extra positions allow decoding beyond the training length without recalculating
            trigonometric functions at each step. This table alone does not extend a layer's
            attention window."""
        self.rotary_seq_len = config.sequence_len * 10 # 10X over-compute should be enough, TODO make nicer?
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False) # persistent=False means it's not saved to the checkpoint
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self) -> None:
        """
        Initialize the full model in this one function for maximum clarity.

        wte (embedding):     normal, std=1.0
        lm_head:             normal, std=0.001
        for each block:
            attn.c_q:        uniform, std=1/sqrt(n_embd)
            attn.c_k:        uniform, std=1/sqrt(n_embd)
            attn.c_v:        uniform, std=1/sqrt(n_embd)
            attn.c_proj:     zeros
            mlp.c_fc:        uniform, std=1/sqrt(n_embd)
            mlp.c_proj:      zeros
        """

        """[Codex] Two numbers differ from the summary above. The embedding standard deviation
            is 0.8 and the MLP input uses 0.4 times the attention initialization scale.
            Small output weights make the initial next-token distribution close to uniform."""
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Transformer blocks: uniform init with bound = sqrt(3) * std (same standard deviation as normal)
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5 # sqrt(3) multiplier makes sure Uniform achieves the same std as Normal
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s) # weights use Uniform to avoid outliers
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            """[Codex] Starting both output projections at zero makes the two residual updates
                vanish initially. The projections themselves can learn on the first backward
                pass. Gradients to the earlier branch weights must pass through those zero
                matrices first."""
            torch.nn.init.zeros_(block.attn.c_proj.weight) # projections are zero
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)  # 0.4x init scale for c_fc
            torch.nn.init.zeros_(block.mlp.c_proj.weight)

        """[Codex] Initialize a linear ramp from 1.15 to 1.05 over the blocks. With only one
            block, max keeps the denominator nonzero and the first coefficient stays 1.15."""
        n_layer = self.config.n_layer
        for i in range(n_layer):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
        # [Codex] A second ramp gives earlier blocks more of the starting token features.
        for i in range(n_layer):
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))

        """[Codex] Start with no previous-token contribution and subtract a fraction of the saved
            stream. Explicit writes matter because to_empty allocated storage without
            initializing its contents."""
        torch.nn.init.zeros_(self.smear_lambda)
        torch.nn.init.constant_(self.backout_lambda, 0.2)
        torch.nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)

        # Value embeddings (init like c_v: uniform with same std)
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(cast(nn.Embedding, ve).weight, -s, s)

        # Gate weights init with small positive values so gates start slightly above neutral
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)

        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin

        # Cast embeddings to COMPUTE_DTYPE: optimizer can tolerate reduced-precision
        # embeddings and it saves memory. Exception: fp16 requires fp32 embeddings
        # because GradScaler cannot unscale fp16 gradients.
        if COMPUTE_DTYPE != torch.float16:
            self.transformer.wte.to(dtype=COMPUTE_DTYPE)
            for ve in self.value_embeds.values():
                ve.to(dtype=COMPUTE_DTYPE)

    def _precompute_rotary_embeddings(
        self,
        seq_len: int,
        head_dim: int,
        base: float = 100000,
        device: torch.device | None = None,
    ) -> tuple[Tensor, Tensor]:
        # TODO: bump base theta more? e.g. 100K is more common more recently   [me] the default value of the base parameter is already 100000, the TODO is obsolete
        # autodetect the device from model embeddings
        if device is None:
            device = self.transformer.wte.weight.device
        """[Codex] Each pair of channels rotates at a different frequency.
            Form the full position-by-frequency grid with one outer product and reuse it across
            heads instead of looping over individual tokens."""
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        # stride the time steps
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        # calculate the rotation frequencies at each (time, channel) pair
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.to(COMPUTE_DTYPE), sin.to(COMPUTE_DTYPE)
        cos, sin = cos[None, :, None, :], sin[None, :, None, :] # add batch and head dims for later broadcasting
        return cos, sin

    def _compute_window_sizes(self, config: GPTConfig) -> list[tuple[int, int]]:
        """
        Compute per-layer window sizes for sliding window attention.

        Returns list of (left, right) tuples for FA3's window_size parameter:
        - left: how many tokens before current position to attend to (-1 = unlimited)
        - right: how many tokens after current position to attend to (0 for causal)

        Pattern string is tiled across layers. Final layer always gets L (full context).
        Characters: L=long (full context), S=short (quarter context)
        """
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern), f"Invalid window_pattern: {pattern}. Use only S and L."
        """[Codex] A short window limits earlier keys for each query.
            Kernels that can skip out-of-window work benefit most. A dense masked implementation
            may still compute the entire square of scores."""
        long_window = config.sequence_len
        short_window = -(-long_window // 4 // 128) * 128  # [Codex] Round a quarter context up to a 128-token multiple (2048 gives 512).
        char_to_window = {
            "L": (long_window, 0),
            "S": (short_window, 0),
        }
        # Tile pattern across layers
        window_sizes: list[tuple[int, int]] = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        # Final layer always gets full context
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def get_device(self) -> torch.device:
        return self.transformer.wte.weight.device

    def estimate_flops(self) -> int:
        """
        Return the estimated FLOPs per token for the model (forward + backward).
        Each matmul weight parameter contributes 2 FLOPs (multiply *, accumulate +) in forward, and 2X that in backward => 2+4=6.
        Cleanest explanation of this: https://medium.com/@dzmitrybahdanau/the-flops-calculus-of-language-model-training-3b19c1f025e4
        On top of that, 12 * h * q * effective_seq_len accounts for key @ query matmul flops inside attention.
        With sliding windows, effective_seq_len varies per layer (capped by window size).
        Ref: https://arxiv.org/abs/2204.02311 (PaLM paper).
        This is ~1% off from the exact formulas of Chinchilla paper, the difference is:
        - Chinchilla counts the embedding layer as flops (? weird, it's just a lookup => we ignore)
        - Chinchilla counts exp/sum/divide in attention softmax as flops (a little sus and very tiny => we ignore)
        """
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        # Sum attention FLOPs per layer, accounting for sliding window
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]  # (left, right) tuple, we use left
            """[Codex] This counts arithmetic, not elapsed time.
                Memory traffic, kernel launches and synchronization can dominate small models
                even when their estimated FLOP counts are low."""
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        num_flops_per_token = 6 * self.num_matmul_params() + attn_flops
        return num_flops_per_token

    def num_matmul_params(self) -> int:
        """
        The number of parameters that participate in matmuls with the token stream,
        i.e. contribute 2 FLOPs/param to the forward pass. Counted structurally: every
        matmul in this model goes through the Linear class, while non-matmul params
        (embeddings = lookups, per-layer scalars) are nn.Embedding or raw Parameters.
        """
        matmul_params = sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear))
        return matmul_params

    def estimate_decode_flops(self, context_len: int) -> int:
        """
        Forward FLOPs to decode one token at a given context length during inference:
        2 FLOPs per matmul param, plus attention over min(context, window) per layer.
        """
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        """[Codex] A cached decode step compares one new query per head with the visible prefix.
            Each pair contributes a dot product and a weighted value accumulation, about four
            operations per channel."""
        attn_flops = sum(4 * h * q * min(context_len, window) for window, _ in self.window_sizes)
        decode_flops = 2 * self.num_matmul_params() + attn_flops
        return decode_flops

    def estimate_prefill_flops(self, num_tokens: int) -> int:
        """Forward FLOPs to prefill a prompt: causal, so token t attends to min(t, window)."""
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = 0
        """[Codex] Early prompt positions see only a short prefix.
            Sum 1 + ... + w for this ramp and then charge w positions per remaining query. These
            are useful causal pairs, independent of backend padding."""
        for window, _ in self.window_sizes:
            w = min(window, num_tokens)
            attended_tokens = w * (w + 1) // 2 + (num_tokens - w) * w # ramp up to w, then flat
            attn_flops += 4 * h * q * attended_tokens
        prefill_flops = 2 * self.num_matmul_params() * num_tokens + attn_flops
        return prefill_flops

    def kv_bytes_per_token(self) -> int:
        """Bytes to *store* one token of KV cache during inference, per row (all layers)."""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize # the KV cache is kept in the compute dtype
        """[Codex] Store one key and one value per K/V head in every layer.
            Multiply by batch size and allocated capacity to estimate the two cache buffers,
            excluding metadata and the previous embedding."""
        return self.config.n_layer * 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes

    def kv_read_bytes(self, context_len: int) -> int:
        """Bytes of KV cache *read* by one decode step at a given context length, per row.
        Sliding window layers only attend to (and read) the last `window` tokens."""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize
        total = 0
        """[Codex] Storage reserves the full capacity.
            The amount a decode step needs to read depends on the visible context in each layer
            and can be smaller for a short window."""
        for window, _ in self.window_sizes:
            total += 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes * min(context_len, window)
        return total

    def num_scaling_params(self) -> dict[str, int]:
        """
        Return detailed parameter counts for scaling law analysis.
        Different papers use different conventions:
        - Kaplan et al. excluded embedding parameters
        - Chinchilla included all parameters
        Ref: https://arxiv.org/abs/2203.15556 (Chinchilla paper)
        Ref: https://arxiv.org/abs/2001.08361 (Kaplan et al. original scaling laws paper)

        Returns a dict with counts for each parameter group, so downstream analysis
        can experiment with which combination gives the cleanest scaling laws.
        """
        # Count each group separately (mirrors the grouping in setup_optimizers)
        """[Codex] Separate lookup tables from dense projections so a scaling study can compare
            model storage with the number of weights used in matrix multiplies per token."""
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self.transformer.h.parameters())
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel() + self.smear_gate.weight.numel() + self.smear_lambda.numel() + self.backout_lambda.numel()
        total = wte + value_embeds + lm_head + transformer_matrices + scalars
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            'wte': wte,
            'value_embeds': value_embeds,
            'lm_head': lm_head,
            'transformer_matrices': transformer_matrices,
            'scalars': scalars,
            'total': total,
        }

    def setup_optimizer(
        self,
        unembedding_lr: float = 0.004,
        embedding_lr: float = 0.2,
        matrix_lr: float = 0.02,
        weight_decay: float = 0.0,
        scalar_lr: float = 0.5,
    ) -> MuonAdamW:
        model_dim = self.config.n_embd

        """[Codex] Group by the role a parameter plays.
            Block matrices use Muon. The lookup tables, output head and small stream controls get
            AdamW with separate rates and decay settings."""
        matrix_params = list(self.transformer.h.parameters())
        value_embeds_params = list(self.value_embeds.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]
        assert len(list(self.parameters())) == len(matrix_params) + len(embedding_params) + len(lm_head_params) + len(value_embeds_params) + len(resid_params) + len(x0_params) + len(smear_params)

        # Scale the LR for the AdamW parameters by ∝1/√dmodel (tuned for 768 dim model)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the LR for the AdamW parameters ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")

        # Build param_groups with all required fields explicit
        param_groups: list[ParamGroup] = [
            # AdamW groups (embeddings, lm_head, scalars)
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
            dict(kind='adamw', params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale * 0.5, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
            dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),  # higher beta1 for x0
            dict(kind='adamw', params=smear_params, lr=0.2, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        """[Codex] Stack only equal-shaped matrices.
            This lets Muon process several layers with batched matrix products, trading temporary
            stack space for fewer individual kernel launches."""
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=weight_decay,
            ))

        optimizer = MuonAdamW(param_groups)
        """[Codex] Keep the baseline so a schedule can rescale it each step without compounding the
            previous multiplier."""
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        kv_cache: KVCache | None = None,
        loss_reduction: Literal["mean", "sum", "none"] = 'mean',
    ) -> Tensor: # [me] Not called via the special method in PyTorch, defines the "forward pass" of the model.
        """[Codex] idx holds integer token IDs. With targets this computes the training objective.
            Without them it returns vocabulary scores for every supplied position. T counts
            new inputs, which can be just one token when a cache supplies the prefix."""
        # idx, targets: [batch, time]. Logits: [batch, time, vocabulary].
        # The loss is scalar, or [batch * time] when loss_reduction="none".
        B, T = idx.size()

        # Grab the rotary embeddings for the current sequence length (they are of shape (1, seq_len, 1, head_dim/2))
        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == COMPUTE_DTYPE, f"Rotary embeddings must be in {COMPUTE_DTYPE}, got {self.cos.dtype}"
        """[Codex] A single new token after a length-N prefix must rotate at position N.
            Slicing these buffers supplies the same absolute positions that a full forward pass
            would use."""
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin: tuple[Tensor, Tensor] = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T] # truncate cache to current sequence length

        """[Codex] Gather [B,T,C] features by row index.
            This avoids constructing a [B,T,vocab] one-hot input. Repeated IDs share a row and
            their gradient contributions add during backpropagation. [me] transformer.wte is not trained separately—it is trained jointly with the rest of the model via backpropagation and the optimizer in the training loops."""
        x: Tensor = self.transformer.wte(idx) # embed current token, [me] wte is resolved to "wte" in the transformer module dict, Embedding.forward is called
        x = x.to(COMPUTE_DTYPE) # ensure activations are in compute dtype (no-op usually, but active for fp16 code path)
        x = norm(x)

        """[Codex] Give each position a gated shortcut to its immediate predecessor.
            Adjacent slices align t with t-1, so the first position stays untouched. This costs
            linear work in sequence length."""
        if kv_cache is None:
            # Training / naive generate: full sequence available, use fast slice
            assert T > 1, "Training forward pass should have T > 1"
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            """[Codex] Save the last vector before mixing.
                The next one-token call can then recover the same neighbor contribution without
                reading the whole prompt or recursively mixing older tokens."""
            x_pre_smear = kv_cache.prev_embedding
            kv_cache.prev_embedding = x[:, -1:, :]
            if T > 1:
                # Prefill: apply smear to positions 1+, same as training
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
            elif x_pre_smear is not None:
                # Decode: single token, use cached prev embedding
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
                x = x + gate * x_pre_smear

        """[Codex] Keep references to the starting features and one intermediate result.
            Rebinding x in the loop leaves these tensors available without copying a snapshot of
            every layer."""
        x0 = x  # save initial normalized embedding for x0 residual
        n_layer = self.config.n_layer
        backout_layer = n_layer // 2  # cache at halfway point
        x_backout: Tensor | None = None
        for i, block in enumerate(self.transformer.h):
            """[Codex] The scalar blend broadcasts across every example, token and channel.
                Selected blocks also gather their value embeddings by ID before performing
                attention and the MLP."""
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve: Tensor | None = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache)
            if i == backout_layer:
                x_backout = x
        """[Codex] Subtract a learned fraction of the saved features, then restore the scale for the
            vocabulary projection. For two layers the saved index is 1, so it is already the
            last block."""
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = norm(x)

        """[Codex] A [B,T,V] float32 result alone occupies 4*B*T*V bytes.
            At large vocabularies this can exceed the storage for a block's activations. Drop
            padded columns before scoring targets."""
        softcap = 15 # smoothly cap the logits to the range [-softcap, softcap]
        logits: Tensor = self.lm_head(x) # (B, T, padded_vocab_size) <- very big tensor, large amount of memory
        logits = logits[..., :self.config.vocab_size] # slice to remove padding
        logits = logits.float() # switch to fp32 for logit softcap and loss computation
        logits = softcap * torch.tanh(logits / softcap)  # [Codex] Near zero tanh is nearly linear. Large scores approach the cap smoothly.

        if targets is not None:
            """[Codex] Flatten batch and time in matching order.
                Cross-entropy applies log-softmax to each vocabulary row and charges the negative
                log probability of its shifted target. Ignored targets (-1) contribute no loss.
                Reduction 'none' retains each position for evaluation."""
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
            return loss
        else:
            # inference: just return the logits directly
            return logits

    if TYPE_CHECKING:
        # model(idx) enters PyTorch's __call__, which runs hooks and calls forward.
        # This declaration gives editors the same signature without replacing those hooks.
        def __call__(
            self,
            idx: Tensor,
            targets: Tensor | None = None,
            kv_cache: KVCache | None = None,
            loss_reduction: Literal["mean", "sum", "none"] = 'mean',
        ) -> Tensor: ...

    @torch.inference_mode()
    def generate(
        self,
        tokens: list[int],
        max_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        seed: int = 42,
    ) -> Iterator[int]:
        """
        Naive autoregressive streaming inference.
        To make it super simple, let's assume:
        - batch size is 1
        - ids and the yielded tokens are simple Python lists and ints
        """
        assert isinstance(tokens, list)
        device = self.get_device()
        rng: torch.Generator | None = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids: Tensor = torch.tensor([tokens], dtype=torch.long, device=device) # add batch dim
        """[Codex] This simple reference recomputes the entire growing sequence on every iteration.
            Only the last row predicts a new token. Engine.generate caches earlier work for
            repeated decoding."""
        for _ in range(max_tokens):
            logits = self.forward(ids) # (B, T, vocab_size)
            logits = logits[:, -1, :] # (B, vocab_size)
            if top_k is not None and top_k > 0:
                """[Codex] Keep scores at least as large as the kth highest.
                    Assigning -infinity to the others makes their probability zero, but this
                    version still processes a full vocabulary row."""
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            if temperature > 0:
                """[Codex] Dividing by a smaller positive temperature increases probability
                    differences. Zero uses argmax below, avoiding both division by zero and a
                    random draw."""
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            """[Codex] Concatenation copies the growing ID tensor. Reading the result with item()
                can also synchronize the accelerator before Python yields each token."""
            ids = torch.cat((ids, next_ids), dim=1)
            token = int(next_ids.item())
            yield token
