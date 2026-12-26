# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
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

# [AI] =====================================================================================================
# [AI] READER'S GUIDE (nanochat/gpt.py)
# [AI] This file defines a decoder-only Transformer language model (a "GPT"): given a sequence of token ids,
# [AI] it predicts, at EVERY position, a probability distribution over the NEXT token.
#[AI] 
# [AI] Data flow of GPT.forward():
# [AI]   token ids (B, T) --embedding lookup--> (B, T, C) --norm--> [smear] -->
# [AI]   N x Block { x = x + Attention(norm(x));  x = x + MLP(norm(x)) } --> norm --> lm_head --> logits (B, T, V)
#[AI] 
# [AI] Notation used in shape comments throughout this file:
# [AI]   B = batch size, T = sequence length (tokens), C = n_embd (model width),
# [AI]   H = number of query heads, H_kv = number of key/value heads, D = head_dim = C / H, V = vocab size.
# [AI] "Residual stream" = the running tensor x of shape (B, T, C) that every sub-layer reads from and ADDS to.
# [AI] =====================================================================================================
from collections.abc import Iterator
from functools import partial
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from nanochat.common import get_dist_info, print0, COMPUTE_DTYPE
from nanochat.optim import MuonAdamW

# Our custom Flash Attention module that automatically uses FA3 when compatible and SDPA fallback otherwise
from nanochat.flash_attention import flash_attn

# [AI] Needed only for type annotations. TYPE_CHECKING is False when the code runs, so this import never happens
# [AI] at runtime; a normal import would be circular (engine.py imports checkpoint_manager.py, which imports this
# [AI] file). That is also why the annotations below put the name in quotes: "KVCache | None".
if TYPE_CHECKING:
    from nanochat.engine import KVCache

# [AI] A dataclass is just a typed bag of hyper-parameters; it holds no tensors and does no computation.
@dataclass
class GPTConfig:
    # [AI] Maximum context length (tokens). Attention cost grows ~O(T^2) in compute with this value.
    sequence_len: int = 2048
    # [AI] Number of distinct tokens the tokenizer can produce (32768 = 2^15).
    vocab_size: int = 32768
    # [AI] Depth: number of stacked Transformer Blocks.
    n_layer: int = 12
    # [AI] Attention runs H independent "heads" in parallel, each working on a D = n_embd / n_head slice.
    n_head: int = 6 # number of query heads
    # [AI] Grouped-Query Attention (GQA): every group of n_head / n_kv_head query heads SHARES one key/value head.
    # [AI] n_kv_head == n_head is ordinary multi-head attention; smaller values shrink the K/V projections and,
    # [AI] more importantly, the KV cache used at inference time (less memory to store and to read per token).
    n_kv_head: int = 6 # number of key/value heads (GQA)
    # [AI] Model width C: the size of the residual stream and of every token's hidden vector.
    n_embd: int = 768
    # Sliding window attention pattern string, tiled across layers. Final layer always L.
    # Characters: L=long (full context), S=short (quarter context)
    # Examples: "L"=all full context, "SL"=alternating, "SSL"=two short then one long
    # [AI] Sliding-window attention: "S" layers only attend to nearby tokens, which cuts attention compute/memory
    # [AI] in those layers; the occasional "L" layer still sees the whole context so information can flow far.
    window_pattern: str = "SSSL"


# [AI] RMSNorm: y = x / sqrt(mean(x^2) + eps), computed over the last dim (C). Unlike LayerNorm it does not
# [AI] subtract the mean, and here it has NO learnable scale/bias (hence a free function, not a Module).
# [AI] It keeps activations at a consistent scale (RMS ~ 1) which stabilises training of deep networks.
def norm(x: Tensor) -> Tensor:
    # [AI] Shape-preserving: (..., C) -> (..., C). The normalized-shape tuple says "normalize over the last dim
    # [AI] only".
    return F.rms_norm(x, (x.size(-1),)) # note that this will run in bf16, seems ok

# [AI] Mixed precision WITHOUT torch.autocast: the stored ("master") weights stay fp32 so optimizer updates are
# [AI] precise, while each forward casts the weight to the activation dtype (e.g. bf16) so the matmul runs on
# [AI] fast low-precision tensor cores and moves half the bytes. The cast is differentiable, so gradients flow
# [AI] back to the fp32 master weight. (.to() is a no-op if dtypes already match.)
class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward.
    Replaces autocast: master weights stay fp32 for optimizer precision,
    but matmuls run in the activation dtype (typically bf16 from embeddings)."""
    def forward(self, x: Tensor) -> Tensor:
        # [AI] F.linear computes x @ W^T (there is no bias in this model): (..., in) -> (..., out).
        return F.linear(x, self.weight.to(dtype=x.dtype))


# [AI] Value Embeddings (see ResFormer / "value residual"): selected layers get an extra per-token embedding
# [AI] that is mixed into their attention VALUES. This predicate picks every other layer, and (because the
# [AI] parity is tied to the last layer's index) always includes the final layer.
# [AI] E.g. n_layer=12 -> layers 1, 3, 5, 7, 9, 11.
def has_ve(layer_idx: int, n_layer: int) -> bool:
    """Returns True if GPT layer should have Value Embedding (alternating, last layer always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2

# [AI] Rotary Position Embedding (RoPE). Attention by itself is order-blind, so we must inject position info.
# [AI] Instead of ADDING a position vector to the input, RoPE ROTATES each query/key vector by an angle that
# [AI] grows with its position t. Since the score q.k only depends on the DIFFERENCE of the two rotation angles,
# [AI] attention naturally sees RELATIVE distance (t_q - t_k). No learned parameters, applied to q and k only.
def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # note: this rotates by -theta, the transpose of the textbook convention. Functionally
    # equivalent (only the relative q/k rotation matters), kept for checkpoint compatibility.
    assert x.ndim == 4  # multihead attention
    # [AI] x: (B, T, H, D). cos/sin: (1, T, 1, D/2), broadcast over batch and heads. Channels are paired up as
    # [AI] (i, i + D/2) -- "split-half" pairing -- and each pair is treated as one 2-D vector to rotate.
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:] # split up last dim into two halves
    # [AI] Standard 2-D rotation of (x1, x2) by an angle (see the sign note at the top of this function). Pure
    # [AI] elementwise math (no matmul): memory-bound, and a good candidate for kernel fusion in torch.compile.
    y1 = x1 * cos + x2 * sin # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    # [AI] Re-join the two halves along the last dim -> (B, T, H, D), same shape as the input.
    return torch.cat([y1, y2], 3)

# [AI] Causal self-attention: each token builds a new vector as a weighted average of the VALUE vectors of
# [AI] tokens it may look at (itself and earlier ones only -- "causal", so the model can't peek at the future).
# [AI] The weights are softmax(Q K^T / sqrt(D)): a query vector asks "who is relevant?" and key vectors answer.
# [AI] Multi-head: C is split into H independent heads of size D so that different heads can learn different
# [AI] relations (e.g. syntax vs. copying). Q, K, V are linear projections of the layer input.
class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        # [AI] D: width of one head. H * D == C.
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        # [AI] Projections (no bias). c_q: C -> H*D. c_k / c_v: C -> H_kv*D (narrower when using GQA).
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        # [AI] Output projection: mixes the concatenated head outputs back into the residual-stream width C.
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        # [AI] The value-embedding gate is a tiny linear map (12 channels -> one scalar per KV head) that looks
        # [AI] at only the first 12 channels of the input; layers without a value embedding have no gate (None).
        self.ve_gate_channels = 12
        self.ve_gate = Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(
        self,
        x: Tensor,                      # [AI] (B, T, C)
        ve: Tensor | None,              # [AI] (B, T, H_kv*D), None on layers without a value embedding
        cos_sin: tuple[Tensor, Tensor], # [AI] (cos, sin), each (1, T, 1, D/2)
        window_size: tuple[int, int],   # [AI] (left, right) tokens this layer may attend to
        kv_cache: "KVCache | None",     # [AI] None when training, a KVCache when the Engine generates
    ) -> Tensor:                        # [AI] (B, T, C), same shape as x
        # [AI] x is the already-normalized residual stream (B, T, C) handed in by Block.forward.
        B, T, C = x.size()

        # Project the input to get queries, keys, and values
        # Shape: (B, T, H, D) - FA3's native layout, no transpose needed!
        # [AI] c_q(x): (B, T, C) -> (B, T, H*D); .view splits the last dim into H heads of size D (no data copy).
        # [AI] k and v are analogous but with H_kv heads.
        q: Tensor = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k: Tensor = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v: Tensor = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None:
            # [AI] ve: per-token value embedding looked up in GPT.forward, (B, T, H_kv*D) -> (B, T, H_kv, D).
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            # [AI] The gate sees the first 12 channels of x -> one scalar per KV head: (B, T, H_kv). sigmoid is
            # [AI] in (0, 1), so 3*sigmoid is in (0, 3); when the pre-activation is ~0 the gate is ~1.5.
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))  # (B, T, n_kv_head), range (0, 3)
            # [AI] unsqueeze(-1): (B, T, H_kv) -> (B, T, H_kv, 1), broadcast over D. Net effect: v += gate *
            # [AI] value_embedding, an input-dependent, per-head "residual" on the values.
            v = v + gate.unsqueeze(-1) * ve

        # Apply Rotary Embeddings to queries and keys to get relative positional encoding
        # [AI] RoPE is applied only to q and k (position should influence who attends to whom, not the content that
        # [AI] gets copied through v). Shapes unchanged: q (B, T, H, D), k (B, T, H_kv, D).
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        # [AI] QK-norm: rescale every head's q and k vector to unit RMS (normalizing over D). This bounds the
        # [AI] size of the attention logits q.k, which helps avoid softmax saturation / training instabilities.
        q, k = norm(q), norm(k) # QK norm
        # [AI] Net factor 1.2 * 1.2 = 1.44 on q.k, on top of the kernel's usual 1/sqrt(D) softmax scaling.
        # [AI] Because QK-norm made the logits fairly small, this makes the attention distribution somewhat
        # [AI] sharper (empirical constant).
        q = q * 1.2  # sharper attention (split scale between Q and K), TODO think through better
        k = k * 1.2

        # Flash Attention (FA3 or SDPA fallback)
        # window_size is (left, right) tuple: (N, 0) for causal, (-1, 0) for full context
        # [AI] Two modes: training/plain forward (full sequence at once) vs. cached incremental inference.
        if kv_cache is None:
            # Training: causal attention with optional sliding window
            # [AI] Fused attention kernel: computes softmax(q k^T / sqrt(D)) v in tiles with an "online softmax",
            # [AI] so the (T x T) score matrix is never written to GPU main memory: extra memory is O(T) instead
            # [AI] of O(T^2) and there is far less memory traffic. causal=True hides future tokens;
            # [AI] window_size=(left, 0) additionally hides tokens more than `left` positions back. GQA (H >
            # [AI] H_kv) is handled inside the kernel. q: (B, T, H, D), k/v: (B, T, H_kv, D) -> y: (B, T, H, D).
            y: Tensor = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        else:
            # Inference: use flash_attn_with_kvcache which handles cache management
            # [AI] KV cache: when generating, the K and V of already-processed tokens never change, so they are
            # [AI] stored and reused instead of recomputed each step. Per-layer cache shape: (B, T_max, H_kv, D).
            k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
            # [AI] Here q/k/v contain only the T NEW tokens (T = prompt length at prefill, 1 per decode step).
            # [AI] The kernel writes the new k, v into the cache at position cache_seqlens (in place) and attends
            # [AI] over cache + new. So each decode step costs O(context) instead of re-running the whole prefix.
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache,
                k=k, v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=True,
                window_size=window_size,
            )
            # [AI] Every layer reads the same cache position, so the shared counter may only be advanced once the
            # [AI] LAST layer has finished using the old value.
            # Advance position after last layer processes
            if self.layer_idx == kv_cache.n_layers - 1:
                kv_cache.advance(T)

        # Re-assemble the heads and project back to residual stream
        # [AI] Concatenate heads: (B, T, H, D) -> (B, T, H*D = C). .view() needs a contiguous layout; the SDPA
        # [AI] fallback returns a transposed (non-contiguous) tensor, so .contiguous() may copy there (cheap
        # [AI] no-op if already dense).
        y = y.contiguous().view(B, T, -1)
        # [AI] Mix information across heads; the result is ADDED to the residual stream by Block.forward.
        y = self.c_proj(y)
        return y


# [AI] Position-wise feed-forward network: applied independently to every token (no mixing across positions;
# [AI] attention does that). It expands to 4*C, applies a nonlinearity, and projects back. Most of a block's
# [AI] parameters/FLOPs live here (8*C^2 weights vs 4*C^2 for attention when H_kv == H).
class MLP(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        # [AI] Expand: (B, T, C) -> (B, T, 4C).
        x = self.c_fc(x)
        # [AI] ReLU^2 activation: max(0, x)^2. Sparse like ReLU (zero for negatives) but smoother at 0 and
        # [AI] reportedly works better than GELU in small LMs (from modded-nanogpt). Elementwise, so
        # [AI] torch.compile can fuse it.
        x = F.relu(x).square()
        # [AI] Contract back: (B, T, 4C) -> (B, T, C).
        x = self.c_proj(x)
        return x


# [AI] One Transformer layer = attention sub-layer + MLP sub-layer, each wrapped in a residual connection with
# [AI] "pre-norm": normalize the INPUT of the sub-layer but leave the residual path itself untouched. The
# [AI] identity path `x + f(x)` gives gradients a direct route through many layers, which makes deep nets
# [AI] trainable.
class Block(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x: Tensor, ve: Tensor | None, cos_sin: tuple[Tensor, Tensor], window_size: tuple[int, int], kv_cache: "KVCache | None") -> Tensor:
        # [AI] Attention sub-layer: tokens exchange information. Output (B, T, C) is added to the residual stream.
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        # [AI] MLP sub-layer: per-token processing, again added back to the residual stream.
        x = x + self.mlp(norm(x))
        return x


# [AI] The full model: embeddings -> N Blocks -> final norm -> lm_head (logits over the vocabulary).
# [AI] Besides the standard GPT recipe it includes a few extras (per-layer scalars, smear, backout, value
# [AI] embeddings) -- see the comments at their definitions below.
class GPT(nn.Module):
    def __init__(self, config: GPTConfig, pad_vocab_size_to: int = 64) -> None:
        """
        NOTE a major footgun: this __init__ function runs in meta device context (!!)
        Therefore, any calculations inside here are shapes and dtypes only, no actual data.
        => We actually initialize all data (parameters, buffers, etc.) in init_weights() instead.
        """
        super().__init__()
        # [AI] Why the meta-device footgun exists: building a huge model on the "meta" device allocates no memory
        # [AI] (only shapes/dtypes are tracked). The caller then does model.to_empty(device=...) to allocate real
        # [AI] (garbage) storage on the target device and calls init_weights() to fill it with proper values.
        self.config = config
        # Compute per-layer window sizes for sliding window attention
        # window_size is (left, right) tuple: (-1, 0) for full context, (N, 0) for sliding window
        self.window_sizes = self._compute_window_sizes(config)
        # Pad vocab for efficiency (DDP, tensor cores). This is just an optimization - outputs are cropped in forward().
        # https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings
        # [AI] Ceil-to-multiple: ceil(V / 64) * 64. The extra embedding rows are never real tokens; their logits
        # [AI] are sliced off in forward(). Aligned matrix dimensions run better on GPU tensor cores.
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} for efficiency")
        # [AI] wte ("word token embedding"): a (V_pad, C) lookup table mapping token id -> vector (a row gather,
        # [AI] no matmul). h: the stack of n_layer Blocks.
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layer)]),
        })
        # [AI] lm_head ("unembedding"): C -> V_pad logits, one score per vocabulary token. Its weights are UNTIED
        # [AI] from wte (GPT-2 shared them): costs V*C extra parameters but lets input and output representations
        # [AI] differ and lets the optimizer treat them with different learning rates.
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)
        # Per-layer learnable scalars (inspired by modded-nanogpt)
        # resid_lambdas: scales the residual stream at each layer (init 1.0 = neutral)
        # x0_lambdas: blends initial embedding back in at each layer (init 0.0 = disabled)
        # Separate parameters so they can have different optimizer treatment
        # [AI] These generalise the plain residual `x + f(x)`: before block i the model computes
        # [AI]   x_in = resid_lambdas[i] * x + x0_lambdas[i] * x0     (x0 = the original embedding, see forward()).
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))   # fake init, real init in init_weights()
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))     # fake init, real init in init_weights()
        # Smear: mix previous token's embedding into current token (cheap bigram-like info)
        # [AI] Smear: the gate reads the first 24 channels of each token and outputs one scalar; smear_lambda
        # [AI] (init 0) scales it, so the smear contribution starts switched off and is learned.
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        # Backout: subtract cached mid-layer residual before final norm to remove low-level features
        # [AI] A learned scalar (init 0.2) controlling how much of the mid-depth residual stream is subtracted at
        # [AI] the end.
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        # Value embeddings (ResFormer-style): alternating layers, last layer always included
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        # [AI] One extra (V_pad, kv_dim) embedding table per VE layer (keys are strings: ModuleDict requires str
        # [AI] keys). Adds many parameters but only a table lookup per token (no matmul FLOPs), which is why they
        # [AI] are not counted in num_matmul_params().
        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded_vocab_size, kv_dim) for i in range(config.n_layer) if has_ve(i, config.n_layer)})
        # To support meta device initialization, we init the rotary embeddings here, but it's just "fake" meta tensors only.
        # As for rotary_seq_len, these rotary embeddings are pretty small/cheap in memory,
        # so let's just over-compute them by 10X, but assert fail if we ever reach that amount.
        # In the future we can dynamically grow the cache, for now it's fine.
        self.rotary_seq_len = config.sequence_len * 10 # 10X over-compute should be enough, TODO make nicer?
        head_dim = config.n_embd // config.n_head
        # [AI] Cos/sin tables of shape (1, rotary_seq_len, 1, D/2). Under meta device these hold no real data;
        # [AI] they are recomputed for real in init_weights().
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        # [AI] A buffer is a non-trainable tensor that follows the module across devices/dtypes (.to(), .cuda()).
        # [AI] persistent=False keeps it out of state_dict, since it can be recomputed deterministically.
        self.register_buffer("cos", cos, persistent=False) # persistent=False means it's not saved to the checkpoint
        self.register_buffer("sin", sin, persistent=False)

    # [AI] no_grad: initialization writes weights directly and must not be recorded by autograd.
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

        # Embedding and unembedding
        # [AI] (The docstring lists std=1.0 but the code uses 0.8.) Embeddings are passed through norm() right
        # [AI] after the lookup, so only each row's direction matters in the forward pass.
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        # [AI] Tiny lm_head init -> initial logits ~ 0 -> near-uniform prediction, initial loss ~ ln(V).
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Transformer blocks: uniform init with bound = sqrt(3) * std (same standard deviation as normal)
        n_embd = self.config.n_embd
        # [AI] Uniform(-s, s) has standard deviation s / sqrt(3) = 1/sqrt(n_embd) ("fan-in" scaling): a linear
        # [AI] layer fed unit-variance inputs then produces roughly unit-variance outputs, keeping activations
        # [AI] well-scaled.
        s = 3**0.5 * n_embd**-0.5 # sqrt(3) multiplier makes sure Uniform achieves the same std as Normal
        block: Block # [AI] type of the loop variable below; PyTorch can't tell the editor what a ModuleList holds
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s) # weights use Uniform to avoid outliers
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            # [AI] Zero-init of the output projections of attention and MLP: at step 0 every Block adds exactly 0
            # [AI] to the residual stream, i.e. the network starts as a near-identity map, which makes early
            # [AI] training stable. (The projections still receive gradients and become non-zero after the first
            # [AI] update.)
            torch.nn.init.zeros_(block.attn.c_proj.weight) # projections are zero
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)  # 0.4x init scale for c_fc
            torch.nn.init.zeros_(block.mlp.c_proj.weight)

        # Per-layer scalars
        # Per-layer resid init: stronger residual at early layers, weaker at deep layers
        n_layer = self.config.n_layer
        for i in range(n_layer):
            # [AI] Linear schedule over depth: 1.15 at layer 0 down to 1.05 at the last layer. `.data[...] =`
            # [AI] writes without autograd.
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
        # Decaying x0 init: earlier layers get more input embedding blending
        for i in range(n_layer):
            # [AI] Linear schedule: 0.20 at layer 0 down to 0.05 at the last layer.
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))

        # Smear/backout scalars and smear gate must be explicitly initialized 
        # [AI] These must be re-initialized here because __init__ ran on the meta device (no real values). With
        # [AI] smear_lambda = 0 the smear contribution is initially zero.
        torch.nn.init.zeros_(self.smear_lambda)
        torch.nn.init.constant_(self.backout_lambda, 0.2)
        torch.nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)

        # Value embeddings (init like c_v: uniform with same std)
        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s)

        # Gate weights init with small positive values so gates start slightly above neutral
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)

        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        # [AI] Assigning to the registered buffer names swaps the fake meta tensors for real tensors on this
        # [AI] device.
        self.cos, self.sin = cos, sin

        # Cast embeddings to COMPUTE_DTYPE: optimizer can tolerate reduced-precision
        # embeddings and it saves memory. Exception: fp16 requires fp32 embeddings
        # because GradScaler cannot unscale fp16 gradients.
        if COMPUTE_DTYPE != torch.float16:
            # [AI] Embedding tables are among the largest tensors in the model; storing them in bf16 halves their
            # [AI] memory.
            self.transformer.wte.to(dtype=COMPUTE_DTYPE)
            for ve in self.value_embeds.values():
                ve.to(dtype=COMPUTE_DTYPE)

    # [AI] Builds the RoPE angle tables. Channel pair i (i = 0 .. D/2-1) rotates at frequency
    # [AI]   theta_i = base^(-2i/D);
    # [AI] position t gets angle t * theta_i. Low i = fast rotation (distinguishes neighbouring tokens), high i =
    # [AI] slow rotation (encodes long-range distance), so positions are encoded at many scales.
    def _precompute_rotary_embeddings(self, seq_len: int, head_dim: int, base: float = 100000, device: torch.device | None = None) -> tuple[Tensor, Tensor]:
        # TODO: bump base theta more? e.g. 100K is more common more recently
        # autodetect the device from model embeddings
        if device is None:
            device = self.transformer.wte.weight.device
        # stride the channels
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        # [AI] channel_range = 0, 2, 4, ..., D-2, so inv_freq has D/2 entries: theta_i = base^(-2i/D).
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        # stride the time steps
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        # calculate the rotation frequencies at each (time, channel) pair
        # [AI] Outer product: (seq_len,) x (D/2,) -> (seq_len, D/2) = rotation angle for every (position, channel
        # [AI] pair).
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        # [AI] Computed in fp32 for accuracy, then cast once so per-step math in apply_rotary_emb runs in compute
        # [AI] dtype.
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
        # Map characters to window sizes
        # [AI] A window is a (left, right) pair: `left` = how many previous tokens a query may attend to, `right`
        # [AI] = 0 means no future tokens (causal). "L" uses left = sequence_len, i.e. effectively the full
        # [AI] context.
        long_window = config.sequence_len
        # [AI] -(-a // b) is the integer ceil-division idiom: ~sequence_len/4 rounded up to a multiple of 128,
        # [AI] matching the attention kernel's tile size. For sequence_len = 2048 this evaluates to 512 (not 768
        # [AI] as the trailing comment suggests).
        short_window = -(-long_window // 4 // 128) * 128  # ceil to FA3 tile size (2048 -> 768)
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
        # [AI] NB: here q is head_dim (not the query tensor), t = sequence length, h = number of heads.
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        # Sum attention FLOPs per layer, accounting for sliding window
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]  # (left, right) tuple, we use left
            effective_seq = t if window < 0 else min(window, t)
            # [AI] Per layer and token: QK^T costs 2*h*q*t FLOPs and the attention-weighted sum with V another
            # [AI] 2*h*q*t (forward = 4*h*q*t); fwd+bwd is 3x that = 12*h*q*t. This counts the full window (it
            # [AI] ignores the causal halving), following the PaLM-paper convention.
            attn_flops += 12 * h * q * effective_seq
        # [AI] The classic "6 * N" rule (2N forward + 4N backward) for weight matmuls, plus attention score FLOPs
        # [AI] (which involve no parameters). Used e.g. to report MFU (model FLOPs utilization).
        num_flops_per_token = 6 * self.num_matmul_params() + attn_flops
        return num_flops_per_token

    def num_matmul_params(self) -> int:
        """
        The number of parameters that participate in matmuls with the token stream,
        i.e. contribute 2 FLOPs/param to the forward pass. Counted structurally: every
        matmul in this model goes through the Linear class, while non-matmul params
        (embeddings = lookups, per-layer scalars) are nn.Embedding or raw Parameters.
        """
        # [AI] Counts all Linear weights (block projections, lm_head, the small smear/ve gates) but NOT the
        # [AI] embedding tables (pure lookups) or per-layer scalars, since only matmul weights cost 2 FLOPs per
        # [AI] token.
        matmul_params = sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear))
        return matmul_params

    def estimate_decode_flops(self, context_len: int) -> int:
        """
        Forward FLOPs to decode one token at a given context length during inference:
        2 FLOPs per matmul param, plus attention over min(context, window) per layer.
        """
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        # [AI] One new query token per layer: QK^T (2*h*q*L) + weighted sum over V (2*h*q*L) = 4*h*q*L, where L
        # [AI] is the number of keys it can see: min(context, window).
        attn_flops = sum(4 * h * q * min(context_len, window) for window, _ in self.window_sizes)
        decode_flops = 2 * self.num_matmul_params() + attn_flops
        return decode_flops

    def estimate_prefill_flops(self, num_tokens: int) -> int:
        """Forward FLOPs to prefill a prompt: causal, so token t attends to min(t, window)."""
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = 0
        for window, _ in self.window_sizes:
            w = min(window, num_tokens)
            # [AI] Number of (query, key) pairs under the causal + sliding-window mask: the first w queries see
            # [AI] 1..w keys (a triangle, w(w+1)/2); each of the remaining (num_tokens - w) queries sees exactly
            # [AI] w keys.
            attended_tokens = w * (w + 1) // 2 + (num_tokens - w) * w # ramp up to w, then flat
            attn_flops += 4 * h * q * attended_tokens
        prefill_flops = 2 * self.num_matmul_params() * num_tokens + attn_flops
        return prefill_flops

    def kv_bytes_per_token(self) -> int:
        """Bytes to *store* one token of KV cache during inference, per row (all layers)."""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize # the KV cache is kept in the compute dtype
        # [AI] Factor 2 = one K and one V vector per token per layer; each has H_kv * D values. This is why GQA
        # [AI] (smaller H_kv) directly reduces KV-cache memory.
        return self.config.n_layer * 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes

    def kv_read_bytes(self, context_len: int) -> int:
        """Bytes of KV cache *read* by one decode step at a given context length, per row.
        Sliding window layers only attend to (and read) the last `window` tokens."""
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize
        total = 0
        for window, _ in self.window_sizes:
            # [AI] Each decode step reads the K and V of every visible past token (min(context, window) rows) per
            # [AI] layer. Decoding is usually memory-bandwidth-bound, so these bytes often matter more than
            # [AI] FLOPs.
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
        # [AI] Optimizer design: the 2-D weight matrices inside the Blocks are trained with Muon (SGD-momentum
        # [AI] whose update matrix is approximately orthogonalized with a few Newton-Schulz iterations,
        # [AI] ns_steps); everything else (embeddings, lm_head, per-layer scalars) uses AdamW. Each parameter
        # [AI] group gets its own LR/betas/WD.
        model_dim = self.config.n_embd

        # Separate out all parameters into groups
        matrix_params = list(self.transformer.h.parameters())
        value_embeds_params = list(self.value_embeds.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]
        # [AI] Sanity check: every parameter must belong to exactly one optimizer group (none forgotten, none
        # [AI] doubled).
        assert len(list(self.parameters())) == len(matrix_params) + len(embedding_params) + len(lm_head_params) + len(value_embeds_params) + len(resid_params) + len(x0_params) + len(smear_params)

        # Scale the LR for the AdamW parameters by ∝1/√dmodel (tuned for 768 dim model)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the LR for the AdamW parameters ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")

        # Build param_groups with all required fields explicit
        # [AI] AdamW hyper-parameters per group: lr, betas = (beta1 for gradient momentum, beta2 for
        # [AI] squared-gradient average), eps (numerical floor), weight_decay. These are empirically tuned
        # [AI] constants. The few scalar parameters use much larger LRs than the big matrices.
        param_groups = [
            # AdamW groups (embeddings, lm_head, scalars)
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
            dict(kind='adamw', params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale * 0.5, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
            dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),  # higher beta1 for x0
            dict(kind='adamw', params=smear_params, lr=0.2, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        # Muon groups (matrix params, grouped by shape for stacking)
        # [AI] One Muon group per distinct matrix shape, so same-shape matrices can be stacked and processed
        # [AI] together as one batched tensor op (fewer kernel launches than looping over matrices one by one).
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=weight_decay,
            ))

        optimizer = MuonAdamW(param_groups)
        # [AI] Remember each group's base LR so a learning-rate schedule can later scale it relative to this value.
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        kv_cache: "KVCache | None" = None,
        loss_reduction: str = 'mean',
    ) -> Tensor: # [AI] the loss if targets is given, otherwise the logits (B, T, vocab_size)
        # [AI] idx: (B, T) integer token ids. targets (training only): (B, T) where the label at position t is
        # [AI] the token at position t+1, i.e. the next-token prediction target.
        B, T = idx.size()

        # Grab the rotary embeddings for the current sequence length (they are of shape (1, seq_len, 1, head_dim/2))
        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == COMPUTE_DTYPE, f"Rotary embeddings must be in {COMPUTE_DTYPE}, got {self.cos.dtype}"
        # if kv cache exists, we need to offset the rotary embeddings to the current position in the cache
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        # [AI] Each is (1, T, 1, D/2): angle tables for exactly the positions [T0, T0+T) being processed.
        cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T] # truncate cache to current sequence length

        # Embed the tokens
        # [AI] Embedding lookup: (B, T) int ids -> (B, T, C) vectors.
        x: Tensor = self.transformer.wte(idx) # embed current token
        x = x.to(COMPUTE_DTYPE) # ensure activations are in compute dtype (no-op usually, but active for fp16 code path)
        x = norm(x)

        # Smear: mix previous token's embedding into current position (cheap bigram info)
        # [AI] SMEAR: each position t >= 1 receives x[t] += g_t * x[t-1] with a data-dependent scalar gate
        # [AI] g_t = smear_lambda * sigmoid(w . x[t][:24]). Every token thus gets a cheap look at its predecessor
        # [AI] before attention (bigram-like information). Position 0 has no predecessor and stays unchanged.
        # [AI] Shapes: x[:, 1:] and x[:, :-1] are (B, T-1, C), gate is (B, T-1, 1); cat restores (B, T, C).
        if kv_cache is None:
            # Training / naive generate: full sequence available, use fast slice
            assert T > 1, "Training forward pass should have T > 1"
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            # KV cache inference: read prev embedding from cache, store current for next step
            # [AI] With a KV cache a decode step has T = 1, so the previous token's embedding isn't in the input;
            # [AI] it is kept on the cache object: read the one stored last step, then store this step's last
            # [AI] embedding.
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

        # Forward the trunk of the Transformer
        # [AI] x0 = initial (post-norm, post-smear) embedding; it is re-injected into every layer through
        # [AI] x0_lambdas, a learned "skip connection from the input" that helps deep layers keep track of the
        # [AI] current token's identity.
        x0 = x  # save initial normalized embedding for x0 residual
        n_layer = self.config.n_layer
        backout_layer = n_layer // 2  # cache at halfway point
        x_backout: Tensor | None = None
        block: Block # [AI] type of the loop variable below, as in init_weights
        for i, block in enumerate(self.transformer.h):
            # [AI] Per-layer learned scalars (0-d tensors) rescale the residual stream and blend x0 back in;
            # [AI] shapes stay (B, T, C).
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            # [AI] Only layers listed in value_embeds look up an extra per-token embedding: (B, T) -> (B, T,
            # [AI] H_kv*D).
            ve: Tensor | None = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache)
            # [AI] Keep a reference to the residual stream at mid-depth (no copy is made).
            if i == backout_layer:
                x_backout = x
        # Subtract mid-layer residual to remove low-level features before logit projection
        if x_backout is not None:
            # [AI] "Backout": remove (a learned fraction of) the mid-layer representation so the lm_head sees less
            # [AI] low-level / early-layer information.
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        # [AI] Final norm before the output projection (standard in pre-norm Transformers).
        x = norm(x)

        # Forward the lm_head (compute logits)
        softcap = 15 # smoothly cap the logits to the range [-softcap, softcap]
        # [AI] One of the biggest matmuls: (B, T, C) x (C, V_pad) -> (B, T, V_pad).
        logits: Tensor = self.lm_head(x) # (B, T, padded_vocab_size) <- very big tensor, large amount of memory
        logits = logits[..., :self.config.vocab_size] # slice to remove padding
        logits = logits.float() # switch to fp32 for logit softcap and loss computation
        # [AI] Logit soft-capping: ~identity for |z| << 15 but smoothly saturates at +/-15. It bounds the logits
        # [AI] (training stability) while keeping a non-zero gradient everywhere, unlike a hard clamp.
        logits = softcap * torch.tanh(logits / softcap) # squash the logits

        if targets is not None:
            # training: given the targets, compute and return the loss
            # TODO experiment with chunked cross-entropy?
            # [AI] Cross-entropy = mean over positions of -log softmax(logits)[target]. logits are flattened to
            # [AI] (B*T, V) and targets to (B*T,). ignore_index=-1 skips positions labelled -1 (masked /
            # [AI] padding). reduction='none' would return per-token losses instead of the mean.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
            return loss
        else:
            # inference: just return the logits directly
            return logits

    # [AI] inference_mode: like no_grad but stricter (no autograd tracking at all), a bit faster/leaner for
    # [AI] generation.
    @torch.inference_mode()
    def generate(self, tokens: list[int], max_tokens: int, temperature: float = 1.0, top_k: int | None = None, seed: int = 42) -> Iterator[int]:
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
            # [AI] A private seeded RNG makes sampling reproducible without touching the global random state.
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device) # add batch dim
        for _ in range(max_tokens):
            # [AI] NAIVE decoding: the whole prefix is re-run through the model for every new token (no KV
            # [AI] cache), so each step costs a full forward over T tokens. Simple and obviously correct, but
            # [AI] slow; the Engine in nanochat/engine.py uses the KV cache for efficient generation.
            logits = self.forward(ids) # (B, T, vocab_size)
            # [AI] Only the last position's logits predict the next token.
            logits = logits[:, -1, :] # (B, vocab_size)
            if top_k is not None and top_k > 0:
                # [AI] Top-k sampling: v[:, [-1]] is the k-th largest logit, shape (B, 1). Anything below it is
                # [AI] set to -inf, so softmax gives those tokens probability 0.
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            if temperature > 0:
                # [AI] Temperature < 1 sharpens the distribution (more deterministic), > 1 flattens it;
                # [AI] temperature == 0 means greedy argmax.
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                # [AI] Draw one token id from the distribution: shape (B, 1).
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            ids = torch.cat((ids, next_ids), dim=1)
            # [AI] .item() copies the value GPU -> CPU, forcing a host-device sync every step. Fine for this
            # [AI] simple streaming demo, but it prevents the GPU from running ahead asynchronously.
            token = next_ids.item()
            yield token
