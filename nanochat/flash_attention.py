# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Unified Flash Attention interface with automatic FA3/SDPA switching.

Exports `flash_attn` module that matches the FA3 API exactly, but falls back
to PyTorch SDPA on incompatible CUDA GPUs, MPS, and CPU.

Usage (drop-in replacement for FA3):
    from nanochat.flash_attention import flash_attn

    # Training (no KV cache)
    y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)

    # Inference (with KV cache)
    y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, ...)
"""
"""
[AI] Background for newcomers: "attention" lets each token look at other tokens and mix their information.
Naively it builds a (T x T) score matrix per head (T = sequence length), which costs O(T^2) memory.
FlashAttention is a fused GPU kernel that computes the same result in tiles without ever writing that
full matrix to GPU memory, so it is faster and uses far less memory. This file picks the best
implementation available at import time and exposes one stable interface to the rest of the code.
"""
from types import ModuleType

import torch
import torch.nn.functional as F
from torch import Tensor


# =============================================================================
# Detection: Try to load FA3 on CUDA GPUs
# =============================================================================
def _load_flash_attention_3() -> ModuleType | None:
    """Try to load Flash Attention 3."""
    """
    [AI] INTENT: return the FA3 module if this machine can run it, else None (caller then uses SDPA).
    No NVIDIA GPU (e.g. Apple MPS or plain CPU) means FA3 is impossible, so bail out immediately.
    """
    if not torch.cuda.is_available():
        return None
    try:
        # [AI] Compute capability = (major, minor) GPU architecture version; major 9 is Hopper (H100, "sm90").
        major, _ = torch.cuda.get_device_capability()
        # FA3 kernels are currently compiled for Hopper (sm90), Ada (sm89) and Ampere (sm80/sm86)
        # Blackwell (sm100) needs SDPA fallback until FA3 is recompiled or FA4 is released
        import os
        # [AI] Silence Hugging Face download progress bars so kernel fetching doesn't clutter training logs.
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        """
        [AI] The `kernels` package downloads prebuilt compiled GPU kernels from the Hugging Face Hub,
        so we don't have to compile FlashAttention 3 from source locally.
        """
        from kernels import get_kernel, has_kernel
        # The varunneal kernel obtains better results for H100/Hopper
        if major == 9:
            hf_kernel = "varunneal/flash-attention-3"
            return get_kernel(hf_kernel).flash_attn_interface
        else:
            hf_kernel = "kernels-community/flash-attn3"
            # [AI] has_kernel checks whether a build exists for this GPU/torch combo before downloading.
            if has_kernel(hf_kernel):
                return get_kernel(hf_kernel).flash_attn_interface
            else:
                return None

    # [AI] Any failure (no `kernels` package, no network, unsupported build, ...) is non-fatal:
    # [AI] we just fall back to the slower-but-universal PyTorch SDPA path.
    except Exception:
        return None


# [AI] Runs once at import time; _fa3 is either the FA3 module or None.
_fa3 = _load_flash_attention_3()
HAS_FA3 = _fa3 is not None

# Override for testing: set to 'fa3', 'sdpa', or None (auto)
_override_impl: str | None = None


def _resolve_use_fa3() -> bool:
    """Decide once whether to use FA3, based on availability, override, and dtype."""
    if _override_impl == 'fa3':
        assert HAS_FA3, "Cannot override to FA3: not available on this hardware"
        return True
    if _override_impl == 'sdpa':
        return False
    if HAS_FA3:
        # FA3 Hopper kernels only support bf16 and fp8; fp16/fp32 must use SDPA fallback
        """
        [AI] (bf16 = 16-bit "brain float": half the memory of fp32 with fp32's numeric range, the usual
        training dtype on modern GPUs). Imported lazily here, inside the function.
        """
        from nanochat.common import COMPUTE_DTYPE
        if COMPUTE_DTYPE == torch.bfloat16:
            return True
        return False
    # [AI] No FA3 available (CPU, MPS, unsupported GPU): use SDPA.
    return False

# [AI] Module-level flag consulted by every public function below.
USE_FA3 = _resolve_use_fa3()


# =============================================================================
# SDPA helpers
# =============================================================================
def _sdpa_attention(q: Tensor, k: Tensor, v: Tensor, window_size: tuple[int, int], enable_gqa: bool) -> Tensor:
    """
    SDPA attention with sliding window support.
    q, k, v are (B, H, T, D) format.
    """
    """
    [AI] Concepts: Tq = number of query positions (tokens asking), Tk = number of key positions (tokens that can
    be looked at). In training Tq == Tk; during cached generation Tk (whole history) >= Tq (new tokens).
    "Causal" = a token may only attend to itself and earlier tokens (no peeking at the future).
    "Sliding window" = additionally, a token only sees the last `window` earlier tokens, which limits
    how far back attention reaches (cheaper, more local).
    """
    Tq = q.size(2)
    Tk = k.size(2)
    # [AI] Only the left window matters for a causal model; the right window is always 0 under causality.
    window = window_size[0]

    # Full context, same length
    """
    [AI] Fast path: SDPA's built-in is_causal assumes queries and keys line up from position 0, which holds
    only when Tq == Tk. It lets PyTorch dispatch to fused kernels (flash/memory-efficient) when available
    and avoids materializing a (Tq x Tk) mask tensor.
    """
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)

    # Single token generation
    """
    [AI] With one new query at the end of the sequence, every cached key is in its past, so no causal mask is
    needed (is_causal=False); the only restriction left is the sliding window, handled by slicing.
    """
    if Tq == 1:
        if window >= 0 and window < Tk:
            # window is "left" tokens we need to include (window + 1) keys total
            start = max(0, Tk - (window + 1))
            """
            [AI] Dropping keys that fall outside the window is exact (they'd be masked anyway) and also
            means less work than attending over the full history.
            """
            k = k[:, :, start:, :]
            v = v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)

    # Need explicit mask for sliding window/chunk inference
    device = q.device
    # For chunk inference (Tq != Tk), is_causal is not aligned to cache position => build an explicit bool mask
    """
    [AI] Query i of the chunk sits at absolute position (Tk - Tq + i), because the new queries are the LAST Tq
    tokens of the Tk keys. row_idx has shape (Tq, 1), col_idx has shape (1, Tk); they broadcast to (Tq, Tk).
    """
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    # [AI] True = "allowed to attend": key position must not be after the query position (causal).
    mask = col_idx <= row_idx

    # sliding window (left)
    if window >= 0 and window < Tk:
        # [AI] Also require the key to be at most `window` positions behind the query (distance is inclusive).
        mask = mask & ((row_idx - col_idx) <= window)

    """
    [AI] An explicit (Tq x Tk) mask costs extra memory and typically rules out the fastest fused kernels,
    which is why the common paths above are special-cased to avoid it.
    """
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)

# =============================================================================
# Public API: Same interface as FA3
# =============================================================================
def flash_attn_func(q: Tensor, k: Tensor, v: Tensor, causal: bool = False, window_size: tuple[int, int] = (-1, -1)) -> Tensor:
    """
    Flash Attention for training (no KV cache).

    Args:
        q, k, v: Tensors of shape (B, T, H, D)
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T, H, D)
    """
    # [AI] B = batch, T = tokens, H = attention heads, D = per-head feature size. FA3 takes this layout directly.
    if USE_FA3:
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)

    # SDPA fallback: transpose (B, T, H, D) -> (B, H, T, D)
    """
    [AI] SDPA wants heads before the sequence dimension. transpose only changes strides (a view, no copy).
    Note the fallback always applies causal masking inside _sdpa_attention; the `causal` argument is not
    consulted on this path (the model only calls this with causal=True).
    """
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    """
    [AI] GQA (grouped-query attention): fewer key/value heads than query heads, with several query heads
    sharing one KV head to shrink the KV cache. enable_gqa lets SDPA broadcast the KV heads itself
    instead of us physically repeating k and v (which would cost extra memory).
    """
    enable_gqa = q.size(1) != k.size(1)
    y = _sdpa_attention(q, k, v, window_size, enable_gqa)
    return y.transpose(1, 2)  # back to (B, T, H, D)


def flash_attn_with_kvcache(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    k: Tensor | None = None,
    v: Tensor | None = None,
    cache_seqlens: Tensor | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
) -> Tensor:
    """
    Flash Attention with KV cache for inference.

    FA3 updates k_cache/v_cache in-place. Our SDPA fallback does the same.

    Args:
        q: Queries, shape (B, T_new, H, D)
        k_cache, v_cache: Pre-allocated cache tensors, shape (B, T_max, H_kv, D)
        k, v: New keys/values to insert, shape (B, T_new, H_kv, D)
        cache_seqlens: Current position in cache, shape (B,) int32
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T_new, H, D)
    """
    """
    [AI] KV cache idea: when generating text one token at a time, the keys/values of past tokens never change,
    so we store them in a pre-allocated buffer and only compute K/V for the new token(s) each step,
    instead of recomputing the whole history. The FA3 kernel fuses the cache write and attention in one call.
    """
    if USE_FA3:
        return _fa3.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
            causal=causal, window_size=window_size
        )

    # SDPA fallback: manually manage KV cache
    B, T_new, H, D = q.shape
    """
    [AI] .item() copies a scalar to Python (may force a GPU sync); the fallback is simpler but less general
    than FA3, which supports a different cache length per batch row.
    """
    pos = cache_seqlens[0].item()  # assume uniform position across batch

    # Insert new k, v into cache (in-place, matching FA3 behavior)
    # [AI] The slice is a view into the big buffer, so assigning writes the new tokens into the cache itself.
    if k is not None and v is not None:
        k_cache[:, pos:pos+T_new, :, :] = k
        v_cache[:, pos:pos+T_new, :, :] = v

    # Get full cache up to current position + new tokens
    # [AI] Slicing off the unused tail of the pre-allocated buffer (T_max) so attention only sees valid entries.
    end_pos = pos + T_new
    k_full = k_cache[:, :end_pos, :, :]
    v_full = v_cache[:, :end_pos, :, :]

    # Transpose to SDPA layout: (B, T, H, D) -> (B, H, T, D)
    q_sdpa = q.transpose(1, 2)
    k_sdpa = k_full.transpose(1, 2)
    v_sdpa = v_full.transpose(1, 2)

    # [AI] GQA detection: compare head counts after transpose (dim 1 is now heads).
    enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
    y_sdpa = _sdpa_attention(q_sdpa, k_sdpa, v_sdpa, window_size, enable_gqa)

    return y_sdpa.transpose(1, 2)  # back to (B, T, H, D)


# =============================================================================
# Export: flash_attn module interface (drop-in replacement for FA3)
# =============================================================================
from types import SimpleNamespace
"""
[AI] A SimpleNamespace is just an object with attributes, so `flash_attn.flash_attn_func(...)` reads exactly
like calling the real FA3 module; callers never need to know which backend is active.
"""
flash_attn = SimpleNamespace(
    flash_attn_func=flash_attn_func,
    flash_attn_with_kvcache=flash_attn_with_kvcache,
)
