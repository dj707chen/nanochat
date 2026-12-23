"""Causal attention for training, prompt prefill and cached decoding."""

import torch
import torch.nn.functional as F


def causal_attention(q, k, v, window):
    """Attend to at most `window` previous tokens and the current token.

    Inputs and output use (batch, time, heads, head_dim). When decoding,
    queries correspond to the last positions of the longer cached keys.
    """
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    num_queries, num_keys = q.size(2), k.size(2)
    enable_gqa = q.size(1) != k.size(1)
    if num_queries == num_keys and window >= num_keys - 1:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)
    elif num_queries == 1:
        # The cache contains no future tokens, so slicing is sufficient.
        start = max(0, num_keys - window - 1)
        y = F.scaled_dot_product_attention(q, k[:, :, start:], v[:, :, start:], enable_gqa=enable_gqa)
    else:
        # Align the causal mask to the end of the cache for multi-token chunks.
        rows = torch.arange(num_keys - num_queries, num_keys, device=q.device)
        cols = torch.arange(num_keys, device=q.device)
        distance = rows[:, None] - cols
        mask = (distance >= 0) & (distance <= window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)
    return y.transpose(1, 2)
