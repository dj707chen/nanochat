"""Compare Apple GPU attention with a direct implementation of the causal mask."""

import pytest
import torch

from nanochat.attention import causal_attention
from nanochat.engine import KVCache


@pytest.mark.parametrize("kv_heads", [2, 4])
@pytest.mark.parametrize("window", [3, 16])
def test_attention_and_gradients(kv_heads, window):
    torch.manual_seed(42)
    q, k, v = [
        torch.randn(2, 16, heads, 32, device="mps", requires_grad=True)
        for heads in (4, kv_heads, kv_heads)
    ]
    actual = causal_attention(q, k, v, window)

    # Build an independent reference on the Mac CPU, expanding grouped heads.
    qc, kc, vc = [x.detach().cpu().requires_grad_() for x in (q, k, v)]
    scores = torch.einsum("bthd,bshd->bhts", qc, kc.repeat_interleave(4 // kv_heads, dim=2))
    scores = scores / (q.size(-1) ** 0.5)
    mask = torch.ones(16, 16, dtype=torch.bool).tril().triu(-window)
    weights = scores.masked_fill(~mask, -torch.inf).softmax(dim=-1)
    expected = torch.einsum("bhts,bshd->bthd", weights, vc.repeat_interleave(4 // kv_heads, dim=2))
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-5)

    actual.sum().backward()
    expected.sum().backward()
    for x, ref in zip((q, k, v), (qc, kc, vc)):
        torch.testing.assert_close(x.grad.cpu(), ref.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("window", [3, 16])
def test_cached_prefill_chunk_and_single_token(window):
    torch.manual_seed(42)
    q, k, v = torch.randn(3, 2, 16, 4, 32, device="mps")
    cache = KVCache(batch_size=2, num_heads=4, seq_len=16, head_dim=32,
                    num_layers=2, device="mps", dtype=q.dtype)
    expected = causal_attention(q, k, v, window)
    for end in (8, 15, 16):
        start = cache.get_pos()
        for layer in range(cache.n_layers):
            assert cache.get_pos() == start
            keys, values = cache.append(layer, k[:, start:end], v[:, start:end])
            result = causal_attention(q[:, start:end], keys, values, window)
            torch.testing.assert_close(result, expected[:, start:end], rtol=1e-4, atol=1e-5)
        assert cache.get_pos() == end
