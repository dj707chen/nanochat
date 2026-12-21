"""Follow a token through NanoChat. Run `python -m tutorial.trace` from the repo root."""

import math
import os

if __name__ == "__main__":  # CPU debugger settings, applied before torch imports
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["NANOCHAT_DTYPE"] = "float32"

import torch

from nanochat.engine import KVCache
from nanochat.gpt import GPT, GPTConfig, apply_rotary_emb, norm


WORDS = ["red", "blue", "dot", "is", "."]


def inspect_attention(attn, inputs, output):
    """A forward hook. Reconstruct block 0's attention and check its actual output."""
    x, ve, (cos, sin), window, cache = inputs
    B, T, _ = x.shape
    H, D = attn.n_head, attn.head_dim
    # Only this lab's first block, with full attention and no extra value table.
    assert ve is None and cache is None and window[0] >= T and H == attn.n_kv_head
    q = attn.c_q(x).view(B, T, H, D)
    k = attn.c_k(x).view(B, T, H, D)
    v = attn.c_v(x).view(B, T, H, D)
    q = norm(apply_rotary_emb(q, cos, sin)) * 1.2
    k = norm(apply_rotary_emb(k, cos, sin)) * 1.2

    # Put the two matrix dimensions last. Each head gets its own T by T table.
    Q, K, V = (t.transpose(1, 2) for t in (q, k, v))
    scores = (Q @ K.transpose(-1, -2)) / math.sqrt(D)
    future = torch.ones(T, T, dtype=torch.bool).triu(diagonal=1)
    weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    messages = weights @ V
    joined = messages.transpose(1, 2).contiguous().view(B, T, H * D)
    torch.testing.assert_close(attn.c_proj(joined), output, atol=1e-5, rtol=1e-5)

    print("First example, head 0. Rows ask, columns supply. Order: red dot is red")
    print(weights[0, 0])
    print("Weights at 'is' for both heads:", weights[0, :, 2, :])
    print("Manual attention matches CausalSelfAttention.forward.")


@torch.inference_mode()
def check_predictions(model, x):
    model.eval()
    hook = model.transformer.h[0].attn.register_forward_hook(inspect_attention)
    logits = model(x)
    hook.remove()
    print("Logits shape:", tuple(logits.shape))
    for row, prediction in zip(x, logits[:, 2].softmax(dim=-1)):
        prefix = " ".join(WORDS[i] for i in row[:3])
        print(f"{prefix} -> {WORDS[prediction.argmax()]} (p={prediction.max():.4f})")

    # The answer is present in the fourth input column. Can 'is' see it?
    changed = x.clone()
    changed[:, 3] = 4  # replace the last color with a period
    torch.testing.assert_close(model(changed)[:, :3], logits[:, :3])
    print("Changing the future left the first three rows of logits unchanged.")

    # Reuse keys and values for "red dot" or "blue dot", then feed just "is".
    c = model.config
    cache = KVCache(batch_size=len(x), num_heads=c.n_kv_head, seq_len=c.sequence_len,
                    head_dim=c.n_embd // c.n_head, num_layers=c.n_layer,
                    device=x.device, dtype=torch.float32)
    model(x[:, :2], kv_cache=cache)
    decoded = model(x[:, 2:3], kv_cache=cache)
    torch.testing.assert_close(decoded[:, 0], logits[:, 2], atol=1e-5, rtol=1e-5)
    print("Cached and full predictions agree at 'is'. Cache length:", cache.get_pos())


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    # A five-entry dictionary lets us focus on the Transformer before learning BPE.
    rows = torch.tensor([[0, 2, 3, 0, 4], [1, 2, 3, 1, 4]])
    x = rows[:, :-1].contiguous()
    y = rows[:, 1:].contiguous()
    print("Inputs:", x, "Targets:", y, sep="\n")
    config = GPTConfig(sequence_len=4, vocab_size=len(WORDS), n_layer=2,
                       n_head=2, n_kv_head=2, n_embd=32, window_pattern="L")
    model = GPT(config)
    model.init_weights()
    optimizer = model.setup_optimizer(embedding_lr=0.004, unembedding_lr=0.002,
                                      matrix_lr=0.015, scalar_lr=0.03)
    attn = model.transformer.h[0].attn
    model.train()
    for step in range(40):
        loss = model(x, y)
        loss.backward()
        if step in (0, 1, 9, 39):
            print(f"Before update {step + 1:2d}  loss={loss.item():.5f}  "
                  f"||grad c_proj||={attn.c_proj.weight.grad.norm():.6f}  "
                  f"||grad c_q||={attn.c_q.weight.grad.norm():.6f}")
        optimizer.step()
        model.zero_grad(set_to_none=True)

    check_predictions(model, x)


if __name__ == "__main__":
    main()
