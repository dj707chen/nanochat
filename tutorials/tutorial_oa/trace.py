"""Follow a token through NanoChat. Run `python -m tutorials.tutorial_oa.trace` from the repo root."""

import math
import os

"""[Codex] Set these switches before importing NanoChat.
    Its optimizer uses torch.compile decorators at import time. Eager execution keeps Python
    breakpoints predictable and avoids compiling kernels for a four-token CPU experiment."""
if __name__ == "__main__":  # [Codex] CPU debugger settings, applied before torch imports
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["NANOCHAT_DTYPE"] = "float32"

import torch
from torch import Tensor

from nanochat.engine import KVCache
from nanochat.gpt import CausalSelfAttention, GPT, GPTConfig, apply_rotary_emb, norm


"""[Codex] The list index is the token ID. Each color has exactly one ID so the two versions of "is"
    occupy the same position. Any difference in their predictions must come from the prefix."""
WORDS = ["red", "blue", "dot", "is", "."]


def inspect_attention(
    attn: CausalSelfAttention,
    inputs: tuple[Tensor, Tensor | None, tuple[Tensor, Tensor], tuple[int, int], KVCache | None],
    output: Tensor,
) -> None:
    """A forward hook. Reconstruct block 0's attention and check its actual output."""
    """[Codex] PyTorch calls this hook after attention returns. Reuse the actual normalized inputs
        and position angles so the only difference under test is how we compute attention."""
    x, ve, (cos, sin), window, cache = inputs
    B, T, _ = x.shape
    H, D = attn.n_head, attn.head_dim
    # [Codex] Only this lab's first block, with full attention and no extra value table.
    assert ve is None and cache is None and window[0] >= T and H == attn.n_kv_head
    """[Codex] A query describes what this position is looking for, a key describes what a source
        can match, and a value carries its message. Each view splits 32 channels into two
        16-channel heads without copying the projections."""
    q: Tensor = attn.c_q(x).view(B, T, H, D)
    k: Tensor = attn.c_k(x).view(B, T, H, D)
    v: Tensor = attn.c_v(x).view(B, T, H, D)
    """[Codex] Rotate queries and keys to encode relative positions.
        RMS normalization limits variation in their lengths. Scaling both by 1.2 multiplies the
        resulting scores by 1.44."""
    q = norm(apply_rotary_emb(q, cos, sin)) * 1.2
    k = norm(apply_rotary_emb(k, cos, sin)) * 1.2

    # [Codex] Put the two matrix dimensions last. Each head gets its own T by T table.
    Q, K, V = (t.transpose(1, 2) for t in (q, k, v))
    """[Codex] Each dot product compares one query with one key.
        The square root keeps score magnitudes comparable across head widths. Explicit scores
        cost B*H*T*T elements, which is why this inspection is practical only at small T."""
    scores = (Q @ K.transpose(-1, -2)) / math.sqrt(D)
    """[Codex] True marks a forbidden column here. Mask before softmax so exp(-inf) contributes
        exactly zero and the visible columns still sum to one."""
    future = torch.ones(T, T, dtype=torch.bool).triu(diagonal=1)
    weights: Tensor = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    """[Codex] Every row now mixes the source values.
        Transposing the result puts heads next to their own token again. contiguous() may copy
        the data so view can join those features."""
    messages = weights @ V
    joined = messages.transpose(1, 2).contiguous().view(B, T, H * D)
    """[Codex] Compare after the same learned output projection. Different reduction orders can
        round differently even when the two attention implementations agree."""
    torch.testing.assert_close(attn.c_proj(joined), output, atol=1e-5, rtol=1e-5)

    print("First example, head 0. Rows ask, columns supply. Order: red dot is red")
    print(weights[0, 0])
    print("Weights at 'is' for both heads:", weights[0, :, 2, :])
    print("Manual attention matches CausalSelfAttention.forward.")


"""[Codex] Evaluation needs no derivatives. Inference mode avoids building the backward graph and
    retaining its intermediate tensors during these extra checks."""
@torch.inference_mode()
def check_predictions(model: GPT, x: Tensor) -> None:
    model.eval()
    """[Codex] Keep the hook for just one forward pass. It repeats all three projections and forms
        the full score table, and its assumptions would be wrong during cached decoding."""
    hook = model.transformer.h[0].attn.register_forward_hook(inspect_attention)
    logits: Tensor = model(x)
    hook.remove()
    print("Logits shape:", tuple(logits.shape))
    """[Codex] Index 2 is "is" in both rows. This softmax runs over the five possible next tokens.
        The earlier softmax ran over source positions within each head."""
    for row, prediction in zip(x, logits[:, 2].softmax(dim=-1)):
        prefix = " ".join(WORDS[i] for i in row[:3])
        print(f"{prefix} -> {WORDS[prediction.argmax()]} (p={prediction.max():.4f})")

    # [Codex] The answer is present in the fourth input column. Can 'is' see it?
    """[Codex] Clone before editing so the cache check still uses the original input.
        Compare all earlier logits because checking only the winning token could hide a small
        information leak."""
    changed = x.clone()
    changed[:, 3] = 4  # [Codex] replace the last color with a period
    torch.testing.assert_close(model(changed)[:, :3], logits[:, :3])
    print("Changing the future left the first three rows of logits unchanged.")

    # [Codex] Reuse keys and values for "red dot" or "blue dot", then feed just "is".
    c = model.config
    """[Codex] Preallocate two arrays of shape [layers,batch,capacity,KV heads,head width].
        This reserves space up front and avoids growing tensors by concatenation on every step."""
    cache = KVCache(batch_size=len(x), num_heads=c.n_kv_head, seq_len=c.sequence_len,
                    head_dim=c.n_embd // c.n_head, num_layers=c.n_layer,
                    device=x.device, dtype=torch.float32)
    """[Codex] Prefill writes positions 0 and 1. The slice 2:3 keeps a length-one time axis. Its
        only output row should match row 2 of the earlier full computation."""
    model(x[:, :2], kv_cache=cache)
    decoded = model(x[:, 2:3], kv_cache=cache)
    torch.testing.assert_close(decoded[:, 0], logits[:, 2], atol=1e-5, rtol=1e-5)
    print("Cached and full predictions agree at 'is'. Cache length:", cache.get_pos())


def main() -> None:
    """[Codex] A fixed seed makes repeated runs easier to compare. With these small matrices the
        work of coordinating CPU threads can exceed the arithmetic they would share."""
    """[me, GPT6.1 Terra] It means that splitting a small matrix calculation across multiple CPU threads can take more time to coordinate than the calculation itself takes.
        For each operation, PyTorch may need to distribute work among threads and wait for them to finish. With this tiny model, each thread has very 
        little arithmetic to do, so that overhead can outweigh the benefit of parallelism.
        torch.set_num_threads(1) avoids that overhead by using one thread for PyTorch’s CPU operations. For larger matrices, multiple threads are often faster."""
    torch.manual_seed(42)
    torch.set_num_threads(1)
    # [Codex] A five-entry dictionary lets us focus on the Transformer before learning BPE.
    rows = torch.tensor([[0, 2, 3, 0, 4], [1, 2, 3, 1, 4]])
    """[Codex] Shift each five-token row by one to create four supervised predictions in one pass.
        Slicing leaves gaps between rows, so make dense copies for the later flattening in the
        loss."""
    x: Tensor = rows[:, :-1].contiguous()
    y: Tensor = rows[:, 1:].contiguous()
    print("Inputs:", x, "Targets:", y, sep="\n")
    """[Codex] Two layers let us inspect both kinds of block. Layer 0 uses projected values alone
        and layer 1 also gets learned value embeddings. L gives both the full causal prefix."""
    config = GPTConfig(sequence_len=4, vocab_size=len(WORDS), n_layer=2,
                       n_head=2, n_kv_head=2, n_embd=32, window_pattern="L")
    model = GPT(config)
    """[Codex] Apply NanoChat's initialization explicitly. In particular, zero output projections
        let each residual branch start with a zero contribution."""
    model.init_weights()
    """[Codex] Use NanoChat's parameter groups so we can follow the same optimizer as the full
        trainer. These rates target a tiny repeated batch and omit the full learning-rate
        schedule."""
    optimizer = model.setup_optimizer(embedding_lr=0.004, unembedding_lr=0.002,
                                      matrix_lr=0.015, scalar_lr=0.03)
    attn = model.transformer.h[0].attn
    model.train()
    """[Codex] Reusing two examples isolates memorization from generalization and avoids disk I/O.
        One mean loss covers both rows and all four target positions per row."""
    for step in range(40):
        loss: Tensor = model(x, y)
        """[Codex] Autograd follows the forward graph backward and adds derivatives into each
            parameter's .grad buffer. No parameter has changed yet."""
        loss.backward()
        """[Codex] On pass one the zero output projection blocks the gradient to c_q, while c_proj
            itself gets a gradient. Inspect just a few updates because computing norms and
            printing cost time."""
        if step in (0, 1, 9, 39):
            assert attn.c_proj.weight.grad is not None and attn.c_q.weight.grad is not None
            print(f"Before update {step + 1:2d}  loss={loss.item():.5f}  "
                  f"||grad c_proj||={attn.c_proj.weight.grad.norm():.6f}  "
                  f"||grad c_q||={attn.c_q.weight.grad.norm():.6f}")
        """[Codex] Let the optimizer use the accumulated derivatives, then release the gradient
            references. Leaving them in place would add the next batch's gradients to this
            step's."""
        optimizer.step()
        model.zero_grad(set_to_none=True)

    check_predictions(model, x)

print("__name__:", __name__)

if __name__ == "__main__":
    main()
