"""
Hands-on companion to tutorial/README.md: look inside the self-attention of nanochat's GPT.

Run from the repo root (the -m form is what makes `import nanochat` work):

    python -m tutorial.explore_attention                      # tiny random model, needs no data
    python -m tutorial.explore_attention --source base        # the base model you trained
    python -m tutorial.explore_attention --source sft --layer 2 --head 1 --text "The cat sat on the mat because it was warm."
    python -m tutorial.explore_attention --source base --plot attention.png   # needs matplotlib (uv sync --extra cpu --group dev)

Four experiments:
1) Q, K, V as a "soft dictionary lookup", with hand-made 2-D vectors.
2) The real q, k, v tensors from a nanochat forward pass, and a check that the attention
   library call computes exactly softmax(q k^T / sqrt(d) + causal_mask) v.
3) Rotary position embeddings (RoPE): the q.k score depends only on the relative distance.
4) Causality and the KV cache: future tokens never influence the past, which is why
   incremental decoding with cached keys/values reproduces the full forward pass.
"""

import argparse
import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TypedDict

import torch
from torch import Tensor
import torch.nn.functional as F

from nanochat.common import COMPUTE_DTYPE
from nanochat.engine import KVCache
from nanochat.flash_attention import flash_attn
from nanochat.gpt import GPT, GPTConfig, apply_rotary_emb

parser = argparse.ArgumentParser(description="Look inside nanochat's self-attention")
parser.add_argument("--source", type=str, default=None, choices=["base", "sft", "rl"], help="load a trained checkpoint (default: tiny random model)")
parser.add_argument("--text", type=str, default="The cat sat on the mat because it was warm.", help="text to run through a trained model")
parser.add_argument("--layer", type=int, default=-1, help="layer to inspect (default: last)")
parser.add_argument("--head", type=int, default=0, help="head whose attention matrix gets printed")
parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps"], help="cpu is plenty for these tiny inputs")
parser.add_argument("--plot", type=str, default=None, help="save heatmaps of every head in --layer to this PNG (needs matplotlib)")


def banner(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

# -----------------------------------------------------------------------------
# 1) Q, K, V with numbers small enough to check by hand

def toy_qkv() -> None:
    banner("1) Q, K, V as a soft dictionary lookup (hand-made 2-D vectors)")
    tokens = ["cat", "sat", "it"]
    # the two axes of this toy key/query space: [noun-ness, verb-ness]
    keys = torch.tensor([[2.0, 0.0],   # "cat" advertises: I am a noun
                         [0.0, 2.0],   # "sat" advertises: I am a verb
                         [1.0, 0.0]])  # "it"  advertises: I am noun-ish (a pronoun)
    values = torch.eye(3)  # one-hot "payloads", so the output shows the mixing weights directly
    query = torch.tensor([2.0, 0.0])  # "it" asks: which token is a noun?
    d = query.numel()
    scores: Tensor = keys @ query / math.sqrt(d)
    weights: Tensor = F.softmax(scores, dim=0)
    output = weights @ values
    print(f"query of 'it' = {query.tolist()}, d = {d}, so every score is divided by sqrt(d) = {math.sqrt(d):.3f}")
    print(f"{'token':>6} {'key':>12} {'q.k/sqrt(d)':>12} {'softmax':>8}")
    for token, key, score, weight in zip(tokens, keys, scores, weights):
        print(f"{token:>6} {str(key.tolist()):>12} {score.item():>12.3f} {weight.item():>8.3f}")
    mix = " + ".join(f"{w:.2f}*v_{token}" for token, w in zip(tokens, output.tolist()))
    print(f"output for 'it' = {mix}")
    print("=> 'it' reads mostly the value of 'cat': attention is a weighted average of values,")
    print("   with weights = softmax of how well each key matches the query.")

# -----------------------------------------------------------------------------
# 2) The real q, k, v inside nanochat

class AttentionCall(TypedDict):
    q: Tensor
    k: Tensor
    v: Tensor
    y: Tensor
    window: int


@contextmanager
def record_attention_calls() -> Iterator[list[AttentionCall]]:
    """Wrap flash_attn.flash_attn_func, which CausalSelfAttention.forward calls once per layer, to record its inputs and output."""
    calls: list[AttentionCall] = []
    original = flash_attn.flash_attn_func
    def recorder(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        causal: bool = False,
        window_size: tuple[int, int] = (-1, -1),
    ) -> Tensor:
        y = original(q, k, v, causal=causal, window_size=window_size)
        calls.append(AttentionCall(q=q, k=k, v=v, y=y, window=window_size[0]))
        return y
    flash_attn.flash_attn_func = recorder
    try:
        yield calls
    finally:
        flash_attn.flash_attn_func = original


def attention_by_hand(q: Tensor, k: Tensor, v: Tensor, window: int) -> tuple[Tensor, Tensor]:
    """The textbook formula softmax(q k^T / sqrt(d) + mask) v, on nanochat's (B, T, H, D) layout."""
    q, k, v = q.float(), k.float(), v.float()
    B, T, H, D = q.shape
    group = H // k.size(2)  # grouped-query attention: `group` query heads share one key/value head
    k = k.repeat_interleave(group, dim=2)
    v = v.repeat_interleave(group, dim=2)
    scores = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(D)  # (B, H, T, T): query position t vs key position s
    t = torch.arange(T, device=q.device)
    visible = t[None, :] <= t[:, None]  # causal: query t may only look at keys s <= t
    if 0 <= window < T:
        visible &= (t[:, None] - t[None, :]) <= window  # sliding window: only the most recent `window` keys
    scores = scores.masked_fill(~visible, float("-inf"))
    weights = scores.softmax(dim=-1)  # each row sums to 1
    y = torch.einsum("bhts,bshd->bthd", weights, v)
    return y, weights


def print_attention_matrix(weights: Tensor, labels: list[str], max_tokens: int = 16) -> None:
    """weights: (T, T) for one head. Row = the query token, columns = the key tokens it can see."""
    T = min(len(labels), max_tokens)
    print(" " * 18 + "".join(f"{j:>6}" for j in range(T)))
    for i in range(T):
        cells = "".join(f"{weights[i, j].item():>6.2f}" if j <= i else " " * 6 for j in range(T))
        print(f"{i:>3} {labels[i][:14]:>14}" + cells)
    if len(labels) > max_tokens:
        print(f"    ... (showing the first {max_tokens} of {len(labels)} tokens)")


def summarize_heads(weights: Tensor) -> None:
    """weights: (H, T, T). Average attention each head pays to the first token, the previous token, and itself."""
    H, T, _ = weights.shape
    if T < 3:
        return
    t = torch.arange(2, T)  # skip t=0,1 where "first" and "previous" coincide
    print("average attention per head (over query positions 2..T-1):")
    for h in range(H):
        w = weights[h]
        first, prev, itself = w[t, 0].mean().item(), w[t, t - 1].mean().item(), w[t, t].mean().item()
        print(f"  head {h:>2}: first token {first:.2f} | previous token {prev:.2f} | itself {itself:.2f}")
    print("  (a head with a high 'previous token' share is a classic previous-token head; a high")
    print("   'first token' share is an attention sink: <|bos|> acts as a do-nothing default)")


def plot_heads(weights: Tensor, labels: list[str], layer: int, path: str) -> None:
    """Save one heatmap per head of the chosen layer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    H = weights.size(0)
    cols = min(H, 4)
    rows = math.ceil(H / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    for h, ax in enumerate(axes.flat):
        if h >= H:
            ax.axis("off")
            continue
        ax.imshow(weights[h].cpu(), cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title(f"layer {layer}, head {h}")
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.set_xlabel("key (attended-to) token")
        ax.set_ylabel("query token")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"saved attention heatmaps to {path}")


def inspect_real_attention(
    model: GPT,
    ids: Tensor,
    labels: list[str],
    layer: int,
    head: int,
    plot_path: str | None,
) -> None:
    cfg = model.config
    head_dim = cfg.n_embd // cfg.n_head
    banner(f"2) Inside nanochat: layer {layer} of {cfg.n_layer}")
    print(f"model: n_layer={cfg.n_layer}, n_head={cfg.n_head}, n_kv_head={cfg.n_kv_head}, n_embd={cfg.n_embd} -> head_dim={head_dim}")
    print(f"input: T={len(labels)} tokens: {' '.join(labels)}")
    with record_attention_calls() as calls:
        model(ids)
    call = calls[layer]
    q, k, v, y = call["q"], call["k"], call["v"], call["y"]
    print("attention inputs, layout (B, T, H, D) = (batch, time, heads, head_dim):")
    print(f"  q {tuple(q.shape)}   k {tuple(k.shape)}   v {tuple(v.shape)}   ->   y {tuple(y.shape)}")
    rms = q.float().pow(2).mean(dim=-1).sqrt()
    print(f"  RMS of every q vector: {rms.min().item():.3f}..{rms.max().item():.3f} (QK-norm makes it 1, then the code scales q and k by 1.2)")
    y_hand, weights = attention_by_hand(q, k, v, call["window"])
    diff = (y_hand - y.float()).abs().max().item()
    print(f"  max |softmax(q k^T/sqrt(d) + mask) v  -  library output| = {diff:.1e}  -> same computation")
    print(f"\nattention weights of head {head} (row = query token, columns = key tokens it can see):")
    print_attention_matrix(weights[0, head], labels)
    print()
    summarize_heads(weights[0])
    if plot_path:
        plot_heads(weights[0], labels, layer, plot_path)

# -----------------------------------------------------------------------------
# 3) RoPE makes the score depend on relative position

def rope_demo(model: GPT) -> None:
    banner("3) RoPE: the q.k score depends only on the distance between tokens")
    head_dim = model.config.n_embd // model.config.n_head
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(head_dim, generator=gen)
    k = torch.randn(head_dim, generator=gen)
    cos, sin = model.cos.float().cpu(), model.sin.float().cpu()  # (1, max_positions, 1, head_dim/2)
    def at(x: Tensor, pos: int) -> Tensor:
        """Rotate vector x as if its token sat at position `pos`."""
        return apply_rotary_emb(x.view(1, 1, 1, -1), cos[:, pos:pos + 1], sin[:, pos:pos + 1]).view(-1)
    print(f"no rotation: q.k = {(q @ k).item():+.4f} wherever the two tokens are")
    for m, n in [(5, 3), (60, 58), (600, 598), (5, 0), (600, 500)]:
        print(f"query at position {m:>3}, key at position {n:>3} (distance {m - n:>3}): q.k = {(at(q, m) @ at(k, n)).item():+.4f}")
    print("=> same distance, same score; a different distance changes the score.")

# -----------------------------------------------------------------------------
# 4) Causality and the KV cache

def causality_and_kv_cache(model: GPT, ids: Tensor) -> None:
    banner("4) Causality and the KV cache")
    cfg = model.config
    T = ids.size(1)
    full = model(ids)  # (1, T, vocab_size): next-token logits at every position, in one parallel pass
    changed = ids.clone()
    changed[0, -1] = (ids[0, -1] + 1) % cfg.vocab_size
    other = model(changed)
    past = (full[:, :-1] - other[:, :-1]).abs().max().item()
    last = (full[:, -1] - other[:, -1]).abs().max().item()
    print(f"replace the LAST token -> logits at earlier positions change by {past:.1e}, at the last position by {last:.1e}")
    print("=> no position can see the future (causal mask), so one forward pass trains all T predictions at once.")

    kv_cache = KVCache(batch_size=1, num_heads=cfg.n_kv_head, seq_len=T, head_dim=cfg.n_embd // cfg.n_head,
                       num_layers=cfg.n_layer, device=ids.device, dtype=COMPUTE_DTYPE)
    steps: list[Tensor] = [model(ids[:, t:t + 1], kv_cache=kv_cache)[:, -1] for t in range(T)]
    incremental = torch.stack(steps, dim=1)
    diff = (incremental - full).abs().max().item()
    print(f"feed the tokens one at a time with a KV cache -> max difference from the full pass: {diff:.1e}")
    print(f"the cache now holds keys of shape {tuple(kv_cache.k_cache.shape)} = (layers, batch, time, kv_heads, head_dim)")
    print("=> past keys/values never change, so generation computes them once and reuses them.")

# -----------------------------------------------------------------------------

def build_model(args: argparse.Namespace, device: torch.device) -> tuple[GPT, Tensor, list[str]]:
    if args.source is None:
        config = GPTConfig(sequence_len=64, vocab_size=1024, n_layer=4, n_head=4, n_kv_head=4, n_embd=128, window_pattern="L")
        model = GPT(config)
        model.init_weights()
        model.to(device)
        gen = torch.Generator().manual_seed(1337)
        ids = torch.randint(0, config.vocab_size, (1, 10), generator=gen)
        labels = [f"tok{i}" for i in ids[0].tolist()]
        print("\n(using a tiny randomly initialized model: the attention patterns below are noise,")
        print(" but every mechanism is real. Train a model and rerun with --source base to see learned patterns.)")
        return model, ids.to(device), labels
    from nanochat.checkpoint_manager import load_model
    try:
        model, tokenizer, _ = load_model(args.source, device, phase="eval")
    except FileNotFoundError as e:
        raise SystemExit(f"No '{args.source}' checkpoint found ({e}). Train one first (tutorial Part 2) or omit --source.")
    ids = tokenizer.encode(args.text, prepend=tokenizer.get_bos_token_id())
    labels = [repr(tokenizer.decode([i])) for i in ids]
    return model, torch.tensor([ids], device=device), labels


def main() -> None:
    args = parser.parse_args()
    torch.manual_seed(0)
    device = torch.device(args.device)
    toy_qkv()
    model, ids, labels = build_model(args, device)
    layer = args.layer % model.config.n_layer
    head = args.head % model.config.n_head
    inspect_real_attention(model, ids, labels, layer, head, args.plot)
    rope_demo(model)
    causality_and_kv_cache(model, ids)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
