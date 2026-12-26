"""Inspect next-token probabilities and complete a prompt with a base checkpoint."""

import argparse
import math

import torch

from nanochat.checkpoint_manager import load_model
from nanochat.engine import Engine


"""[Codex] The extra pass for inspecting logits and the decoding loop both run without a backward
    graph. This reduces memory even though eval mode is also set on the model."""
@torch.inference_mode()
def main() -> None:
    """[Codex] Keep the checkpoint identity fixed while changing prompt or sampling temperature.
        This isolates decoding choices from differences in the learned weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--device-type", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--model-tag", default="mac2")
    parser.add_argument("--step", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    """[Codex] Reject invalid temperatures before loading the checkpoint.
        Zero is a separate greedy case and never becomes a divisor in the sampler."""
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Temperature must be finite and nonnegative.")
    """[Codex] Load the matching architecture, weights and tokenizer once. Changing the device moves
        the model's computation, while tokenization and display still happen on the CPU."""
    device = torch.device(args.device_type)
    model, tok, _ = load_model("base", device, phase="eval",
                               model_tag=args.model_tag, step=args.step)
    """[Codex] Prefix the beginning-of-sequence ID used during training.
        Limit by token count because one word can span several pieces. The uncached smear
        operation needs at least two IDs."""
    ids: list[int] = tok.encode(args.prompt, prepend=tok.get_bos_token_id())
    if len(ids) < 2 or len(ids) >= model.config.sequence_len:
        parser.error("Use a nonempty prompt that leaves room in the training context.")
    print("Prompt IDs", ids)
    print("Pieces", [tok.decode([i]) for i in ids])

    """[Codex] Wrap the list to form a batch of one. The forward pass scores all T positions,
        allocating T*vocab logits even though only the last row predicts the next token."""
    logits: torch.Tensor = model(torch.tensor([ids], device=device))
    """[Codex] Normalize across the vocabulary only for that last position. This distribution is
        independent of the temperature used for the separate generation below."""
    p: torch.Tensor = logits[0, -1].softmax(dim=-1)
    print("Logits shape", tuple(logits.shape))
    print("Top five next tokens before temperature scaling")
    """[Codex] topk selects five candidates without sorting the whole vocabulary.
        Convert only those small results to Python lists. Reading a device tensor on the host may
        wait for pending GPU work."""
    probs, indices = p.topk(5)
    for prob, index in zip(probs.tolist(), indices.tolist()):
        print(f"{prob:.6f}  {tok.decode([index])!r}")

    """[Codex] Start the engine with a bounded cache and a fixed seed.
        For teaching clarity it processes the prompt again. A generator that needs no probability
        display can skip the earlier pass."""
    budget = min(24, model.config.sequence_len - len(ids))
    rows, _ = Engine(model, tok).generate_batch(
        ids, num_samples=1, max_tokens=budget, temperature=args.temperature, seed=42
    )
    """[Codex] The engine returns prompt plus completion. Decode the new IDs together so bytes split
        across neighboring tokens can form complete characters."""
    print("Continuation", repr(tok.decode(rows[0][len(ids):])))


if __name__ == "__main__":
    main()
