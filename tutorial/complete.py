"""Inspect next-token probabilities and complete a prompt with a base checkpoint."""

import argparse
import math

import torch

from nanochat.checkpoint_manager import load_model
from nanochat.engine import Engine


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--device-type", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--model-tag", default="mac2")
    parser.add_argument("--step", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Temperature must be finite and nonnegative.")
    device = torch.device(args.device_type)
    model, tok, _ = load_model("base", device, phase="eval",
                               model_tag=args.model_tag, step=args.step)
    ids = tok.encode(args.prompt, prepend=tok.get_bos_token_id())
    if len(ids) < 2 or len(ids) >= model.config.sequence_len:
        parser.error("Use a nonempty prompt that leaves room in the training context.")
    print("Prompt IDs", ids)
    print("Pieces", [tok.decode([i]) for i in ids])

    # Inspect one prediction. The uncached path needs at least two input IDs.
    logits = model(torch.tensor([ids], device=device))
    p = logits[0, -1].softmax(dim=-1)
    print("Logits shape", tuple(logits.shape))
    print("Top five next tokens before temperature scaling")
    probs, indices = p.topk(5)
    for prob, index in zip(probs.tolist(), indices.tolist()):
        print(f"{prob:.6f}  {tok.decode([index])!r}")

    # Start a fresh, cached generation. The returned row includes the prompt.
    budget = min(24, model.config.sequence_len - len(ids))
    rows, _ = Engine(model, tok).generate_batch(
        ids, num_samples=1, max_tokens=budget, temperature=args.temperature, seed=42
    )
    print("Continuation", repr(tok.decode(rows[0][len(ids):])))


if __name__ == "__main__":
    main()
