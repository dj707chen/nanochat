"""Memorize two conversations with the tutorial's mac2 checkpoint on CPU."""

from dataclasses import asdict
from pathlib import Path

import torch

from nanochat.checkpoint_manager import load_model, save_checkpoint
from nanochat.common import get_base_dir


def make_example(tok, color):
    conversation = {"messages": [
        {"role": "user", "content": f"What color is the {color} dot?"},
        {"role": "assistant", "content": color},
    ]}
    ids, mask = tok.render_conversation(conversation)
    x = torch.tensor([ids[:-1]])
    y = torch.tensor([ids[1:]])
    y[torch.tensor([mask[1:]]) == 0] = -1
    print("Supervised tokens:", [tok.decode([i]) for i in y[0].tolist() if i != -1])
    return x, y


def main():
    torch.set_num_threads(1)
    model, tok, _ = load_model("base", torch.device("cpu"), phase="train",
                               model_tag="mac2", step=20)
    examples = [make_example(tok, color) for color in ("red", "blue")]
    # Keep the experiment small. The full chat_sft script packs many examples
    # per batch and uses NanoChat's mixed Muon/AdamW optimizer.
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    steps = 40
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.stack([model(x, y) for x, y in examples]).mean()
        loss.backward()
        optimizer.step()
        if step in (0, 9, steps - 1):
            print(f"Before update {step + 1:2d}  loss={loss.item():.5f}")

    # Save a separate inference checkpoint. Leave the base weights intact.
    path = Path(get_base_dir()) / "chatsft_checkpoints" / "dots"
    meta = {"step": steps, "model_config": asdict(model.config)}
    save_checkpoint(path, steps, model.state_dict(), None, meta)


if __name__ == "__main__":
    main()
