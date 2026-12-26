"""Memorize two conversations with the tutorial's mac2 checkpoint on CPU."""

from dataclasses import asdict
from pathlib import Path

import torch

from nanochat.checkpoint_manager import load_model, save_checkpoint
from nanochat.common import get_base_dir
from nanochat.conversation import Conversation
from nanochat.tokenizer import RustBPETokenizer


def make_example(tok: RustBPETokenizer, color: str) -> tuple[torch.Tensor, torch.Tensor]:
    """[Codex] Change only the color between conversations.
        The model must use a clue from the user message to choose between the two replies."""
    conversation: Conversation = {"messages": [
        {"role": "user", "content": f"What color is the {color} dot?"},
        {"role": "assistant", "content": color},
    ]}
    """[Codex] Use the same role markers as the chat CLI.
        Each token has a flag saying whether predicting it is part of the supervised objective."""
    ids, mask = tok.render_conversation(conversation)
    """[Codex] Position t predicts token t+1. The outer brackets add a batch dimension of one, so
        examples of different lengths can run separately without padding."""
    x: torch.Tensor = torch.tensor([ids[:-1]])
    y: torch.Tensor = torch.tensor([ids[1:]])
    """[Codex] Shift the flags with the targets. Cross-entropy ignores -1, so the user text supplies
        context but the loss scores only the answer and its end marker. Masking does not skip
        the forward computation for prompt tokens."""
    y[torch.tensor([mask[1:]]) == 0] = -1
    print("Supervised tokens:", [tok.decode([i]) for i in y[0].tolist() if i != -1])
    return x, y


def main() -> None:
    """[Codex] These short sequences leave little work to divide among CPU threads.
        Reuse the learned base weights and vocabulary instead of starting with random embeddings."""
    torch.set_num_threads(1)
    model, tok, _ = load_model("base", torch.device("cpu"), phase="train",
                               model_tag="mac2", step=20)
    """[Codex] Tokenize the two fixed conversations once outside the loop.
        Repeating them is a test of whether the model can memorize and stop after the answer."""
    examples = [make_example(tok, color) for color in ("red", "blue")]
    """[Codex] Keep the experiment small. The full chat_sft script packs many examples
        per batch and uses NanoChat's mixed Muon/AdamW optimizer."""
    """[Codex] AdamW keeps a running mean and second moment per parameter. A single optimizer is
        convenient here, though its state takes more memory than the weights alone."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    steps = 40
    for step in range(steps):
        """[Codex] Release old gradients before the new backward pass.
            This avoids filling every existing buffer with zeros."""
        optimizer.zero_grad(set_to_none=True)
        """[Codex] Give each conversation equal weight even if one answer has more tokens.
            The two forward graphs stay live until backward. A larger run would pack examples or
            accumulate gradients in separate passes to control memory."""
        loss: torch.Tensor = torch.stack([model(x, y) for x, y in examples]).mean()
        """[Codex] Differentiate the joint loss once, then update the shared parameters.
            The loss printed below still measures the predictions from before this update."""
        loss.backward()
        optimizer.step()
        if step in (0, 9, steps - 1):
            print(f"Before update {step + 1:2d}  loss={loss.item():.5f}")

    # [Codex] Save a separate inference checkpoint. Leave the base weights intact.
    """[Codex] Store only what the inference loader needs.
        Passing None skips AdamW's moment tensors, saving disk space at the cost of losing the
        exact optimizer state for resuming."""
    path = Path(get_base_dir()) / "chatsft_checkpoints" / "dots"
    meta = {"step": steps, "model_config": asdict(model.config)}
    save_checkpoint(path, steps, model.state_dict(), None, meta)


if __name__ == "__main__":
    main()
