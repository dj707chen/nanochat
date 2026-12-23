"""Platform and device selection for the Apple silicon build."""

import platform
import runpy
import sys

import pytest
import torch

import nanochat
from nanochat.common import compute_init


@pytest.mark.parametrize(("system", "machine"), [("darwin", "x86_64"), ("linux", "arm64")])
def test_requires_native_apple_silicon(monkeypatch, system, machine):
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    with pytest.raises(RuntimeError, match="Apple silicon"):
        runpy.run_path(nanochat.__file__)


def test_mps_is_default():
    assert compute_init().type == "mps"


def test_cpu_requires_explicit_selection(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="MPS"):
        compute_init()
    assert compute_init("cpu").type == "cpu"
    with pytest.raises(ValueError, match="Unsupported device"):
        compute_init("other")


def test_checkpoint_resumes_on_mps(tmp_path):
    """A restored model and optimizer must produce the same next update."""
    from nanochat.checkpoint_manager import load_checkpoint, save_checkpoint
    from nanochat.gpt import GPT, GPTConfig

    device = compute_init()
    config = GPTConfig(sequence_len=16, vocab_size=64, n_layer=2, n_embd=64, n_head=2, n_kv_head=2)
    model = GPT(config).to(device)
    model.init_weights()
    optimizer = model.setup_optimizer()
    tokens = torch.randint(64, (2, 17), device=device)

    def update(model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        loss = model(tokens[:, :-1], tokens[:, 1:])
        assert loss.isfinite()
        loss.backward()
        optimizer.step()

    update(model, optimizer)
    save_checkpoint(tmp_path, 1, model.state_dict(), optimizer.state_dict(), {"step": 1})
    weights, state, meta = load_checkpoint(tmp_path, 1, device, load_optimizer=True)
    assert meta["step"] == 1
    restored = GPT(config).to(device)
    restored.init_weights()
    restored.load_state_dict(weights)
    restored_optimizer = restored.setup_optimizer()
    restored_optimizer.load_state_dict(state)
    update(model, optimizer)
    update(restored, restored_optimizer)
    for expected, actual in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(actual, expected)
