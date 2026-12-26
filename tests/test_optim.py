"""
Test the combined MuonAdamW optimizer (single rank, no process group).
The AdamW half is checked against torch.optim.AdamW as a reference;
the Muon half is checked behaviorally (determinism + convergence).

Requires a GPU (the fused kernels are compiled on first use, which
dominates the runtime of this file).

python -m pytest tests/test_optim.py -v
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import pytest
import torch

"""[Codex] Collection can run on a Mac. The compiled CUDA update tests need a compatible GPU and
    otherwise skip before allocating any test tensors."""
cuda_available = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not cuda_available, reason="optimizer tests require CUDA")

if cuda_available or TYPE_CHECKING:
    from nanochat.optim import MuonAdamW, ParamGroup

DEVICE = "cuda"

# keep shapes small and reuse them across tests so the fused kernels compile once
ADAMW_SMALL_SHAPE = (48,)        # numel < 1024 path
ADAMW_LARGE_SHAPE = (1024, 4)    # numel >= 1024 path
MUON_WIDE_SHAPE = (32, 64)
MUON_TALL_SHAPE = (64, 32)


def make_params_and_groups(
    seed: int = 1337,
    offset: float = 0.0,
    targets: list[torch.Tensor] | None = None,
) -> tuple[list[torch.nn.Parameter], list[ParamGroup]]:
    """The menagerie: small/large AdamW params, wide/tall Muon stacks."""
    """[Codex] A local generator produces the same starting tensors for a given seed.
        Adding a known offset lets us build a simple problem with an exact optimum."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    def rand(shape: tuple[int, ...]) -> torch.nn.Parameter:
        base = torch.randn(shape, generator=gen, device=DEVICE) * 0.05
        return torch.nn.Parameter(base + offset)
    params = [rand(ADAMW_SMALL_SHAPE), rand(ADAMW_LARGE_SHAPE)]
    params += [rand(MUON_WIDE_SHAPE) for _ in range(3)]
    params += [rand(MUON_TALL_SHAPE) for _ in range(2)]
    """[Codex] Group Muon matrices by shape so each group can be stacked for batched products.
        Wide and tall inputs exercise both orientations of the orthogonalization step."""
    groups: list[ParamGroup] = [
        dict(kind="adamw", params=params[0:1], lr=0.02, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        dict(kind="adamw", params=params[1:2], lr=0.02, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.0),
        dict(kind="muon", params=params[2:5], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0),
        dict(kind="muon", params=params[5:7], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0),
    ]
    return params, groups


class AdamWSettings(TypedDict):
    lr: float
    betas: tuple[float, float]
    eps: float
    weight_decay: float


def test_adamw_matches_torch_reference() -> None:
    """Our fused AdamW must agree with torch.optim.AdamW (both decoupled wd)."""
    hypers = AdamWSettings(lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    p_ours = torch.nn.Parameter(torch.randn(64, 32, device=DEVICE))
    p_ref = torch.nn.Parameter(p_ours.detach().clone())
    opt_ours = MuonAdamW([dict(kind="adamw", params=[p_ours], **hypers)])
    opt_ref = torch.optim.AdamW([p_ref], **hypers)
    """[Codex] Feed identical gradients into independent parameter copies.
        Several steps test the running moments and decay without spending time on a neural
        network forward or backward pass."""
    for step in range(10):
        grad = torch.randn(p_ours.shape, generator=torch.Generator(device=DEVICE).manual_seed(step), device=DEVICE)
        p_ours.grad = grad.clone()
        p_ref.grad = grad.clone()
        opt_ours.step()
        opt_ref.step()
    torch.testing.assert_close(p_ours, p_ref, rtol=1e-5, atol=1e-6)


def test_determinism() -> None:
    """Two identical runs must produce bitwise identical parameters."""
    """[Codex] Rebuild the optimizer so its state also starts fresh.
        Cloning final values preserves a snapshot for a bitwise comparison after the second run."""
    results = []
    for _ in range(2):
        params, groups = make_params_and_groups()
        opt = MuonAdamW(groups)
        for step in range(5):
            gen = torch.Generator(device=DEVICE).manual_seed(step)
            for p in params:
                p.grad = torch.randn(p.shape, generator=gen, device=DEVICE) * 0.01
            opt.step()
        results.append([p.detach().clone() for p in params])
    for pa, pb in zip(*results):
        assert torch.equal(pa, pb)


def test_convergence() -> None:
    """Optimizing distance-to-target must actually approach the target."""
    targets_params, _ = make_params_and_groups(seed=999)
    targets = [p.detach().clone() for p in targets_params]
    params, groups = make_params_and_groups(seed=999, offset=0.1) # start offset from the targets
    opt = MuonAdamW(groups)
    """[Codex] Measuring each distance with item() synchronizes the GPU. Do it only at the ends of
        the experiment and supply the quadratic loss gradient directly each step."""
    def distances() -> list[float]:
        return [(p.detach() - t).norm().item() for p, t in zip(params, targets)]
    initial = distances()
    for _ in range(50):
        for p, t in zip(params, targets):
            p.grad = 2 * (p.detach() - t) # gradient of ||p - t||^2
        opt.step()
    final = distances()
    for i, (d0, d1) in enumerate(zip(initial, final)):
        assert d1 < 0.5 * d0, f"param {i} did not converge: {d0:.4f} -> {d1:.4f}"
        assert torch.isfinite(params[i]).all()


def test_muon_update_is_orthogonalized() -> None:
    """
    The very first Muon update (zero momentum state) of a full-rank gradient
    should be (near) semi-orthogonal after the polar iteration: its nonzero
    singular values land in a band around 1, rather than being spread out.
    """
    """[Codex] Starting at zero with unit learning rate and no decay makes the negative parameter
        equal to the first update. This isolates the transformation applied to a raw random
        gradient."""
    p = torch.nn.Parameter(torch.zeros(MUON_WIDE_SHAPE, device=DEVICE))
    group = dict(kind="muon", params=[p], lr=1.0, momentum=0.0, ns_steps=5, beta2=1.0, weight_decay=0.0)
    opt = MuonAdamW([group])
    p.grad = torch.randn(p.shape, generator=torch.Generator(device=DEVICE).manual_seed(0), device=DEVICE)
    opt.step()
    # with lr=1, wd=0: p_new = -update, so the update is just -p
    """[Codex] Singular values measure stretch along independent directions. Their ratio ignores
        overall scale. The decomposition is costly, so use it here on one small matrix."""
    svals = torch.linalg.svdvals(-p.detach().float())
    # NorMuon variance reduction rescales the magnitude, so normalize by the mean
    svals = svals / svals.mean()
    assert svals.max() / svals.min() < 4.0, f"update far from semi-orthogonal: {svals}"
