# NOTE: comments tagged "[AI]" were added later to explain the code; untagged comments are the original ones.
"""
Test the combined MuonAdamW optimizer (single rank, no process group).
The AdamW half is checked against torch.optim.AdamW as a reference;
the Muon half is checked behaviorally (determinism + convergence).

Requires a GPU (the fused kernels are compiled on first use, which
dominates the runtime of this file).

python -m pytest tests/test_optim.py -v
"""

# [AI] BACKGROUND: an optimizer turns gradients into parameter updates. nanochat's MuonAdamW combines two:
# [AI]   - AdamW: the standard adaptive optimizer (keeps running averages of the gradient and its square, with
# [AI]     decoupled weight decay). Used for embeddings, the output head and small scalars.
# [AI]   - Muon: for the 2D weight matrices inside Transformer blocks. It takes momentum-averaged gradients and
# [AI]     "orthogonalizes" them (pushes the update matrix toward one whose singular values are all ~1) with a
# [AI]     few cheap matrix-multiplication iterations, so every direction of a weight matrix is updated at a
# [AI]     comparable rate.
# [AI] Each parameter group in the optimizer carries kind="adamw" or kind="muon" plus its hyperparameters.
# [AI] The step functions are written with torch.compile into fused GPU kernels, hence these tests need CUDA.
import pytest
import torch

# [AI] Skip the entire module (rather than fail) on machines without a GPU, e.g. laptops/CI without CUDA.
cuda_available = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not cuda_available, reason="optimizer tests require CUDA")

if cuda_available:
    from nanochat.optim import MuonAdamW

DEVICE = "cuda"

# keep shapes small and reuse them across tests so the fused kernels compile once
# [AI] (torch.compile specializes on tensor shapes, so reusing a few shapes avoids repeated recompiles.)
# [AI] The optimizer treats tiny tensors (< 1024 elements) and larger ones through different code paths (in the
# [AI] distributed case: all-reduce of full tensors vs. sharded reduce-scatter), so tests cover one of each.
# [AI] Muon needs 2D matrices; wide (rows < cols) and tall (rows > cols) take different orientations in the
# [AI] polar iteration, so both are covered.
ADAMW_SMALL_SHAPE = (48,)        # numel < 1024 path
ADAMW_LARGE_SHAPE = (1024, 4)    # numel >= 1024 path
MUON_WIDE_SHAPE = (32, 64)
MUON_TALL_SHAPE = (64, 32)


# [AI] Test helper: builds a fixed, seeded set of parameters and the matching optimizer param groups. Groups of
# [AI] same-shaped Muon params are stacked together by the optimizer for efficiency, hence 3 wide and 2 tall
# [AI] matrices. Fixed seeds make runs reproducible; `offset` shifts all values (used to start away from a target).
def make_params_and_groups(seed=1337, offset=0.0, targets=None):
    """The menagerie: small/large AdamW params, wide/tall Muon stacks."""
    # [AI] a private, seeded GPU random generator, so results don't depend on global RNG state
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    def rand(shape):
        base = torch.randn(shape, generator=gen, device=DEVICE) * 0.05
        return torch.nn.Parameter(base + offset)
    params = [rand(ADAMW_SMALL_SHAPE), rand(ADAMW_LARGE_SHAPE)]
    params += [rand(MUON_WIDE_SHAPE) for _ in range(3)]
    params += [rand(MUON_TALL_SHAPE) for _ in range(2)]
    groups = [
        # [AI] AdamW hypers: betas = decay rates for the running averages of gradient / squared gradient;
        # [AI] eps avoids division by zero. Muon hypers: momentum = gradient averaging, ns_steps = number of
        # [AI] polar-iteration (orthogonalization) steps, beta2 = decay of the variance-reduction statistic.
        dict(kind="adamw", params=params[0:1], lr=0.02, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        dict(kind="adamw", params=params[1:2], lr=0.02, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.0),
        dict(kind="muon", params=params[2:5], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0),
        dict(kind="muon", params=params[5:7], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=0.0),
    ]
    return params, groups


# [AI] Correctness oracle: our fused, compiled AdamW must produce the same parameters as PyTorch's reference
# [AI] torch.optim.AdamW given identical gradients and hyperparameters (10 steps from identical starts). Both use
# [AI] decoupled weight decay (decay applied to the weights, not folded into the gradient). Tolerances allow for
# [AI] float rounding differences, not for algorithmic ones. A mismatch would mean subtly wrong training.
def test_adamw_matches_torch_reference():
    """Our fused AdamW must agree with torch.optim.AdamW (both decoupled wd)."""
    hypers = dict(lr=0.01, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    p_ours = torch.nn.Parameter(torch.randn(64, 32, device=DEVICE))
    p_ref = torch.nn.Parameter(p_ours.detach().clone())
    opt_ours = MuonAdamW([dict(kind="adamw", params=[p_ours], **hypers)])
    opt_ref = torch.optim.AdamW([p_ref], **hypers)
    for step in range(10):
        grad = torch.randn(p_ours.shape, generator=torch.Generator(device=DEVICE).manual_seed(step), device=DEVICE)
        p_ours.grad = grad.clone()
        p_ref.grad = grad.clone()
        opt_ours.step()
        opt_ref.step()
    torch.testing.assert_close(p_ours, p_ref, rtol=1e-5, atol=1e-6)


# [AI] Reproducibility: with identical init and identical gradients, two optimizer runs must agree EXACTLY
# [AI] (torch.equal, bit for bit), not just approximately. This guards against nondeterminism in the fused
# [AI] kernels / stacking logic, which would make experiments impossible to repeat or debug.
def test_determinism():
    """Two identical runs must produce bitwise identical parameters."""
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


# [AI] End-to-end sanity for ALL param types: minimize f(p) = ||p - target||^2, whose gradient is 2(p - target),
# [AI] starting from a point offset from the target. After 50 steps every parameter (AdamW and Muon alike) should
# [AI] be at least 2x closer to the target and stay finite (no NaN/inf). This catches sign errors and broken
# [AI] learning-rate / update scaling that the bitwise-determinism test cannot see.
def test_convergence():
    """Optimizing distance-to-target must actually approach the target."""
    targets_params, _ = make_params_and_groups(seed=999)
    targets = [p.detach().clone() for p in targets_params]
    params, groups = make_params_and_groups(seed=999, offset=0.1) # start offset from the targets
    opt = MuonAdamW(groups)
    def distances():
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


# [AI] Muon has no simple reference implementation, so we test its defining property directly. With lr=1,
# [AI] momentum=0, weight_decay=0 and zero-initialised parameters, one step makes p == -update, so we can read the
# [AI] update off the parameter. A gradient from a random (full-rank) matrix has widely spread singular values;
# [AI] after orthogonalization they should be bunched near 1 (their max/min ratio under 4). The iteration is
# [AI] deliberately approximate (not an exact SVD), and the NorMuon variance reduction rescales magnitudes,
# [AI] hence the loose band and normalizing by the mean singular value.
def test_muon_update_is_orthogonalized():
    """
    The very first Muon update (zero momentum state) of a full-rank gradient
    should be (near) semi-orthogonal after the polar iteration: its nonzero
    singular values land in a band around 1, rather than being spread out.
    """
    p = torch.nn.Parameter(torch.zeros(MUON_WIDE_SHAPE, device=DEVICE))
    group = dict(kind="muon", params=[p], lr=1.0, momentum=0.0, ns_steps=5, beta2=1.0, weight_decay=0.0)
    opt = MuonAdamW([group])
    p.grad = torch.randn(p.shape, generator=torch.Generator(device=DEVICE).manual_seed(0), device=DEVICE)
    opt.step()
    # with lr=1, wd=0: p_new = -update, so the update is just -p
    svals = torch.linalg.svdvals(-p.detach().float())
    # NorMuon variance reduction rescales the magnitude, so normalize by the mean
    svals = svals / svals.mean()
    assert svals.max() / svals.min() < 4.0, f"update far from semi-orthogonal: {svals}"
