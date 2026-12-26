# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
A nice and efficient mixed AdamW/Muon Combined Optimizer.
Usually the embeddings and scalars go into AdamW, and the matrix parameters go into Muon.
The same class handles both single GPU and distributed training: when there is no
multi-rank process group, the communication ops are simply skipped and every rank
(i.e. the only rank) owns all of the parameters.

Adapted from: https://github.com/KellerJordan/modded-nanogpt
Further contributions from @karpathy and @chrisjmccormick.
"""

"""
[AI] OVERVIEW FOR NEWCOMERS
An "optimizer" takes the gradient of the loss w.r.t. each parameter (computed by backprop) and decides how
to nudge the parameter to lower the loss. This file implements two update rules in one class:
  - AdamW: a per-element adaptive rule. Used for embeddings, scalars and other non-matrix parameters.
  - Muon: a rule specialised for 2D weight matrices (the big Linear layers in a Transformer). It
    "orthogonalizes" each update matrix so that all directions are updated with similar strength.
On top of that, `MuonAdamW` handles multi-GPU training: it averages gradients across GPUs and splits
(shards) the optimizer state between GPUs so each GPU stores only a fraction of it (ZeRO-2 style).
"""

import torch
import torch.distributed as dist
from torch import Tensor
# [AI] COMPUTE_DTYPE is the low-precision dtype used for matmuls (typically bf16; see nanochat/common.py).
from nanochat.common import COMPUTE_DTYPE

# -----------------------------------------------------------------------------
# [AI] CONCEPT: AdamW keeps two running averages per parameter element: the mean of the gradient (1st moment,
# [AI] "momentum") and the mean of the squared gradient (2nd moment). The update is momentum / sqrt(2nd moment),
# [AI] so elements with consistently large gradients take smaller steps (adaptive per-element learning rate).
# [AI] "W" = weight decay is *decoupled*: it shrinks weights directly rather than being added to the gradient.
"""
Good old AdamW optimizer, fused kernel.
https://arxiv.org/abs/1711.05101
"""

"""
[AI] PERFORMANCE: torch.compile fuses the whole elementwise chain below into (roughly) one GPU kernel, so
each tensor is read/written from memory once instead of once per op (these ops are memory-bandwidth bound).
dynamic=False: compile for exact shapes (one specialisation per distinct param shape);
fullgraph=True: error out instead of silently falling back to Python if something can't be compiled.
"""
@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(
    p: Tensor,              # (32768, 768) - parameter tensor
    grad: Tensor,           # (32768, 768) - gradient, same shape as p
    exp_avg: Tensor,        # (32768, 768) - first moment, same shape as p
    exp_avg_sq: Tensor,     # (32768, 768) - second moment, same shape as p
    step_t: Tensor,         # () - 0-D CPU tensor, step count
    lr_t: Tensor,           # () - 0-D CPU tensor, learning rate
    beta1_t: Tensor,        # () - 0-D CPU tensor, beta1
    beta2_t: Tensor,        # () - 0-D CPU tensor, beta2
    eps_t: Tensor,          # () - 0-D CPU tensor, epsilon
    wd_t: Tensor,           # () - 0-D CPU tensor, weight decay
) -> None:
    """
    Fused AdamW step: weight_decay -> momentum_update -> bias_correction -> param_update
    All in one compiled graph to eliminate Python overhead between ops.
    The 0-D CPU tensors avoid recompilation when hyperparameter values change.
    """
    # Some params (wte, value_embeds) are stored in bf16, so do the math in fp32 and
    # cast back at the end. MPS errors on mixed-dtype ops (CUDA promotes them), and
    # scalar arithmetic like 1 - beta2 loses all precision in bf16. compile fuses the casts.
    """
    [AI] (Note: .float() returns the same tensor if it is already fp32, so in that case the in-place ops
    below act directly on the real parameter/state; otherwise they act on temporary fp32 copies.)
    """
    p32 = p.float()
    exp_avg32 = exp_avg.float()
    exp_avg_sq32 = exp_avg_sq.float()
    grad32 = grad.float()
    # Weight decay (decoupled, applied before the update)
    # [AI] i.e. p <- p * (1 - lr * wd): multiplicative shrinkage toward zero, independent of the gradient.
    p32.mul_(1 - lr_t * wd_t)
    # Update running averages (lerp_ is cleaner and fuses well)
    """
    [AI] lerp_(x, w) computes self + w*(x - self), so this is the exponential moving average
      m <- beta1*m + (1-beta1)*g      and      v <- beta2*v + (1-beta2)*g^2
    """
    exp_avg32.lerp_(grad32, 1 - beta1_t)
    exp_avg_sq32.lerp_(grad32.square(), 1 - beta2_t)
    # Bias corrections
    """
    [AI] The moving averages start at zero, so early on they are biased toward 0 (after t steps the weights
    on the true average sum to 1 - beta^t, not 1). Dividing by (1 - beta^t) undoes this.
    step_t is a tensor (not a Python int) so its changing value does not trigger recompilation.
    """
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    # Compute update and apply
    """
    [AI] update = m_hat / (sqrt(v_hat) + eps); eps avoids division by ~0 for elements with tiny gradients.
    The 1/bias1 correction of m is folded into step_size to save one elementwise op.
    """
    denom = (exp_avg_sq32 / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p32.add_(exp_avg32 / denom, alpha=-step_size)
    # Write back (no-ops in the common case where everything is already fp32)
    # [AI] (state and params live on the GPU; copy_ into them keeps the originals' storage and dtype.)
    p.copy_(p32)
    exp_avg.copy_(exp_avg32)
    exp_avg_sq.copy_(exp_avg_sq32)

# -----------------------------------------------------------------------------
# [AI] CONCEPT (plain-language summary of Muon): a weight matrix W (out x in) maps vectors via W @ x. Raw
# [AI] gradients/momentum for such matrices tend to be dominated by a few directions (a few large singular
# [AI] values). Muon replaces the update matrix G = U S V^T by (approximately) U V^T, i.e. it sets all singular
# [AI] values to ~1, so every direction is updated equally strongly. Computing an SVD is slow, so we use a few
# [AI] iterations of a matrix polynomial that needs only matmuls (fast on tensor cores, and stable in bf16).
"""
Muon optimizer adapted and simplified from modded-nanogpt.
https://github.com/KellerJordan/modded-nanogpt

Background:
Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
zero even beyond the point where the iteration no longer converges all the way to one everywhere
on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
performance at all relative to UV^T, where USV^T = G is the SVD.

Here, an alternative to Newton-Schulz iteration with potentially better convergence properties:
Polar Express Sign Method for orthogonalization.
https://arxiv.org/pdf/2505.16932
by Noah Amsel, David Persson, Christopher Musco, Robert M. Gower.

NorMuon variance reduction: per-neuron/column adaptive learning rate that normalizes
update scales after orthogonalization (Muon's output has non-uniform scales across neurons).
https://arxiv.org/pdf/2510.05491

Two more (very) slight and optional improvements:
1) MuonEq row equilibration: rescale each row to the mean row norm so the spectrum
entering orthogonalization is better conditioned (https://arxiv.org/abs/2603.28254)
2) Muon+ renormalization: snap the Frobenius norm to sqrt(min(m, n)), the norm of an exactly
semi-orthogonal matrix, correcting for under-convergence of the polar iteration (https://arxiv.org/abs/2602.21545)

Some of the changes in nanochat implementation:
- Uses a simpler, more general approach to parameter grouping and stacking
- Uses a single fused kernel for the momentum -> polar_express -> variance_reduction -> update step
- Makes no assumptions about model architecture (e.g. that attention weights are fused into QKVO format)
"""

# Coefficients for Polar Express (computed for num_iters=5, safety_factor=2e-2, cushion=2)
# From https://arxiv.org/pdf/2505.16932
"""
[AI] Each tuple (a, b, c) defines one iteration X <- a*X + b*X(X^T X) + c*X(X^T X)^2, an odd matrix
polynomial applied to the singular values (s <- a*s + b*s^3 + c*s^5) that pushes them toward 1. Using a
different (a, b, c) per step (rather than one fixed set) is what makes it converge faster. These are
precomputed magic numbers, not hyperparameters to tune; ns_steps selects how many of them are used.
"""
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


"""
[AI] The Muon update for one *stack* of K same-shaped matrices at once. Batched matmuls (the leading dim K is
a batch dim) keep the GPU busy with a few big kernels instead of K small ones. Compiled as one graph
so momentum, orthogonalization, normalization and the parameter update are fused where possible;
hyperparameters are 0-D CPU tensors so changing them (e.g. LR schedule) does not cause recompilation.
"""
@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(
    stacked_grads: Tensor,          # (12, 768, 3072) - stacked gradients
    stacked_params: Tensor,         # (12, 768, 3072) - stacked parameters
    momentum_buffer: Tensor,        # (12, 768, 3072) - first moment buffer
    second_momentum_buffer: Tensor, # (12, 768, 1) or (12, 1, 3072) - factored second moment
    momentum_t: Tensor,             # () - 0-D CPU tensor, momentum coefficient
    lr_t: Tensor,                   # () - 0-D CPU tensor, learning rate
    wd_t: Tensor,                   # () - 0-D CPU tensor, weight decay
    beta2_t: Tensor,                # () - 0-D CPU tensor, beta2 for second moment
    ns_steps: int,                  # 5 - number of Newton-Schulz/Polar Express iterations
    red_dim: int,                   # -1 or -2 - reduction dimension for variance
) -> None:
    """
    Fused Muon step: momentum -> polar_express -> variance_reduction -> cautious_update
    All in one compiled graph to eliminate Python overhead between ops.
    Some of the constants are 0-D CPU tensors to avoid recompilation when values change.
    """

    # Nesterov momentum
    """
    [AI] Step 1: buf <- mom*buf + (1-mom)*grad (EMA of gradients: smooths noise across steps).
    Step 2 (Nesterov "look-ahead"): g = (1-mom)*grad + mom*buf, i.e. blend the fresh gradient with the
    updated buffer. Note: lerp_ writes into stacked_grads in place, so the gradient copy is overwritten
    (fine: it is a scratch copy made in _reduce_muon, not the original p.grad).
    """
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)

    # Cast to bf16 for speed when available; skip cast otherwise (fp16 is unstable here due to limited exponent range)
    """
    [AI] PERFORMANCE: the orthogonalization below is ~all matmuls (the dominant cost of Muon); bf16 matmuls
    run on tensor cores and halve memory traffic. bf16 keeps fp32's exponent range, hence its stability.
    """
    X = g.bfloat16() if COMPUTE_DTYPE == torch.bfloat16 else g

    # MuonEq row equilibration: rescale each row to the mean row norm so the spectrum entering orthogonalization is better conditioned
    """
    [AI] Shapes: X is (K, m, n). Frobenius norm over the last two dims -> (K, 1, 1); dividing by sqrt(m) gives
    the RMS of the row norms. Each row is then rescaled to exactly that norm (row_norm: (K, m, 1)), so
    rows end up with equal length while the total Frobenius norm is preserved. Norms are computed in fp32
    for accuracy; clamp_min avoids dividing by zero for all-zero rows.
    """
    target = X.float().norm(dim=(-2, -1), keepdim=True) / (X.size(-2) ** 0.5)
    row_norm = X.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    X = X * (target / row_norm).to(X.dtype)

    # Polar Express orthogonalization: replace each update with the nearest orthogonal matrix
    """
    [AI] Pre-normalize so the largest singular value is <= 1 (the polynomial iteration only converges for
    singular values in a bounded range). Frobenius norm >= spectral norm, so dividing by it guarantees this;
    the 1.01 factor adds a small safety margin and 1e-6 avoids division by zero.
    """
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    """
    [AI] Each iteration: A = Gram matrix, B = b*A + c*A@A (matrix polynomial), then X <- a*X + X@B (tall)
    or a*X + B@X (wide), which applies the odd polynomial a*s + b*s^3 + c*s^5 to X's singular values.
    We always form the Gram matrix on the *smaller* side so A is (min(m,n) x min(m,n)): for tall matrices
    (m > n) use X^T X (n x n); for wide matrices use X X^T (m x m). Both give the same result
    mathematically (the polynomial in X^T X applied on the right equals the one in X X^T on the left),
    but the smaller Gram matrix makes the two A-related matmuls cheaper.
    """
    if g.size(-2) > g.size(-1): # Tall matrix
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else: # Wide matrix (original math)
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    # [AI] (After ns_steps iterations X ~ U S' V^T with all singular values S' near 1: the "orthogonalized" update.)
    # Cast back to the param dtype (MPS errors on the mixed-dtype ops below when X is bf16)
    g = X.to(stacked_params.dtype)

    # Muon+ renormalization: snap Frobenius norm to sqrt(min(m, n))
    """
    [AI] An m x n matrix with min(m,n) singular values all equal to 1 has Frobenius norm sqrt(min(m,n)).
    Rescaling to that norm compensates for singular values that did not fully reach 1 after few iterations.
    """
    target_norm = min(g.size(-2), g.size(-1)) ** 0.5
    current_norm = g.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    g = g * (target_norm / current_norm).to(g.dtype)

    # Variance reduction
    """
    [AI] (This is the NorMuon-style step.) Idea: Adam-like per-neuron normalization applied *after* orthogonalization. For tall/square matrices
    (red_dim=-1) we keep one statistic per row -> v_mean has shape (K, m, 1); for wide ones (red_dim=-2)
    one per column -> (K, 1, n). The statistic is the mean of squared entries along red_dim, and a running
    EMA of it (second_momentum_buffer) is kept across steps, like Adam's second moment but per neuron.
    """
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    # [AI] v_norm = Frobenius norm of g before rescaling (sum of v_mean * count = sum of all squared entries).
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    # [AI] step_size = 1/sqrt(EMA of variance): per-neuron scale (Adam-style). clamp_min guards against 1/0.
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    """
    [AI] Re-measure the Frobenius norm *after* applying step_size (without materialising the scaled g), then
    fold in a correction so the total norm of the update equals v_norm again: the per-neuron scales only
    redistribute update magnitude between neurons, they don't change the overall step size.
    """
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)

    # Cautious weight decay + parameter update
    """
    [AI] "Cautious": decay is applied only where it agrees with the update direction. The step is p -= lr*g,
    so when g and p have the same sign the step already shrinks |p|, and weight decay (also shrinking
    |p|) is allowed (mask=True); where they disagree the decay is skipped. Update is
      p <- p - lr*g - lr*wd*p*mask
    sub_ modifies the parameter stack in place (stacked_owned is later copied back to the real params).
    """
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)

# -----------------------------------------------------------------------------

"""
[AI] GLOSSARY for the distributed parts below:
  rank / world_size: index of this GPU process / total number of GPU processes.
  all_reduce: every rank contributes a tensor and every rank receives the (here: averaged) result.
  reduce_scatter: like all_reduce, but each rank receives only its own 1/world_size slice of the result.
  all_gather: each rank contributes a slice and every rank receives the concatenation of all slices.
  (reduce_scatter followed by all_gather is the standard decomposition of all_reduce; sharding the
  optimizer step in between means each rank only does 1/world_size of the update work and holds only
  1/world_size of the optimizer state.)
  async_op=True returns immediately with a handle; the NCCL op runs on a separate stream so communication
  can overlap with other computation until we call .wait() on the future.
"""
class MuonAdamW(torch.optim.Optimizer):
    """
    Combined optimizer: Muon for 2D matrix params, AdamW for others.

    AdamW - Fused AdamW optimizer step.

    Muon - MomentUm Orthogonalized by Newton-schulz
    https://kellerjordan.github.io/posts/muon/

    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration, which has
    the advantage that it can be stably run in bfloat16 on the GPU.

    Some warnings:
    - The Muon optimizer should not be used for the embedding layer, the final fully connected layer,
    or any {0,1}-D parameters; those should all be optimized by a standard method (e.g., AdamW).
    - To use it with 4D convolutional filters, it works well to just flatten their last 3 dimensions.

    The same class covers single GPU and distributed training. In the distributed setting
    (a multi-rank process group is initialized), gradients are synchronized here in the
    optimizer (nanochat does not use DDP) and optimizer states are sharded across ranks
    (ZeRO-2 style). On a single rank, all communication is skipped and the rank owns all
    parameters, so the sharded code paths degenerate to plain full-tensor updates.

    Design Goals:
    - Overlap communication with computation (async ops)
    - Minimize memory by sharding optimizer states across ranks (ZeRO-2 style)
    - Batch small tensors into single comm ops where possible

    Communication Pattern (3-phase async):
    We use a 3-phase structure to maximize overlap between communication and compute:

        Phase 1: Launch all async reduce ops
            - Kick off all reduce_scatter/all_reduce operations
            - Don't wait - let them run in background while we continue

        Phase 2: Wait for reduces, compute updates, launch gathers
            - For each group: wait for its reduce, compute the update, launch gather
            - By processing groups in order, earlier gathers run while later computes happen

        Phase 3: Wait for gathers, copy back
            - Wait for all gathers to complete
            - Copy updated params back to original tensors (Muon only)

    AdamW Communication (ZeRO-2 style):
    - Small params (<1024 elements): all_reduce gradients, update full param on each rank.
      Optimizer state is replicated but these params are tiny (scalars, biases).
    - Large params: reduce_scatter gradients so each rank gets 1/N of the grad, update
      only that slice, then all_gather the updated slices. Optimizer state (exp_avg,
      exp_avg_sq) is sharded - each rank only stores state for its slice.
      Requires param.shape[0] divisible by world_size.

    Muon Communication (stacked + chunked):
    - All params in a Muon group must have the same shape (caller's responsibility).
    - Stack all K params into a single (K, *shape) tensor for efficient comm.
    - Divide K params across N ranks: each rank "owns" ceil(K/N) params.
    - reduce_scatter the stacked grads so each rank gets its chunk.
    - Each rank computes Muon update only for params it owns.
    - all_gather the updated params back to all ranks.
    - Optimizer state (momentum_buffer, second_momentum_buffer) is sharded by chunk.
    - Padding: if K doesn't divide evenly, we zero-pad to (ceil(K/N) * N) for comm,
      then ignore the padding when copying back.

    Buffer Reuse:
    - For Muon, we allocate stacked_grads for reduce_scatter input, then reuse the
      same buffer as the output for all_gather (stacked_params). This saves memory
      since we don't need both buffers simultaneously.

    Arguments:
        param_groups: List of dicts, each containing:
            - 'params': List of parameters
            - 'kind': 'adamw' or 'muon'
            - For AdamW groups: 'lr', 'betas', 'eps', 'weight_decay'
            - For Muon groups: 'lr', 'momentum', 'ns_steps', 'beta2', 'weight_decay'
    """
    def __init__(self, param_groups: list[dict]) -> None:
        # [AI] defaults={} because every group carries its own hyperparameters (incl. 'kind').
        super().__init__(param_groups, defaults={})
        # 0-D CPU tensors to avoid torch.compile recompilation when values change
        """
        [AI] torch.compile specialises on Python numbers (a new float value => recompile), but treats tensors
        as dynamic inputs. Keeping them on the CPU (not GPU) means fill_() is a plain host write, with no
        host->device copy or GPU synchronisation each step (the compiled kernels can consume 0-D CPU scalars).
        One shared set of scalars is reused (overwritten) for every group/param before each kernel call.
        """
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def _reduce_adamw(self, group: dict, world_size: int) -> dict:
        """Launch async reduce ops for AdamW group. Returns info dict with per-param infos."""
        """
        [AI] Phase-1 helper: average gradients across ranks. ReduceOp.AVG = sum over ranks divided by world_size,
        which is the usual data-parallel gradient averaging (each rank saw different training data).
        """
        param_infos: dict[Tensor, dict] = {}
        for p in group['params']:
            grad = p.grad
            if world_size == 1:
                # Single rank: no communication, update the full param in place
                param_infos[p] = dict(future=None, grad_slice=grad, is_small=True)
            elif p.numel() < 1024:
                # Small params: all_reduce (no scatter/gather needed)
                # [AI] Tiny tensors are latency-bound, so sharding them would cost more than it saves.
                future = dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                param_infos[p] = dict(future=future, grad_slice=grad, is_small=True)
            else:
                # Large params: reduce_scatter
                """
                [AI] Shard along dim 0: rank r receives rows [r*rank_size, (r+1)*rank_size) of the averaged
                gradient. grad_slice is the output buffer; `grad` (full size) is the input.
                """
                assert grad.shape[0] % world_size == 0, f"AdamW reduce_scatter requires shape[0] ({grad.shape[0]}) divisible by world_size ({world_size})"
                rank_size = grad.shape[0] // world_size
                grad_slice = torch.empty_like(grad[:rank_size])
                future = dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                param_infos[p] = dict(future=future, grad_slice=grad_slice, is_small=False)
        return dict(param_infos=param_infos)

    def _reduce_muon(self, group: dict, world_size: int) -> dict:
        """Launch async reduce op for Muon group. Returns info dict."""
        """
        [AI] Muon shards by *whole matrices*, not by rows: orthogonalization needs the complete matrix, so each
        rank is assigned a contiguous chunk of the K stacked matrices and updates only those.
        """
        params = group['params']
        if world_size == 1:
            # Single rank: this rank owns all params, the stacked grads are the "chunk"
            grad_chunk = torch.stack([p.grad for p in params])
            return dict(future=None, grad_chunk=grad_chunk, stacked_grads=None, chunk_size=len(params))
        chunk_size = (len(params) + world_size - 1) // world_size
        padded_num_params = chunk_size * world_size
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype

        # Stack grads and zero-pad to padded_num_params
        """
        [AI] reduce_scatter needs the input to split evenly into world_size equal chunks along dim 0, hence the
        padding when K isn't a multiple of world_size (padding entries are zeros and are never used).
        torch.stack copies all K grads into one new contiguous (K, *shape) tensor; the extra copy into
        stacked_grads (allocated with torch.empty) is what adds room for the padding rows.
        """
        grad_stack = torch.stack([p.grad for p in params])
        stacked_grads = torch.empty(padded_num_params, *shape, dtype=dtype, device=device)
        stacked_grads[:len(params)].copy_(grad_stack)
        if len(params) < padded_num_params:
            stacked_grads[len(params):].zero_()

        # Reduce_scatter to get this rank's chunk
        """
        [AI] Shapes: stacked_grads (padded_num_params, *shape) -> grad_chunk (chunk_size, *shape); rank r gets the
        averaged grads of stacked entries [r*chunk_size, (r+1)*chunk_size).
        """
        grad_chunk = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        future = dist.reduce_scatter_tensor(grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True).get_future()

        return dict(future=future, grad_chunk=grad_chunk, stacked_grads=stacked_grads, chunk_size=chunk_size)

    def _compute_adamw(self, group: dict, info: dict, gather_list: list, rank: int, world_size: int) -> None:
        """Wait for reduce, compute AdamW updates, launch gathers for large params."""
        """
        [AI] Phase-2 helper. Because groups are processed in order, the reduces of later groups are still in flight
        (communication) while we compute the update of earlier groups (computation) -> overlap.
        """
        param_infos = info['param_infos']
        for p in group['params']:
            pinfo = param_infos[p]
            if pinfo['future'] is not None:
                pinfo['future'].wait()
            grad_slice = pinfo['grad_slice']
            state = self.state[p]

            # For small params, operate on full param; for large, operate on slice
            if pinfo['is_small']:
                p_slice = p
            else:
                rank_size = p.shape[0] // world_size
                p_slice = p[rank * rank_size:(rank + 1) * rank_size]

            # State init
            """
            [AI] Lazy init; state is created for p_slice only, so with sharding each rank stores just its
            1/world_size slice of exp_avg and exp_avg_sq (the ZeRO memory saving). 'step' is a Python int
            per param, passed to the kernel via the 0-D tensor below.
            """
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p_slice)
                state['exp_avg_sq'] = torch.zeros_like(p_slice)
            state['step'] += 1

            # Fill 0-D tensors and run fused kernel
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            adamw_step_fused(
                p_slice, grad_slice, state['exp_avg'], state['exp_avg_sq'],
                self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t,
            )

            # Large params need all_gather
            """
            [AI] p_slice is a view into p (rows of this rank). The in-place update changed this rank's rows;
            all_gather_into_tensor(output=p, input=p_slice) collects every rank's updated slice into the
            full p, so all ranks end up with identical, fully-updated parameters. Writes straight into p,
            no later copy-back needed.
            """
            if not pinfo['is_small']:
                future = dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future()
                gather_list.append(dict(future=future, params=None))

    def _compute_muon(self, group: dict, info: dict, gather_list: list, rank: int) -> None:
        """Wait for reduce, compute Muon updates, launch gather."""
        # [AI] Phase-2 helper for Muon groups (all matrices in the group share one shape, so they can be batched).
        if info['future'] is not None:
            info['future'].wait()
        params = group['params']
        chunk_size = info['chunk_size']
        grad_chunk = info['grad_chunk']
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype

        # How many params does this rank own?
        """
        [AI] Rank r owns stacked entries [r*chunk_size, r*chunk_size + chunk_size) clipped to the real count K,
        so trailing ranks may own fewer than chunk_size (or zero) matrices because of the padding.
        """
        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))

        # Get or create group-level state
        """
        [AI] The state for the whole group is stored once, keyed by the group's first param, as stacked tensors
        covering only this rank's chunk (sharded optimizer state).
        second_momentum_buffer is "factored": one number per row (tall/square, shape (chunk, m, 1)) or per
        column (wide, shape (chunk, 1, n)) rather than per element -- negligible memory. The choice of
        dimension must match red_dim used inside muon_step_fused.
        """
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(chunk_size, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            state_shape = (chunk_size, shape[-2], 1) if shape[-2] >= shape[-1] else (chunk_size, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2

        stacked_owned: Tensor | None = None
        if num_owned > 0:
            owned_params = [params[start_idx + i] for i in range(num_owned)]
            stacked_owned = torch.stack(owned_params)

            # Fill 0-D tensors and run fused kernel
            """
            [AI] torch.stack copies the owned params into a scratch stack; the kernel updates that stack in place
            and the result is copied back into the real parameters in _finish_gathers.
            The LR is scaled by sqrt(max(1, m/n)) (m = rows/out_features, n = cols/in_features): tall
            matrices get a proportionally larger step. This is a shape-dependent heuristic so the update's
            effect on the layer output has a comparable scale regardless of aspect ratio.
            """
            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_beta2_t.fill_(group["beta2"])
            self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
            self._muon_wd_t.fill_(group["weight_decay"])
            muon_step_fused(
                grad_chunk[:num_owned], stacked_owned,
                state["momentum_buffer"][:num_owned], state["second_momentum_buffer"][:num_owned],
                self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t, self._muon_beta2_t,
                group["ns_steps"], red_dim,
            )

        if info['stacked_grads'] is None:
            # Single rank: no gather needed, the updated stack maps directly onto the params
            gather_list.append(dict(future=None, stacked_params=stacked_owned, params=params))
            return

        # Build the input buffer for all_gather
        """
        [AI] Every rank must contribute exactly chunk_size matrices (equal-size collective), so unused slots
        are zero-filled; they land in the padding region of the output and are ignored later.
        """
        updated_params = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        if num_owned > 0:
            updated_params[:num_owned].copy_(stacked_owned)
        if num_owned < chunk_size:
            updated_params[num_owned:].zero_()

        # Reuse stacked_grads buffer for all_gather output
        """
        [AI] reduce_scatter has finished reading stacked_grads (we waited on its future), so the memory can be
        recycled as the (padded_num_params, *shape) gather destination -> saves one big allocation.
        """
        stacked_params = info["stacked_grads"]
        future = dist.all_gather_into_tensor(stacked_params, updated_params, async_op=True).get_future()
        gather_list.append(dict(future=future, stacked_params=stacked_params, params=params))

    def _finish_gathers(self, gather_list: list) -> None:
        """Wait for all gathers and copy Muon params back."""
        """
        [AI] Phase-3 helper. AdamW params were gathered directly into the param tensors (params=None), so only
        Muon entries need work: slice off the padding, unbind(0) -> list of K (m, n) views of the stack,
        and copy them into the real parameters. _foreach_copy_ batches the K copies into few kernel
        launches rather than K separate ones.
        """
        for info in gather_list:
            if info["future"] is not None:
                info["future"].wait()
            if info["params"] is not None:
                # Muon: copy from stacked buffer back to individual params
                torch._foreach_copy_(info["params"], list(info["stacked_params"][:len(info["params"])].unbind(0)))

    # [AI] torch.no_grad: optimizer updates must not be recorded by autograd (no graph, less memory).
    @torch.no_grad()
    def step(self) -> None:
        # On a single rank (no multi-rank process group), all communication is skipped
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1

        # Phase 1: launch all async reduce ops
        """
        [AI] Launching all communication first (nothing is waited on yet) lets the GPU/network start moving
        gradients for every group while Python proceeds; Phase 2 consumes them in the same order.
        """
        reduce_infos: list[dict] = []
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                reduce_infos.append(self._reduce_adamw(group, world_size))
            elif group['kind'] == 'muon':
                reduce_infos.append(self._reduce_muon(group, world_size))
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        # Phase 2: wait for reduces, compute updates, launch gathers
        gather_list: list[dict] = []
        for group, info in zip(self.param_groups, reduce_infos):
            if group['kind'] == 'adamw':
                self._compute_adamw(group, info, gather_list, rank, world_size)
            elif group['kind'] == 'muon':
                self._compute_muon(group, info, gather_list, rank)
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        # Phase 3: wait for gathers, copy back
        self._finish_gathers(gather_list)
