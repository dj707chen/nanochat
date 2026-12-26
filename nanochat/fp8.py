# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""Minimal FP8 training for nanochat — tensorwise dynamic scaling only.

Drop-in replacement for torchao's Float8Linear (~2000 lines) with ~150 lines.
We only need the "tensorwise" recipe (one scalar scale per tensor), not the full
generality of torchao (rowwise scaling, FSDP float8 all-gather, DTensor, tensor
subclass dispatch tables, etc.)

How FP8 training works
======================
A standard Linear layer does one matmul in forward and two in backward:
  forward:      output     = input      @ weight.T
  backward:     grad_input = grad_output @ weight
                grad_weight= grad_output.T @ input

FP8 training wraps each of these three matmuls with:
  1. Compute scale = FP8_MAX / max(|tensor|)  for each operand
  2. Quantize: fp8_tensor = clamp(tensor * scale, -FP8_MAX, FP8_MAX).to(fp8)
  3. Matmul via torch._scaled_mm (cuBLAS FP8 kernel, ~2x faster than bf16)
  4. Dequantize: _scaled_mm handles this internally using the inverse scales

The key insight: torch._scaled_mm and the float8 dtypes are PyTorch built-ins.
torchao is just orchestration around these primitives. We can call them directly.

FP8 dtype choice
================
There are two FP8 formats. We use both, following the standard convention:
  - float8_e4m3fn: 4-bit exponent, 3-bit mantissa, range [-448, 448]
    Higher precision (more mantissa bits), used for input and weight.
  - float8_e5m2:   5-bit exponent, 2-bit mantissa, range [-57344, 57344]
    Wider range (more exponent bits), used for gradients which can be large.

torch._scaled_mm layout requirements
=====================================
The cuBLAS FP8 kernel requires specific memory layouts:
  - First argument (A):  must be row-major (contiguous)
  - Second argument (B): must be column-major (B.t().contiguous().t())
If B is obtained by transposing a contiguous tensor (e.g. weight.t()), it is
already column-major — no copy needed. Otherwise we use _to_col_major().

How this differs from torchao's approach
========================================
torchao uses a "tensor subclass" architecture: Float8TrainingTensor is a subclass
of torch.Tensor that bundles FP8 data + scale + metadata. It implements
__torch_dispatch__ with a dispatch table that intercepts every aten op (mm, t,
reshape, clone, ...) and handles it in FP8-aware fashion. When you call
  output = input @ weight.T
the @ operator dispatches to aten.mm, which gets intercepted and routed to
torch._scaled_mm behind the scenes. This is ~2000 lines of code because you need
a handler for every tensor operation that might touch an FP8 tensor.

We take a simpler approach: a single autograd.Function (_Float8Matmul) that takes
full-precision inputs, quantizes to FP8 internally, calls _scaled_mm, and returns
full-precision outputs. Marked @allow_in_graph so torch.compile treats it as one
opaque node rather than trying to trace inside.

The trade-off is in how torch.compile sees the two approaches:
  - torchao: compile decomposes the tensor subclass (via __tensor_flatten__) and
    sees every individual op (amax, scale, cast, _scaled_mm) as separate graph
    nodes. Inductor can fuse these with surrounding operations (e.g. fuse the
    amax computation with the preceding layer's activation function).
  - ours: compile sees a single opaque call. It can optimize everything around
    the FP8 linear (attention, norms, etc.) but cannot fuse across the boundary.

Both call the exact same cuBLAS _scaled_mm kernel — the GPU matmul is identical.
The difference is only in the "glue" ops (amax, scale, cast) which are tiny
compared to the matmul. In practice this means our version is slightly faster
(less compilation overhead, no tensor subclass dispatch cost) but can produce
subtly different floating-point rounding paths under torch.compile, since Inductor
generates a different graph. Numerics are bitwise identical in eager mode.
"""

"""
[AI] NEWCOMER NOTE: ~all of a Transformer's FLOPs are matrix multiplications inside nn.Linear layers. Modern
GPUs (e.g. H100) have tensor cores that run matmuls on 8-bit floats (FP8) at roughly twice the throughput
of 16-bit (bf16), and 8-bit operands also halve memory traffic. The catch: FP8 has a tiny numeric range and
very few mantissa bits, so each tensor must first be *scaled* into that range ("quantization"), and the
result scaled back afterwards. Everything in this file is machinery for doing that around each Linear.
"""
from collections.abc import Callable

import torch
import torch.nn as nn
from torch import Tensor
from torch.autograd.function import FunctionCtx

# [AI] COMPUTE_DTYPE: the activation/compute dtype used by the model (typically bf16), see nanochat/common.py.
from nanochat.common import COMPUTE_DTYPE

# Avoid division by zero when computing scale from an all-zeros tensor
EPS = 1e-12


# [AI] no_grad: quantization is a helper inside a hand-written autograd Function, so autograd must not track it.
@torch.no_grad()
def _to_fp8(x: Tensor, fp8_dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Dynamically quantize a tensor to FP8 using tensorwise scaling.

    "Tensorwise" means one scalar scale for the entire tensor (as opposed to
    "rowwise" which computes a separate scale per row). Tensorwise is faster
    because cuBLAS handles the scaling; rowwise needs the CUTLASS kernel.

    Returns (fp8_data, inverse_scale) for use with torch._scaled_mm.
    """
    # [AI] Largest representable magnitude: 448 for float8_e4m3fn, 57344 for float8_e5m2.
    fp8_max = torch.finfo(fp8_dtype).max
    # Compute the max absolute value across the entire tensor
    """
    [AI] "amax" = absolute max. Result is a 0-D tensor that stays on the GPU (no .item(), so no host-device
    sync). It costs one extra full read of x ("dynamic" scaling recomputes it on every call).
    """
    amax = x.float().abs().max()
    # Scale maps [0, amax] -> [0, fp8_max]. Use float64 for the division to
    # ensure consistent numerics between torch.compile and eager mode.
    # (torchao does the same upcast — without it, compile/eager can diverge)
    """
    [AI] E.g. if amax = 3.0 and fp8_max = 448, scale ~ 149: the largest value maps to 448 and nothing overflows.
    clamp(min=EPS) makes an all-zero tensor give a huge-but-finite scale rather than inf/NaN.
    """
    scale = fp8_max / amax.double().clamp(min=EPS)
    scale = scale.float()
    # Quantize: scale into FP8 range, saturate (clamp prevents overflow when
    # casting — PyTorch's default is to wrap, not saturate), then cast to FP8
    # [AI] (Mathematically |x*scale| <= fp8_max already; the clamp protects against rounding at the boundary.)
    x_scaled = x.float() * scale
    x_clamped = x_scaled.clamp(-fp8_max, fp8_max)
    # [AI] This cast rounds to the nearest FP8 value: the lossy step (only 2-3 mantissa bits survive).
    x_fp8 = x_clamped.to(fp8_dtype)
    # _scaled_mm expects the *inverse* of our scale (it multiplies by this to
    # convert FP8 values back to the original range during the matmul)
    # [AI] Real value ~= fp8_value * inv_scale. Returned as a 0-D fp32 GPU tensor, which is what _scaled_mm wants.
    inv_scale = scale.reciprocal()
    return x_fp8, inv_scale


def _to_col_major(x: Tensor) -> Tensor:
    """Rearrange a 2D tensor's memory to column-major layout.

    torch._scaled_mm requires its second operand in column-major layout.
    The trick: transpose -> contiguous (forces a copy in transposed order)
    -> transpose back. The result has the same logical shape but column-major
    strides, e.g. a [M, N] tensor gets strides (1, M) instead of (N, 1).
    """
    """
    [AI] Costs one full copy of x (a memory-bound pass), so avoid it when a transpose view already has the
    right layout (as for weight_fp8.t() in the forward pass).
    """
    return x.t().contiguous().t()


# allow_in_graph tells torch.compile to treat this as an opaque operation —
# dynamo won't try to decompose it into smaller ops. See the module docstring
# for how this differs from torchao's tensor subclass approach.
"""
[AI] CONCEPT: a torch.autograd.Function lets us define the forward computation AND its backward (gradient)
computation by hand. Here both directions use FP8 matmuls instead of the default bf16 ones.
"""
@torch._dynamo.allow_in_graph
class _Float8Matmul(torch.autograd.Function):
    """Custom autograd for the three FP8 GEMMs of a Linear layer.

    The forward quantizes input and weight to FP8 and saves
    the quantized tensors + scales for backward.
    """

    @staticmethod
    def forward(ctx: FunctionCtx, input_2d: Tensor, weight: Tensor) -> Tensor:
        # [AI] input_2d: [B, K] activations (B = batch*sequence tokens, K = in_features); weight: [N, K] (N = out).
        # Quantize both operands to e4m3 (higher precision format)
        input_fp8, input_inv = _to_fp8(input_2d, torch.float8_e4m3fn)
        weight_fp8, weight_inv = _to_fp8(weight, torch.float8_e4m3fn)
        """
        [AI] Save the *FP8* copies (1 byte/element) rather than the original 16/32-bit tensors for backward: less
        activation memory held until backward, and no need to re-quantize. The backward matmuls therefore
        reuse the same quantized input/weight values that the forward used.
        """
        ctx.save_for_backward(input_fp8, input_inv, weight_fp8, weight_inv)

        # output = input @ weight.T
        # input_fp8 is [B, K] contiguous = row-major (good for first arg)
        # weight_fp8 is [N, K] contiguous, so weight_fp8.t() is [K, N] with
        # strides (1, K) = column-major (good for second arg, no copy needed!)
        output = torch._scaled_mm(
            input_fp8,
            weight_fp8.t(),
            # [AI] scale_a/scale_b: inverse scales that undo the quantization; the kernel applies them to the
            # [AI] fp32 accumulator, so the output is already back in the original numeric range.
            scale_a=input_inv,
            scale_b=weight_inv,
            # [AI] Output is written directly in bf16 (the input's dtype), not FP8.
            out_dtype=input_2d.dtype,
            # use_fast_accum=True accumulates the dot products in lower precision.
            # Slightly less accurate but measurably faster. Standard practice for
            # the forward pass; we use False in backward for more precise gradients.
            use_fast_accum=True,
        )
        return output

    @staticmethod
    def backward(ctx: FunctionCtx, grad_output: Tensor) -> tuple[Tensor, Tensor]:
        """
        [AI] grad_output: [B, N], the gradient of the loss w.r.t. the layer output (dL/dY).
        Backprop through Y = X @ W^T needs two matmuls: dL/dX = dL/dY @ W and dL/dW = dL/dY^T @ X.
        """
        in_fp8, in_inv, w_fp8, w_inv = ctx.saved_tensors

        # === GEMM 1: grad_input = grad_output @ weight ===
        # Shapes: [B, N] @ [N, K] -> [B, K]
        # Gradients use e5m2 (wider range), weights use e4m3 (higher precision)
        go_fp8, go_inv = _to_fp8(grad_output, torch.float8_e5m2)
        # go_fp8 is [B, N] contiguous = row-major, good for first arg
        # w_fp8 is [N, K] contiguous = row-major, need column-major for second arg
        w_col = _to_col_major(w_fp8)
        grad_input = torch._scaled_mm(
            go_fp8,
            w_col,
            scale_a=go_inv,
            scale_b=w_inv,
            out_dtype=grad_output.dtype,
            # [AI] Precise accumulation in backward: gradient errors accumulate into the weights over training.
            use_fast_accum=False,
        )

        # === GEMM 2: grad_weight = grad_output.T @ input ===
        # Shapes: [N, B] @ [B, K] -> [N, K]
        # go_fp8 is [B, N] contiguous, we need go.T = [N, B] as first arg.
        # Transposing gives column-major, but first arg needs row-major,
        # so we must call .contiguous() to physically rearrange the memory.
        """
        [AI] (go_fp8, go_inv are reused from GEMM 1: grad_output is quantized only once, though this transposed
        copy costs an extra memory pass. Scales are per-tensor so transposing doesn't change them.)
        """
        go_T = go_fp8.t().contiguous()  # [N, B] row-major
        in_col = _to_col_major(in_fp8)    # [B, K] column-major
        grad_weight = torch._scaled_mm(
            go_T,
            in_col,
            scale_a=go_inv,
            scale_b=in_inv,
            out_dtype=grad_output.dtype,
            use_fast_accum=False,
        )

        # [AI] One gradient per forward argument (input_2d, weight), in the same order.
        return grad_input, grad_weight


"""
[AI] Subclassing nn.Linear keeps parameter names/shapes/state_dict identical, so checkpoints stay compatible
and the optimizer sees the same fp32/bf16 master weights; only the matmuls change precision.
"""
class Float8Linear(nn.Linear):
    """Drop-in nn.Linear replacement that does FP8 compute.

    Weights and biases remain in their original precision (e.g. fp32/bf16).
    Only the matmul is performed in FP8 via the _Float8Matmul autograd function.
    """

    def forward(self, input: Tensor) -> Tensor:
        # Cast input to COMPUTE_DTYPE (typically bf16) since _scaled_mm expects
        # reduced precision input, and we no longer rely on autocast to do this.
        input = input.to(COMPUTE_DTYPE)
        # _scaled_mm only works on 2D tensors, so flatten batch dimensions
        """
        [AI] e.g. (batch, seq, K) -> (batch*seq, K): a Linear acts independently on every token, so merging
        batch and sequence dims into one "rows" dim is equivalent (reshape is a view for contiguous input).
        """
        orig_shape = input.shape
        input_2d = input.reshape(-1, orig_shape[-1])
        output: Tensor = _Float8Matmul.apply(input_2d, self.weight)
        # [AI] Restore (batch, seq, ..., N).
        output = output.reshape(*orig_shape[:-1], output.shape[-1])
        # [AI] Bias is added outside the FP8 matmul, in higher precision.
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output

    @classmethod
    def from_float(cls, mod: nn.Linear) -> "Float8Linear":
        """Create Float8Linear from nn.Linear, sharing the same weight and bias.

        Uses meta device to avoid allocating a temporary weight tensor — we
        create the module shell on meta (shapes/dtypes only, no memory), then
        point .weight and .bias to the original module's parameters.
        """
        with torch.device("meta"):
            new_mod = cls(mod.in_features, mod.out_features, bias=False)
        """
        [AI] Re-pointing .weight/.bias at the same Parameter objects (rather than copying) means any existing
        references (optimizer param lists, initialised weights, device placement) stay valid.
        """
        new_mod.weight = mod.weight
        new_mod.bias = mod.bias
        return new_mod


class Float8LinearConfig:
    """Minimal config matching torchao's API. Only tensorwise recipe is supported."""

    @staticmethod
    def from_recipe_name(recipe_name: str) -> "Float8LinearConfig":
        """
        [AI] "Recipe" = torchao's name for a scaling strategy: tensorwise (one scale per tensor, used here),
        rowwise (one scale per row, more accurate but slower), etc.
        """
        if recipe_name != "tensorwise":
            raise ValueError(
                f"Only 'tensorwise' recipe is supported, got '{recipe_name}'. "
                f"Rowwise/axiswise recipes require the full torchao library."
            )
        return Float8LinearConfig()


def convert_to_float8_training(
    module: nn.Module,
    *,
    config: Float8LinearConfig | None = None,
    module_filter_fn: Callable[[nn.Module, str], bool] | None = None,
) -> nn.Module:
    """Replace nn.Linear layers with Float8Linear throughout a module.

    Walks the module tree in post-order (children before parents) and swaps
    each nn.Linear that passes the optional filter. The new Float8Linear shares
    the original weight and bias tensors — no copies, no extra memory.

    Args:
        module: Root module to convert.
        config: Float8LinearConfig (accepted for API compat, only tensorwise supported).
        module_filter_fn: Optional filter(module, fqn) -> bool. Only matching Linears
            are converted. Common use: skip layers with dims not divisible by 16
            (hardware requirement for FP8 matmuls on H100).
    """
    """
    [AI] Recursive helper; `fqn` is the fully-qualified name (e.g. "transformer.h.0.attn.c_q") passed to the
    user's filter so it can select layers by name or by shape.
    """
    def _convert(mod: nn.Module, prefix: str = "") -> None:
        for name, child in mod.named_children():
            fqn = f"{prefix}.{name}" if prefix else name
            _convert(child, fqn)
            """
            [AI] The Float8Linear check (a subclass of nn.Linear) makes the conversion idempotent.
            setattr replaces the child module inside its parent, in place.
            """
            if isinstance(child, nn.Linear) and not isinstance(child, Float8Linear):
                if module_filter_fn is None or module_filter_fn(child, fqn):
                    setattr(mod, name, Float8Linear.from_float(child))

    _convert(module)
    return module
