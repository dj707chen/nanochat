# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Train model. From root directory of the project, run as:

python -m scripts.base_train

or distributed as:

torchrun --nproc_per_node=8 -m scripts.base_train

If you are only on CPU/Macbook, you'll want to train a much much smaller LLM. Example:
python -m scripts.base_train --depth=4 --max-seq-len=512 --device-batch-size=1 --eval-tokens=512 --core-metric-every=-1 --total-batch-size=512 --num-iterations=20
"""

"""
[AI] =============================================================================
OVERVIEW (read this first)
This script pretrains ("base trains") a GPT-style Transformer language model from scratch. The task is
next-token prediction: the model reads a sequence of token ids x and must predict, at every position, the
id of the next token (the targets y are simply x shifted left by one). The loss is cross-entropy.
"""
#[AI] 
"""
[AI] Stages, in file order:
  1. parse command-line flags, set up the device / multi-GPU runtime / logging
  2. build the model. Depth (number of Transformer layers) is the single "size dial";
     width, number of attention heads etc. are all derived from it
  3. torch.compile the model, then use scaling laws to choose training length, batch size,
     LRs and weight decay
  4. create the optimizer (Muon for weight matrices, AdamW for the rest) and the data loaders
  5. the training loop: periodic evaluation (val bpb, CORE), sampling, checkpointing,
     then one optimizer step
=============================================================================
"""
import os
"""
[AI] Ask PyTorch's CUDA caching allocator to use "expandable segments": memory is reserved as growable virtual
address ranges instead of fixed-size blocks, which reduces fragmentation (fewer spurious OOMs). This must
be set before CUDA is initialized, which is why it sits above `import torch`.
"""
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import gc
import json
import time
import math
import argparse
from collections.abc import Iterator
from dataclasses import asdict
from contextlib import contextmanager

import wandb
import torch
import torch.distributed as dist

from nanochat.gpt import GPT, GPTConfig, Linear
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit, tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, print_banner, get_base_dir, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint, load_checkpoint
from nanochat.loss_eval import evaluate_bpb
from nanochat.engine import Engine
from nanochat.flash_attention import HAS_FA3
from scripts.base_eval import evaluate_core
print_banner()

# -----------------------------------------------------------------------------
# CLI arguments
"""
[AI] Every hyperparameter is a CLI flag (e.g. `--depth=12`). The flags are grouped below by purpose; the
defaults are the values tuned by the project authors.
"""
parser = argparse.ArgumentParser(description="Pretrain base model")
# Logging
"""
[AI] Weights & Biases experiment name. The special value "dummy" swaps in a no-op logger (see DummyWandb
below).
"""
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
# [AI] Which accelerator to use. Empty string means autodetect (CUDA > MPS > CPU). Multi-GPU (DDP) needs CUDA.
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# FP8 training
"""
[AI] FP8 training (CONCEPT): 8-bit floating point matmuls on Hopper-class (H100+) tensor cores. FP8 has a tiny
dynamic range, so each tensor is multiplied by a scale factor before casting to FP8 and the result is
rescaled afterwards. "tensorwise" uses one scale per tensor, "rowwise" one per row (more accurate, but
slower). Only the big Linear layers are converted (see the filter below); the speedup depends on the GPU.
"""
parser.add_argument("--fp8", action="store_true", help="enable FP8 training (requires H100+ GPU)")
parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["rowwise", "tensorwise"], help="FP8 scaling recipe: tensorwise (faster, recommended) or rowwise (more accurate but slower)")
# Model architecture
"""
[AI] THE SINGLE DIAL (CONCEPT: depth-as-single-dial): the model size is controlled by --depth (number of
Transformer blocks). Model width = depth * aspect_ratio, and the head count follows from the width, so
changing --depth alone scales the entire model. The training horizon, batch size, LRs and weight decay are
then derived from the model's size via scaling laws (see the "Scaling laws" section below).
"""
parser.add_argument("--depth", type=int, default=20, help="depth of the Transformer model")
# [AI] Width-to-depth ratio. E.g. depth 20 -> model_dim = 20 * 64 = 1280 (the embedding vector size per token).
parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
# [AI] Size of each attention head. Number of heads = model_dim / head_dim (e.g. 1280 / 128 = 10 heads).
parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
"""
[AI] Context length T in tokens: the number of tokens per training sequence (and the most the model can attend
to).
"""
parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
"""
[AI] Sliding-window attention: in "S" layers a token only attends to the last half of the context window; in
"L" layers it attends to the full context. The pattern string is repeated (tiled) across the layers, so
"SSSL" means 3 cheap local layers for every full-attention layer. This lowers attention cost but needs
Flash Attention 3 (see the warnings printed below).
"""
parser.add_argument("--window-pattern", type=str, default="SSSL", help="sliding window pattern tiled across layers: L=full, S=half context (e.g. 'SSL')")
# Training horizon (only one used, in order of precedence)
"""
[AI] How long to train. Three ways to specify it, checked in this order of precedence: an explicit step count,
a FLOPs budget, or a tokens:params ratio. Only the first one that is enabled (> 0) is used.
"""
parser.add_argument("--num-iterations", type=int, default=-1, help="explicit number of optimization steps (-1 = disable)")
parser.add_argument("--target-flops", type=float, default=-1.0, help="calculate num_iterations to reach target_flops (-1 = disable)")
"""
[AI] Compute-optimal training (CONCEPT): scaling-law studies (e.g. Chinchilla) find that for a given compute
budget the best model sees a roughly fixed number of training tokens per parameter (Chinchilla: ~20).
This default of 12 is the ratio nanochat uses to turn model size into a number of training tokens.
"""
parser.add_argument("--target-param-data-ratio", type=float, default=12, help="calculate num_iterations to maintain data:param ratio (Chinchilla=20, -1 = disable)")
# Optimization
"""
[AI] Number of sequences each GPU processes per forward/backward pass (the "micro-batch"). It does not change
the math of training (see gradient accumulation below), only memory use: lower it if you run out of VRAM.
"""
parser.add_argument("--device-batch-size", type=int, default=32, help="per-device batch size. good number to reduce to 16,8,4,... if you OOM on VRAM.")
"""
[AI] The *global* batch size per optimizer step, in tokens (batch_size_in_sequences * max_seq_len, summed over
all GPUs and all gradient-accumulation micro-steps). 524288 = 2^19 tokens. -1 = derive from a scaling law.
"""
parser.add_argument("--total-batch-size", type=int, default=-1, help="total batch size in tokens. decent numbers are e.g. 524288. (-1 = auto-compute optimal)")
"""
[AI] Learning rates (CONCEPT: different parameter types get different optimizers/LRs). The token
embedding table and the final output projection ("unembedding", lm_head) use AdamW with the two
LRs below; the 2D weight matrices inside the Transformer blocks use Muon (--matrix-lr); and a few
per-layer scalar parameters use --scalar-lr. These LRs get multiplied by batch_lr_scale (below),
and the AdamW ones are additionally scaled by 1/sqrt(model_dim/768) inside
model.setup_optimizer().
"""
parser.add_argument("--embedding-lr", type=float, default=0.3, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.008, help="learning rate for unembedding parameters (Adam)")
"""
[AI] Weight decay shrinks weights a little every step (a regularizer). Here it is only used for the Muon matrix
parameters; it is rescaled for batch size / training length below and then decayed over training by a
cosine schedule (get_weight_decay).
"""
parser.add_argument("--weight-decay", type=float, default=0.28, help="cautious weight decay for the Muon optimizer (for weights)")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--scalar-lr", type=float, default=0.5, help="learning rate for scalars (resid_lambdas, x0_lambdas)")
"""
[AI] LR schedule knobs (see get_lr_multiplier): linear warmup for the first N steps, then a constant LR, then a
linear "warmdown" over the last --warmdown-ratio fraction of training, down to --final-lr-frac of the
peak.
"""
parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR")
"""
[AI] Resume an interrupted run from the checkpoint saved at this step (model + optimizer + dataloader
position).
"""
parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
# Evaluation
"""
[AI] Evaluation knobs. "val bpb" = bits per byte on held-out data: a tokenizer-independent measure of how well
the model compresses text (lower is better). CORE is a suite of few-shot downstream tasks (slower, so run
less often). Setting any of these -every flags to -1 disables that activity.
"""
parser.add_argument("--eval-every", type=int, default=250, help="evaluate val bpb every N steps (-1 = disable)")
# [AI] Size of the validation set used for each val-bpb evaluation: 80 * 2^19 ~= 42M tokens by default.
parser.add_argument("--eval-tokens", type=int, default=80*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--core-metric-every", type=int, default=2000, help="evaluate CORE metric every N steps (-1 = disable)")
parser.add_argument("--core-metric-max-per-task", type=int, default=500, help="examples per task for CORE metric")
parser.add_argument("--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
# [AI] Periodic checkpointing for crash recovery. -1 means save only once at the very end of training.
parser.add_argument("--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
# Output
parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")
"""
[AI] Parse the flags. `user_config` below is a plain-dict copy that is later written into wandb and
checkpoints.
"""
args = parser.parse_args()
user_config = vars(args).copy()  # for logging
# -----------------------------------------------------------------------------
# Compute init and wandb logging

"""
[AI] Device / distributed init (CONCEPT: data-parallel training). With `torchrun --nproc_per_node=N`, N copies
("ranks") of this script run, one per GPU. Each rank holds a full copy of the model, processes different
data, and the gradients are averaged across ranks (done inside the optimizer here, not via the DDP
wrapper). With plain `python` there is a single process (ddp_world_size = 1).
"""
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
# [AI] Only rank 0 logs, samples and prints, so output is not duplicated N times.
master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
"""
[AI] CUDA kernels launch asynchronously: Python returns immediately while the GPU is still working. To time a
training step correctly we must call synchronize() before reading the clock. On CPU/MPS these are no-ops.
"""
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    """
    [AI] Peak theoretical bf16 FLOP/s of this GPU model (a lookup table). It is the denominator of MFU
    ("model FLOPs utilization" = achieved model FLOP/s divided by hardware peak), printed during training.
    """
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')  # MFU not meaningful for CPU/MPS
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
# [AI] Only rank 0 talks to wandb; other ranks (and "dummy" runs) get a no-op object with the same API.
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat", name=args.run, config=user_config)

# Flash Attention status
from nanochat.flash_attention import USE_FA3
"""
[AI] Flash Attention 3 is a fused, memory-efficient attention GPU kernel (Hopper GPUs, bf16). Otherwise we fall
back to PyTorch's built-in scaled_dot_product_attention (SDPA), which cannot do sliding windows
efficiently.
"""
using_fa3 = USE_FA3
if using_fa3:
    print0("✓ Using Flash Attention 3: efficient, new and awesome.")
else:
    print0("!" * 80)
    if HAS_FA3 and COMPUTE_DTYPE != torch.bfloat16:
        print0(f"WARNING: Flash Attention 3 only supports bf16, but COMPUTE_DTYPE={COMPUTE_DTYPE}. Using PyTorch SDPA fallback")
    else:
        print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback")
    print0("WARNING: Training will be less efficient without FA3")
    if args.window_pattern != "L":
        print0(f"WARNING: SDPA has no support for sliding window attention (window_pattern='{args.window_pattern}'). Your GPU utilization will be terrible.")
        print0("WARNING: Recommend using --window-pattern L for full context attention without alternating sliding window patterns.")
    print0("!" * 80)

# -----------------------------------------------------------------------------
# Tokenizer will be useful for evaluation and also we need the vocab size to init the model
"""
[AI] The tokenizer converts text <-> integer token ids. We need its vocab size to size the embedding table and
output layer. `token_bytes` is a (vocab_size,) tensor with the UTF-8 byte length of every token (0 for
special tokens); it is used to convert the loss into bits-per-byte during evaluation.
"""
tokenizer = get_tokenizer()
token_bytes = get_token_bytes(device=device)
vocab_size = tokenizer.get_vocab_size()
print0(f"Vocab size: {vocab_size:,}")

# -----------------------------------------------------------------------------
# Initialize the Model

"""
[AI] Builds the (uninitialized) model for a given depth, and applies the "depth is the single dial" rule:
  model_dim  = depth * aspect_ratio, rounded UP to a multiple of head_dim
  num_heads  = model_dim / head_dim
Example: depth=20 -> 1280 dim, 10 heads of size 128. n_kv_head = n_head means plain multi-head attention
(every query head has its own key/value head; no grouped-query attention).
It is also called later with depth=12 to get the reference model for scaling-law extrapolation.
"""
def build_model_meta(depth: int) -> GPT:
    """Build a model on meta device for a given depth (shapes/dtypes only, no data)."""
    # Model dim is nudged up to nearest multiple of head_dim for clean division
    # (FA3 requires head_dim divisible by 8, and this guarantees head_dim == args.head_dim exactly)
    base_dim = depth * args.aspect_ratio
    model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
    num_heads = model_dim // args.head_dim
    config = GPTConfig(
        sequence_len=args.max_seq_len, vocab_size=vocab_size,
        n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
        window_pattern=args.window_pattern,
    )
    """
    [AI] "Meta" tensors carry only shape/dtype and no storage, so even a huge model costs no memory to
    construct.
    """
    with torch.device("meta"):
        model_meta = GPT(config)
    return model_meta

# Build the model, move to device, init the weights
"""
[AI] Model construction in 3 steps (so that weights are created directly on the GPU, never in CPU RAM):
  1) build on the meta device, 2) allocate empty storage on the target device, 3) run the real init code.
"""
model: GPT = build_model_meta(args.depth) # 1) Build on meta device (only shapes/dtypes, no data)
model_config = model.config
model_config_kwargs = asdict(model_config)
print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
model.to_empty(device=device) # 2) All tensors get storage on target device but with uninitialized (garbage) data
model.init_weights() # 3) All tensors get initialized

# If we are resuming, overwrite the model parameters with those of the checkpoint
base_dir = get_base_dir()
output_dirname = args.model_tag if args.model_tag else f"d{args.depth}" # e.g. d12
checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
"""
[AI] Resumption (CONCEPT: checkpointing): a checkpoint = model weights + optimizer state (momentum buffers,
...) + metadata (step, loop state, dataloader position). Restoring all of it lets training continue as if
it had never been interrupted.
"""
resuming = args.resume_from_step != -1
if resuming:
    print0(f"Resuming optimization from step {args.resume_from_step}")
    model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, args.resume_from_step, device, load_optimizer=True, rank=ddp_rank)
    """
    [AI] assign=True makes the module adopt the loaded tensors directly instead of copying into the existing
    ones.
    """
    model.load_state_dict(model_data, strict=True, assign=True)
    del model_data # free up this memory after the copy

# -----------------------------------------------------------------------------
# FP8 training initialization and management (this has to be done before torch.compile)

# Convert Linear layers to Float8Linear if --fp8 is set
"""
[AI] Swap eligible nn.Linear layers for Float8Linear layers whose matmuls run in FP8 (forward and backward).
This conversion must happen BEFORE torch.compile so the compiler traces the FP8 version of the model.
"""
if args.fp8:
    if device_type != "cuda":
        print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
    else:
        # our custom fp8 is simpler than torchao, written for exact API compatibility
        from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training
        # from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        import torch.nn as nn

        # Filter: dims must be divisible by 16 (FP8 hardware requirement) large enough
        """
        [AI] Only convert layers where FP8 is legal and worthwhile: both dimensions must be multiples of 16 (a
        hardware tensor-core requirement) and the smaller dimension must be >= 128, since for tiny matmuls
        the extra scaling/casting overhead outweighs the FP8 speedup.
        """
        def fp8_module_filter(mod: nn.Module, fqn: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                return False
            if min(mod.in_features, mod.out_features) < 128:
                return False
            return True

        fp8_config = Float8LinearConfig.from_recipe_name(args.fp8_recipe)
        num_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
        convert_to_float8_training(model, config=fp8_config, module_filter_fn=fp8_module_filter)
        num_fp8 = sum(1 for m in model.modules() if 'Float8' in type(m).__name__)
        num_skipped = num_linear - num_fp8
        print0(f"✓ FP8 training enabled ({args.fp8_recipe} scaling) - converted {num_fp8}/{num_linear} linear layers, skipped {num_skipped} (too small)")

# Context manager to temporarily disable FP8 so that model evaluation remains in BF16
"""
[AI] Evaluation should be done at higher precision than the training matmuls, so for eval we temporarily
replace every Float8Linear with a plain Linear (which runs in bf16). The two modules share the same weight
tensor, so no weights are copied and the swap is cheap. This is a context manager: `with
disable_fp8(model): ...`.
"""
@contextmanager
def disable_fp8(model: torch.nn.Module) -> Iterator[None]:
    """Temporarily swap Float8Linear modules with nn.Linear for BF16 evaluation.

    CastConfig is a frozen dataclass, so we can't mutate scaling_type. Instead,
    we swap out Float8Linear modules entirely and restore them after.
    """
    import torch.nn as nn

    # Find all Float8Linear modules and their locations
    fp8_locations = []  # list of (parent_module, attr_name, fp8_module)
    for name, module in model.named_modules():
        if 'Float8' in type(module).__name__:
            if '.' in name:
                parent_name, attr_name = name.rsplit('.', 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr_name = name
            fp8_locations.append((parent, attr_name, module))

    if not fp8_locations:
        yield  # No FP8 modules, nothing to do
        return

    # Swap Float8Linear -> Linear (our custom class that casts weights to match input dtype)
    # Use device="meta" to avoid VRAM spike - the weight tensor will be swapped in afterwards
    for parent, attr_name, fp8_module in fp8_locations:
        linear = Linear(
            fp8_module.in_features,
            fp8_module.out_features,
            bias=fp8_module.bias is not None,
            device="meta",  # Use meta device to avoid unnecessary VRAM allocation
            dtype=fp8_module.weight.dtype,
        )
        linear.weight = fp8_module.weight  # share, don't copy
        if fp8_module.bias is not None:
            linear.bias = fp8_module.bias
        setattr(parent, attr_name, linear)

    try:
        yield
    finally:
        # Restore Float8Linear modules
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, fp8_module)

# -----------------------------------------------------------------------------
# Compile the model

"""
[AI] torch.compile (CONCEPT): traces the model once and generates fused, optimized GPU kernels (e.g. several
elementwise ops merged into one kernel => less memory traffic). The first training steps are slow because
the compilation happens then ("compile warmup"), after which every step is faster than eager mode.
`orig_model` keeps a reference to the uncompiled module (it shares the same weights) for checkpointing and
for evaluation/generation, whose input shapes differ and would otherwise trigger recompilation.
"""
orig_model = model # original, uncompiled model, for saving raw model state_dict and for inference/evaluation (because the shapes may change shape)
"""
[AI] dynamic=False: compile specifically for the one fixed input shape (device_batch_size, max_seq_len), which
lets the compiler specialize more aggressively. Every training batch has exactly this shape.
"""
# [AI] torch.compile returns a wrapper that passes attribute and method access through to the GPT inside it, so
# [AI] `model` keeps the GPT annotation it got when it was created. `type: ignore` is there because the declared
# [AI] return type of torch.compile is just "a callable".
model = torch.compile(model, dynamic=False) # type: ignore[assignment] # the inputs to model will never change shape so dynamic=False is safe

# -----------------------------------------------------------------------------
# Scaling laws and muP extrapolations to determine the optimal training horizon, batch size, learning rates, weight decay.

# Get the parameter counts of our model
"""
[AI] Scaling-law bookkeeping (CONCEPT): from the model's parameter count N we derive, via empirically measured
laws, how many tokens D to train on, what batch size B to use, and how to scale LRs and weight decay.
These laws are tuned at a reference depth (d12) and extrapolated ("muP style") to other depths.
"""
param_counts = model.num_scaling_params()
print0(f"Parameter counts:")
for key, value in param_counts.items():
    print0(f"{key:24s}: {value:,}")
num_params = param_counts['total']
"""
[AI] FLOPs (floating-point operations) per training token, forward + backward: about 6 * (matmul params) plus
an attention term. Used for the FLOPs-budget horizon option, for reporting total compute, and for MFU.
"""
num_flops_per_token = model.estimate_flops()
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

# 1) Use scaling laws to determine the optimal training horizon in tokens
# The compute-optimal models satisfy the Tokens:Params ratio of --target-param-data-ratio (derived experimentally via scaling laws analysis).
# We've already initialized the model so we have Params. Optimal Tokens is now simply target-param-data-ratio * Params
"""
[AI] N here counts only the Transformer-block matrices plus the output layer (lm_head); embeddings are excluded
because the lookup tables give a cleaner power law (empirical finding recorded in dev/LOG.md).
"""
def get_scaling_params(m: GPT) -> int:
    # As for which params to use exactly, transformer matrices + lm_head gives cleanest scaling laws (see dev/LOG.md Jan 27, 2026)
    params_counts = m.num_scaling_params()
    scaling_params = params_counts['transformer_matrices'] + params_counts['lm_head']
    return scaling_params
num_scaling_params = get_scaling_params(model)
# [AI] Compute-optimal token horizon D = (tokens:params ratio) * N, e.g. ratio 12 * 400M params ~= 4.8B tokens.
target_tokens = int(args.target_param_data_ratio * num_scaling_params) # optimal tokens for the model we are about to train

# Our reference model is d12, this is where a lot of hyperparameters are tuned and then transfered to higher depths (muP style)
"""
[AI] Reference point for the extrapolation: the d12 model (on the meta device: parameter *counts* only).
D_REF / B_REF are the compute-optimal token horizon and batch size measured for it.
"""
d12_ref = build_model_meta(12) # creates the model on meta device
D_REF = args.target_param_data_ratio * get_scaling_params(d12_ref) # compute-optimal d12 training horizon in tokens (measured empirically)
B_REF = 2**19 # optimal batch size at d12 ~= 524,288 tokens (measured empirically)

# 2) Now that we have the token horizon, we can calculate the optimal batch size
# We follow the Power Lines paper (Bopt ∝ D^0.383), ref: https://arxiv.org/abs/2505.13738
# The optimal batch size grows as approximately D^0.383, so e.g. if D doubles from d12 to d24, B should grow by 2^0.383 ≈ 1.3x.
"""
[AI] Optimal batch size grows slowly with the training horizon: B_opt = B_REF * (D / D_REF)^0.383. The result
is rounded to a power of two (log2 -> round -> 2**). That is convenient because device batch size,
sequence length and GPU count are normally powers of two too, so the divisibility check further below
passes.
"""
total_batch_size = args.total_batch_size # user-provided override is possible
if total_batch_size == -1:
    batch_size_ratio = target_tokens / D_REF
    predicted_batch_size = B_REF * batch_size_ratio ** 0.383
    total_batch_size = 2 ** round(math.log2(predicted_batch_size)) # clamp to nearest power of 2 for efficiency
    print0(f"Auto-computed optimal batch size: {total_batch_size:,} tokens")

# 3) Knowing the batch size, we can now calculate a learning rate correction (bigger batch size allows higher learning rates)
"""
[AI] Larger batches give less noisy gradients, so a larger LR is tolerated. Rule of thumb for Adam-type
optimizers: LR scales with sqrt(batch size). All the base LRs are multiplied by this factor below.
"""
batch_lr_scale = 1.0
batch_ratio = total_batch_size / B_REF # B/B_ref
if batch_ratio != 1.0:
    # SGD: linear scaling with batch size is standard (not used in nanochat)
    # AdamW: sqrt scaling is standard: η ∝ √(B/B_ref)
    # Muon: we will use the same scaling for Muon as for AdamW: η ∝ √(B/B_ref) (not studied carefully, assumption!)
    batch_lr_scale = batch_ratio ** 0.5 # η ∝ √(B/B_ref)
    print0(f"Scaling LRs by {batch_lr_scale:.4f} for batch size {total_batch_size:,} (reference: {B_REF:,})")

# 4) Knowing the batch size and the token horizon, we can now calculate the appropriate weight decay scaling
# We adopt the T_epoch framework from https://arxiv.org/abs/2405.13698
# Central idea of the paper is that T_epoch = B/(η·λ·D) should remain constant.
# Above, we used learning rate scaling η ∝ √(B/B_ref). So it's a matter of ~10 lines of math to derive that to keep T_epoch constant, we need:
# λ = λ_ref · √(B/B_ref) · (D_ref/D)
# Note that these papers study AdamW, *not* Muon. We are blindly following AdamW theory for scaling hoping it ~works for Muon too.
"""
[AI] Keep the "T_epoch" constant: the effective averaging horizon of the weights should stay the same when the
batch size B, LR and training tokens D change. The formula follows from the LR scaling above.
"""
weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / target_tokens)
if weight_decay_scaled != args.weight_decay:
    print0(f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f} for depth {args.depth}")

# -----------------------------------------------------------------------------
# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
"""
[AI] Optimizer (CONCEPT): "MuonAdamW" is two optimizers in one. Muon (for the 2D weight matrices inside the
Transformer blocks) takes momentum-SGD updates and orthogonalizes them with a few Newton-Schulz matrix
iterations; AdamW (for embeddings, the output layer and scalar parameters) is the standard adaptive
optimizer. Gradients are averaged across GPUs inside this optimizer, and its state is sharded across
ranks.
"""
optimizer = model.setup_optimizer(
    # AdamW hyperparameters
    unembedding_lr=args.unembedding_lr * batch_lr_scale,
    embedding_lr=args.embedding_lr * batch_lr_scale,
    scalar_lr=args.scalar_lr * batch_lr_scale,
    # Muon hyperparameters
    matrix_lr=args.matrix_lr * batch_lr_scale,
    weight_decay=weight_decay_scaled,
)

if resuming:
    """
    [AI] Restore momentum buffers etc. so the resumed run continues smoothly (the state is each rank's own
    shard).
    """
    optimizer.load_state_dict(optimizer_data)
    del optimizer_data

# -----------------------------------------------------------------------------
# GradScaler for fp16 training (bf16/fp32 don't need it — bf16 has the same exponent range as fp32)
"""
[AI] Mixed precision (CONCEPT): matmuls run in COMPUTE_DTYPE (bf16 on modern GPUs) while the master weights
stay in fp32 (Linear layers cast weights on the fly; no autocast context is needed). fp16, unlike bf16,
has a small exponent range, so small gradients can underflow to 0; a GradScaler multiplies the loss by a
large factor first to prevent that, and divides the gradients back before the optimizer step. Not used for
bf16.
"""
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# -----------------------------------------------------------------------------
# Initialize the DataLoaders for train/val
"""
[AI] Data loading (CONCEPT: streaming + best-fit packing): documents are read from parquet shards (each rank
reads different row groups), tokenized, and packed into fixed (B, T) rows that each start with a BOS
token. The train loader also yields a small state dict (which shard / row group / epoch) so a resumed run
can continue near the same position in the data.
"""
dataloader_resume_state_dict = None if not resuming else meta_data["dataloader_state_dict"]
train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="train", device=device, resume_state_dict=dataloader_resume_state_dict)
build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device)
"""
[AI] x is the (device_batch_size, max_seq_len) tensor of input ids, y the same sequence shifted by one token
(the targets). They live on the GPU already.
"""
x, y, dataloader_state_dict = next(train_loader) # kick off load of the very first batch of data

# -----------------------------------------------------------------------------
# Calculate the number of iterations we will train for and set up the various schedulers

# num_iterations: either it is given, or from target flops, or from target data:param ratio (in that order)
"""
[AI] Training horizon: number of optimizer steps. Each step consumes `total_batch_size` tokens, so
total tokens = total_batch_size * num_iterations.
"""
assert args.num_iterations > 0 or args.target_param_data_ratio > 0 or args.target_flops > 0
if args.num_iterations > 0:
    # Override num_iterations to a specific value if given
    num_iterations = args.num_iterations
    print0(f"Using user-provided number of iterations: {num_iterations:,}")
elif args.target_flops > 0:
    # Calculate the number of iterations from the target flops (used in scaling laws analysis, e.g. runs/scaling_laws.sh)
    # [AI] total FLOPs = flops_per_token * tokens = flops_per_token * batch_size * steps  =>  solve for steps.
    num_iterations = round(args.target_flops / (num_flops_per_token * total_batch_size))
    print0(f"Calculated number of iterations from target FLOPs: {num_iterations:,}")
elif args.target_param_data_ratio > 0:
    # Calculate the number of iterations from the target param data ratio (the most common use case)
    # [AI] steps = (optimal tokens) / (tokens per step)
    num_iterations = target_tokens // total_batch_size
    print0(f"Calculated number of iterations from target data:param ratio: {num_iterations:,}")
else:
    raise ValueError("No training horizon specified")
total_tokens = total_batch_size * num_iterations # the actual number of tokens we will train for
print0(f"Total number of training tokens: {total_tokens:,}")
print0(f"Tokens : Scaling params ratio: {total_batch_size * num_iterations / num_scaling_params:.2f}") # e.g. Chinchilla was ~20
print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")

# Learning rate schedule (linear warmup, constant, linear warmdown)
"""
[AI] Learning-rate schedule (CONCEPT): returns a multiplier in (0, 1] applied to every parameter group's
initial LR at step `it`.
  - warmup:   rises linearly from 1/warmup_steps to 1. Early in training the weights are random and the
              gradient statistics are unreliable, so large steps can destabilize training.
  - constant: stays at 1.0 (peak LR) in the middle.
  - warmdown: over the last warmdown_ratio of steps the LR falls linearly to final_lr_frac. Annealing the
              LR at the end typically lowers the final loss.
"""
def get_lr_multiplier(it: int) -> float:
    warmup_iters = args.warmup_steps
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    if it < warmup_iters:
        # [AI] the +1 makes the very first step use a nonzero LR (1/warmup_iters)
        return (it + 1) / warmup_iters
    elif it <= num_iterations - warmdown_iters:
        return 1.0
    else:
        """
        [AI] progress goes 1 -> 0 as `it` approaches the end, so this linearly interpolates from 1.0 down to
        final_lr_frac
        """
        progress = (num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * args.final_lr_frac

# Momentum scheduler for Muon optimizer (warms up to 0.97, warms down to 0.90 during LR warmdown)
"""
[AI] Muon's momentum coefficient also follows a schedule (CONCEPT: momentum smooths updates by averaging past
gradients; higher = smoother/slower-reacting):
  steps 0..400: ramps linearly 0.85 -> 0.97, then 0.97 until the warmdown phase starts,
  warmdown: falls linearly 0.97 -> 0.90, so the optimizer reacts faster as the LR is annealed.
"""
def get_muon_momentum(it: int) -> float:
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    warmdown_start = num_iterations - warmdown_iters
    if it < 400:
        frac = it / 400
        return (1 - frac) * 0.85 + frac * 0.97
    elif it >= warmdown_start:
        progress = (it - warmdown_start) / warmdown_iters
        return 0.97 * (1 - progress) + 0.90 * progress
    else:
        return 0.97

# Weight decay scheduler for Muon optimizer (cosine decay to zero over the course of training)
"""
[AI] Cosine schedule: starts at weight_decay_scaled (cos(0) = 1) and decays smoothly to 0 at the final step
(0.5 * (1 + cos(pi * it / N)) goes 1 -> 0).
"""
def get_weight_decay(it: int) -> float:
    return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / num_iterations))

# -----------------------------------------------------------------------------
# Training loop

"""
[AI] State that must survive a restart. On a fresh run it is initialized here; on resume it is restored from
the checkpoint metadata.
"""
# Loop state (variables updated by the training loop)
if not resuming:
    step = 0
    val_bpb = None # will be set if eval_every > 0
    min_val_bpb = float("inf")
    smooth_train_loss = 0 # EMA of training loss
    total_training_time = 0 # total wall-clock time of training
else:
    step = meta_data["step"]
    loop_state = meta_data["loop_state"]
    val_bpb = meta_data["val_bpb"]
    min_val_bpb = loop_state["min_val_bpb"]
    smooth_train_loss = loop_state["smooth_train_loss"]
    total_training_time = loop_state["total_training_time"]

# Figure out the needed gradient accumulation micro-steps to reach the desired total batch size per step
"""
[AI] Gradient accumulation (CONCEPT): the global batch (total_batch_size tokens) is usually too big
to process in one forward/backward pass on one GPU. So each optimizer step is split into
`grad_accum_steps` micro-batches per GPU; their gradients are summed in .grad before one
optimizer update. The result is mathematically the same as one huge batch, just with less peak
memory. Relationship:
  total_batch_size = device_batch_size * max_seq_len * ddp_world_size * grad_accum_steps
E.g. 32 * 2048 * 8 GPUs = 524,288 -> 1 accumulation step; on 1 GPU you would need 8.
"""
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len # tokens per iteration for a single rank
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size # total tokens per iteration for all ranks
assert total_batch_size % world_tokens_per_fwdbwd == 0, f"total_batch_size ({total_batch_size}) must be a multiple of {world_tokens_per_fwdbwd}."
grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

# Go!
"""
[AI] MAIN TRAINING LOOP. Each iteration: (optionally) evaluate / sample / checkpoint, then do one optimizer
step on one global batch of data.
"""
while True:
    last_step = step == num_iterations # loop runs num_iterations+1 times so that we can eval/save at the end
    flops_so_far = num_flops_per_token * total_batch_size * step

    """
    [AI] Evaluation (CONCEPT: bits per byte). Run on held-out validation data in eval mode (model.eval():
    standard practice; matters for layers like dropout) and without gradients. bpb = (sum of per-token
    cross-entropy in bits) / (number of UTF-8 bytes those tokens represent). Unlike plain loss, it does
    not depend on the tokenizer or vocab size, so runs with different tokenizers can be compared fairly.
    Every rank evaluates different data and the totals are all-reduced, so all ranks must call this.
    """
    # once in a while: evaluate the val bpb (all ranks participate)
    if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
        model.eval()
        val_loader = build_val_loader()
        # [AI] number of device-batches per rank needed to cover eval_tokens in total across all ranks
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        # [AI] evaluate with bf16 matmuls even if training uses FP8
        with disable_fp8(model):
            val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f}")
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "val/bpb": val_bpb,
        })
        model.train()

    """
    [AI] CORE metric (CONCEPT: downstream evaluation): a benchmark suite (from the DCLM paper) of few-shot,
    in-context tasks (multiple choice / language-modeling style); the score is averaged over tasks after
    centering each against random-chance accuracy. It measures actual capabilities, not just loss.
    """
    # once in a while: estimate the CORE metric (all ranks participate)
    # use the original uncompiled model because the inputs keep changing shape
    # disable FP8 for evaluation to use BF16 for more consistent/accurate results
    results = {}
    if args.core_metric_every > 0 and (last_step or (step > 0 and step % args.core_metric_every == 0)):
        model.eval()
        with disable_fp8(orig_model):
            results = evaluate_core(orig_model, tokenizer, device, max_per_task=args.core_metric_max_per_task)
        print0(f"Step {step:05d} | CORE metric: {results['core_metric']:.4f}")
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "core_metric": results["core_metric"],
            "centered_results": results["centered_results"],
        })
        model.train()

    # once in a while: sample from the model (only on master process)
    # use the original uncompiled model because the inputs keep changing shape
    """
    [AI] Sampling (qualitative sanity check): generate short greedy continuations (temperature=0 => always pick
    the most likely next token, so output is deterministic) from fixed prompts. Only rank 0 does this; the
    other ranks move on and simply wait at the next collective communication call. Inference uses KV
    caching through `Engine` and the uncompiled model, since sequence lengths vary and would trigger
    recompilation.
    """
    if args.sample_every > 0 and master_process and (last_step or (step > 0 and step % args.sample_every == 0)):
        model.eval()
        prompts = [
            "The capital of France is",
            "The chemical symbol of gold is",
            "If yesterday was Friday, then tomorrow will be",
            "The opposite of hot is",
            "The planets of the solar system are:",
            "My favorite color is",
            "If 5*x + 3 = 13, then x is",
        ]
        engine = Engine(orig_model, tokenizer) # use orig_model to avoid recompilation
        for prompt in prompts:
            # [AI] documents in training start with a BOS token, so prompts must too
            tokens = tokenizer(prompt, prepend="<|bos|>")
            with disable_fp8(orig_model):
                sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
            print0(tokenizer.decode(sample[0]))
        model.train()

    # save checkpoint: at the end of the run, or every save_every steps, except at the first step or the resume step
    """
    [AI] Checkpointing: save at the end of the run, or every --save-every steps (not at step 0, and not right
    after a resume, since that checkpoint already exists). `orig_model.state_dict()` holds the raw
    (uncompiled) weights, so checkpoints don't depend on torch.compile. The optimizer state is sharded
    across ranks (ZeRO-style), so every rank participates and writes its own shard (rank=ddp_rank); the
    JSON metadata holds everything needed to rebuild the model and resume the loop (config, step,
    dataloader position, EMA loss...).
    """
    if last_step or (step > 0 and step != args.resume_from_step and args.save_every > 0 and step % args.save_every == 0):
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(), # model parameters
            optimizer.state_dict(), # optimizer state
            { # metadata saved as json
                "step": step,
                "val_bpb": val_bpb, # loss at last step
                "model_config": model_config_kwargs,
                "user_config": user_config, # inputs to the training script
                "device_batch_size": args.device_batch_size,
                "max_seq_len": args.max_seq_len,
                "total_batch_size": total_batch_size,
                "dataloader_state_dict": dataloader_state_dict,
                "loop_state": { # all loop state (other than step) so that we can resume training
                    "min_val_bpb": min_val_bpb,
                    "smooth_train_loss": smooth_train_loss,
                    "total_training_time": total_training_time,
                },
            },
            rank=ddp_rank,
        )

    # termination conditions (TODO: possibly also add loss explosions etc.)
    if last_step:
        break

    # -------------------------------------------------------------------------
    # single training step
    # evaluate the gradient
    synchronize()
    # [AI] -- one training step: gradient accumulation loop, schedule updates, optimizer step --
    t0 = time.time()
    """
    [AI] Forward + backward on one micro-batch. No gradient synchronization between GPUs happens here (the
    model is not wrapped in DDP); the optimizer averages gradients across ranks once per step, so
    accumulating many micro-steps costs no extra communication.
    """
    for micro_step in range(grad_accum_steps):
        # [AI] Forward pass: model(x, y) returns the mean cross-entropy over the (B*T) predicted tokens.
        loss = model(x, y)
        train_loss = loss.detach() # for logging
        loss = loss / grad_accum_steps # each .backward() is a grad sum => normalize loss here
        if scaler is not None:
            # [AI] fp16 path: backward on the scaled loss (see GradScaler above)
            scaler.scale(loss).backward()
        else:
            loss.backward()
        """
        [AI] GPU kernels are launched asynchronously, so while the GPU is still busy with the forward/backward
        above, the CPU already tokenizes/packs the next batch here (overlapping data loading with
        compute). The batch is copied into a persistent pinned->GPU buffer, queued behind the work already
        issued.
        """
        x, y, dataloader_state_dict = next(train_loader) # prefetch the next batch while the GPU is busy with forward/backward
    # step the optimizer
    """
    [AI] Optimizer step. First apply this step's schedules: every param group's LR is its base LR times `lrm`,
    and Muon groups also get the scheduled momentum and weight decay. (Python-side hyperparameter updates
    only; no GPU work.)
    """
    lrm = get_lr_multiplier(step)
    muon_momentum = get_muon_momentum(step)
    muon_weight_decay = get_weight_decay(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
            group["weight_decay"] = muon_weight_decay
    if scaler is not None:
        """
        [AI] Divide the gradients by the loss scale so the optimizer sees true gradients (and inf/nan can be
        detected)
        """
        scaler.unscale_(optimizer)
        # In distributed training, all ranks must agree on whether to skip the step.
        # Each rank may independently encounter inf/nan gradients, so we all-reduce
        # the found_inf flag (MAX = if any rank found inf, all ranks skip).
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        # [AI] skips the update if any gradient is inf/nan; then scaler.update() adapts the loss scale
        scaler.step(optimizer)
        scaler.update()
    else:
        """
        [AI] The update itself. Inside MuonAdamW this (a) averages/reduce-scatters gradients across GPUs, (b)
        applies Muon or AdamW to each parameter group, and (c) all-gathers the updated weights. It also
        does the weight decay.
        """
        optimizer.step()
    """
    [AI] Clear gradients for the next step. set_to_none=True frees the .grad tensors instead of zero-filling
    them (saves a memset and memory; the next backward simply allocates them again).
    """
    model.zero_grad(set_to_none=True)
    """
    [AI] Note: .item() copies a GPU scalar to the CPU, which forces a host-device synchronization (the CPU
    waits until the GPU has finished this step). We do it once per optimizer step, not per micro-step,
    which keeps the GPU queue full during accumulation. It also guarantees that the dt measured below is
    the true step time.
    """
    train_loss_f = train_loss.item() # .item() is a CPU-GPU sync point
    synchronize()
    t1 = time.time()
    dt = t1 - t0
    # -------------------------------------------------------------------------

    """
    [AI] Logging / diagnostics (CONCEPT: EMA smoothing, MFU). Per-step loss is noisy, so we also keep an
    exponential moving average: ema <- 0.9 * ema + 0.1 * loss.
    """
    # logging (CPU action only)
    ema_beta = 0.9 # EMA decay factor for some smoothing just for nicer logging
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f # EMA the training loss
    """
    [AI] Because the EMA starts at 0 it is biased low early on; dividing by (1 - beta^(t+1)) corrects that (the
    same "bias correction" trick used by Adam).
    """
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1)) # debias the EMA
    pct_done = 100 * step / num_iterations
    """
    [AI] Throughput (tokens/second, all GPUs combined) and MFU: the fraction of the GPUs' peak bf16 FLOP/s that
    goes into useful model math (flops_per_token * tokens / time / peak). It is a standard measure of how
    efficiently the hardware is used; values well below 100% are normal (memory-bound ops, communication,
    data loading...).
    """
    tok_per_sec = int(total_batch_size / dt)
    flops_per_sec = num_flops_per_token * total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    """
    [AI] the first ~10 steps are excluded from total time / ETA: they include torch.compile warmup and cold
    caches
    """
    if step > 10:
        total_training_time += dt # only count the time after the first 10 steps
    # Calculate ETA based on average time per step (excluding first 10 steps)
    steps_done = step - 10
    if steps_done > 0:
        avg_time_per_step = total_training_time / steps_done
        remaining_steps = num_iterations - step
        eta_seconds = remaining_steps * avg_time_per_step
        eta_str = f" | eta: {eta_seconds/60:.1f}m"
    else:
        eta_str = ""
    """
    [AI] data position (epoch, parquet file index, row-group index) shown in the log so you can see data
    progress
    """
    epoch = f"{dataloader_state_dict['epoch']} pq: {dataloader_state_dict['pq_idx']} rg: {dataloader_state_dict['rg_idx']}"
    print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f} | epoch: {epoch} | total time: {total_training_time/60:.2f}m{eta_str}")
    # [AI] wandb logging is throttled to every 100 steps to reduce overhead and network traffic
    if step % 100 == 0:
        log_data = {
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "train/loss": debiased_smooth_loss,
            "train/lrm": lrm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/mfu": mfu,
            "train/epoch": epoch,
        }
        wandb_run.log(log_data)

    # state update
    # [AI] True for the first iteration of this process (fresh or resumed)
    first_step_of_run = (step == 0) or (resuming and step == args.resume_from_step)
    step += 1

    # The garbage collector is sadly a little bit overactive and for some poorly understood reason,
    # it spends ~500ms scanning for cycles quite frequently, just to end up cleaning up very few tiny objects each time.
    # So we manually manage and help it out here
    """
    [AI] Python's cyclic garbage collector is a surprisingly noticeable source of stalls in a long training
    loop. The trick: after the first step (when all the setup objects exist) collect once, `freeze` the
    survivors so the GC never scans them again, and disable automatic GC entirely. A manual collect every
    5000 steps is a safety net. Nothing here involves the GPU; it just removes periodic CPU pauses.
    """
    if first_step_of_run:
        gc.collect() # manually collect a lot of garbage from setup
        gc.freeze() # immediately freeze all currently surviving objects and exclude them from GC
        gc.disable() # nuclear intervention here: disable GC entirely except:
    elif step % 5000 == 0: # every 5000 steps...
        gc.collect() # manually collect, just to be safe for very, very long runs

# print a few more stats
# [AI] Final report: peak GPU memory (allocated) and total timing/validation summary.
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
if val_bpb is not None:
    print0(f"Minimum validation bpb: {min_val_bpb:.6f}")

# cleanup
# [AI] Flush logs, then tear down the distributed process group so all ranks exit cleanly.
wandb_run.finish() # wandb run finish
compute_cleanup()
