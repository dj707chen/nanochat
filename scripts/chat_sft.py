# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Supervised fine-tuning (SFT) the model.
Run as:

python -m scripts.chat_sft

Or torchrun for training:

torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft -- --device-batch-size=16
"""

"""
[AI] OVERVIEW: Supervised fine-tuning (SFT). The pretrained "base" model only knows how to continue raw text.
Here we keep training it (same next-token-prediction objective) but on *conversations* rendered with
special chat tokens (<|user_start|>, <|assistant_start|>, ...), so it learns to behave like an assistant.
The key differences from pretraining: (1) the data is a mixture of chat/QA tasks, (2) the loss is computed
ONLY on assistant tokens (loss masking), and (3) conversations are packed into fixed-size rows of tokens.
(gc is imported to manually control Python's garbage collector during the training loop; see the end of
the loop.)
"""
import gc
import argparse
import os
"""
[AI] Use CUDA "expandable segments" in PyTorch's caching allocator. This is a memory-allocator setting that can
reduce fragmentation of GPU memory, so fewer spurious out-of-memory errors. It must be set before CUDA is
first used, which is why it sits between the imports (before torch touches the GPU).
"""
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import time
from collections.abc import Collection, Iterator
import wandb
import torch
from torch import Tensor
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, get_base_dir, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized
from nanochat.gpt import GPT
from nanochat.tokenizer import get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint, load_model, load_optimizer_state
from nanochat.loss_eval import evaluate_bpb
import torch.distributed as dist
from nanochat.flash_attention import HAS_FA3
from nanochat.engine import Engine
from scripts.chat_eval import run_chat_eval

"""
[AI] Tasks are datasets of *conversations* (lists of {role, content} messages). TaskMixture concatenates
several of them into one dataset that is deterministically shuffled, so SmolTalk / MMLU / GSM8K examples
are interleaved.
"""
from tasks.common import TaskMixture
from tasks.gsm8k import GSM8K
from tasks.mmlu import MMLU
from tasks.smoltalk import SmolTalk

# -----------------------------------------------------------------------------
# CLI arguments
"""
[AI] All hyperparameters are command-line flags. Many default to None, meaning "inherit the value that was used
for pretraining" (looked up from the base checkpoint's metadata further below), so SFT continues with
consistent settings.
"""
parser = argparse.ArgumentParser(description="Supervised fine-tuning (SFT) the model")
# Logging
# [AI] wandb run name. The special value "dummy" means no experiment logging at all (see DummyWandb below).
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# Model loading
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
"""
[AI] Warm start: if 1, restore the optimizer's internal state (e.g. momentum buffers) from the pretrained
checkpoint so the first SFT steps aren't "cold". Learning rates are reset afterwards (see the optimizer
section).
"""
parser.add_argument("--load-optimizer", type=int, default=1, help="warm-start optimizer from pretrained checkpoint (0=no, 1=yes)")
# Training horizon
"""
[AI] Number of optimizer steps. -1 means "run until we have consumed the whole SFT dataset once" (one epoch of
the mixture); the data loader below then decides when to stop.
"""
parser.add_argument("--num-iterations", type=int, default=-1, help="number of optimization steps (-1 = full epoch)")
# Batch sizes (default: inherit from pretrained checkpoint)
"""
[AI] Row length (in tokens) of every training example after packing; a "row" is one sequence the model sees per
forward pass.
"""
parser.add_argument("--max-seq-len", type=int, default=None, help="max context length (default: inherit from pretrain)")
# [AI] Rows per forward/backward pass on ONE GPU (micro-batch). Larger = faster but more memory.
parser.add_argument("--device-batch-size", type=int, default=None, help="per-device batch size (default: inherit from pretrain)")
"""
[AI] Tokens consumed per optimizer step across ALL GPUs. If this is bigger than what fits in one pass
(device_batch_size * max_seq_len * num_gpus), gradient accumulation (several passes per step) makes up the
difference.
"""
parser.add_argument("--total-batch-size", type=int, default=None, help="total batch size in tokens (default: inherit from pretrain)")
# Optimization (default: inherit from pretrained checkpoint)
"""
[AI] The model uses different optimizers per parameter type: AdamW for embeddings / unembedding (output head),
Muon (an orthogonalizing momentum optimizer) for the 2D weight matrices in the transformer blocks.
"""
parser.add_argument("--embedding-lr", type=float, default=None, help="learning rate for embedding parameters (Adam) (default: inherit from pretrain)")
parser.add_argument("--unembedding-lr", type=float, default=None, help="learning rate for unembedding parameters (Adam) (default: inherit from pretrain)")
parser.add_argument("--matrix-lr", type=float, default=None, help="learning rate for matrix parameters (Muon) (default: inherit from pretrain)")
"""
[AI] LR schedule knobs (see get_lr_multiplier below): start at init_lr_frac * base LR, optional warmup,
constant plateau, then linear warmdown down to final_lr_frac * initial LR over the last warmdown_ratio of
training.
"""
parser.add_argument("--init-lr-frac", type=float, default=0.8, help="initial LR as fraction of base LR")
parser.add_argument("--warmup-ratio", type=float, default=0.0, help="ratio of iterations for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.5, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.0, help="final LR as fraction of initial LR")
# Evaluation
"""
[AI] Periodic evaluation: validation bits-per-byte (bpb) is cheap and teacher-forced; ChatCORE (a mean of task
accuracies, see below) needs real generation, so it is much slower and is limited by the max-problems
flags.
"""
parser.add_argument("--eval-every", type=int, default=200, help="evaluate val bpb every N steps (-1 = disable)")
"""
[AI] Total number of validation tokens (summed over all GPUs) used to estimate val bpb; 40*524288 is roughly
21M tokens.
"""
parser.add_argument("--eval-tokens", type=int, default=40*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--chatcore-every", type=int, default=200, help="evaluate ChatCORE metric every N steps (-1 = disable)")
parser.add_argument("--chatcore-max-cat", type=int, default=-1, help="max problems per categorical task for ChatCORE")
parser.add_argument("--chatcore-max-sample", type=int, default=24, help="max problems per generative task for ChatCORE")
# Data mixture
"""
[AI] Task-mixture knobs: a task is "oversampled" simply by repeating it N times in the mixture (see train_tasks
below).
"""
parser.add_argument("--mmlu-epochs", type=int, default=3, help="number of epochs of MMLU in training mixture (teaches Multiple Choice)")
parser.add_argument("--gsm8k-epochs", type=int, default=4, help="number of epochs of GSM8K in training mixture (teaches Math and Tool Use)")
args = parser.parse_args()
"""
[AI] Snapshot of the CLI arguments as given (before None defaults are replaced by inherited values); it is
stored in wandb and in the saved checkpoint metadata.
"""
user_config = vars(args).copy()
# -----------------------------------------------------------------------------

# Compute init
"""
[AI] Compute setup. compute_init picks the device and, when launched with torchrun, initializes distributed
data parallel (DDP): one process per GPU, each with its own rank, all training the same model on different
data.
"""
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
# [AI] Only rank 0 does logging / printing / wandb so output isn't duplicated N times.
master_process = ddp_rank == 0
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")
"""
[AI] CUDA kernels launch asynchronously: Python returns before the GPU has finished. Accurate wall-clock timing
therefore requires torch.cuda.synchronize(). On CPU/MPS these are no-ops (and memory stats are reported as
0).
"""
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    """
    [AI] Peak hardware FLOPs/s of this GPU, used below to compute MFU (Model FLOPs Utilization = achieved FLOPs
    / peak FLOPs).
    """
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')  # MFU not meaningful for CPU/MPS

# wandb logging init
"""
[AI] wandb is only used on the master rank and only if --run was given; otherwise a stub object with the same
interface (.log/.finish) silently discards everything, so the training code needs no if-statements.
"""
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat-sft", name=args.run, config=user_config)

# Flash Attention status
"""
[AI] Flash Attention 3 is a fused, memory-efficient attention kernel (only on supported GPUs); without it the
model falls back to PyTorch's scaled_dot_product_attention (SDPA), which is functionally the same but
typically slower.
"""
if not HAS_FA3:
    print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback. Training will be less efficient.")

# Load the model and tokenizer
"""
[AI] Load the pretrained *base* checkpoint (not a chat model yet). phase="train" puts the model in training
mode. meta is the checkpoint's metadata dict (training config of the pretraining run, etc.).
"""
model, tokenizer, meta = load_model("base", device, phase="train", model_tag=args.model_tag, step=args.model_step)

# Inherit training hyperparameters from pretrained checkpoint (None = inherit, explicit value = override)
"""
[AI] Resolve hyperparameters: for each setting, an explicit CLI value wins; if None we take the pretraining
run's value; if that is also missing we use the hard-coded fallback. Matching pretraining (e.g. the LRs)
is a sensible default for fine-tuning, and we print a NOTE when the user's value differs from the
pretrained one.
"""
pretrain_user_config = meta.get("user_config", {})
for name, fallback, source in [
    ("max_seq_len",       2048,  meta),
    ("device_batch_size", 32,    meta),
    ("total_batch_size",  524288, meta),
    ("embedding_lr",      0.3,   pretrain_user_config),
    ("unembedding_lr",    0.004, pretrain_user_config),
    ("matrix_lr",         0.02,  pretrain_user_config),
]:
    arg_val = getattr(args, name)
    pretrain_val = source.get(name)
    if arg_val is None:
        resolved = pretrain_val if pretrain_val is not None else fallback
        setattr(args, name, resolved)
        print0(f"Inherited {name}={resolved} from pretrained checkpoint")
    elif pretrain_val is not None and arg_val != pretrain_val:
        print0(f"NOTE: --{name.replace('_', '-')}={arg_val} overrides pretrained value of {pretrain_val}")
    else:
        print0(f"Using {name}={arg_val}")

"""
[AI] torch.compile traces the model and generates fused GPU kernels, which usually speeds up training/eval.
dynamic=False means shapes are treated as static: it specializes on the fixed (device_batch_size,
max_seq_len) batch shape, and a different shape would trigger a recompile. That is why the SFT data loader
always yields full, fixed-size rows (it pads instead of emitting shorter rows). orig_model is kept as a
handle to the uncompiled module for the generation-based eval (Engine) and for saving checkpoints (keys
without the compile wrapper prefix).
"""
orig_model = model
# [AI] torch.compile returns a wrapper that passes attribute and method access through to the GPT inside it. It is
# [AI] annotated as GPT so the editor still knows what `model.` offers; `type: ignore` is there because the
# [AI] declared return type of torch.compile is just "a callable".
model: GPT = torch.compile(model, dynamic=False) # type: ignore[assignment]
depth = model.config.n_layer
# [AI] Estimated FLOPs for one token's forward+backward pass; used only for reporting total FLOPs and MFU.
num_flops_per_token = model.estimate_flops()
"""
[AI] Batch-size arithmetic. One forward/backward on one GPU processes device_batch_size rows of max_seq_len
tokens. All GPUs together process world_tokens_per_fwdbwd tokens per pass. To reach total_batch_size
tokens per optimizer step we run grad_accum_steps passes and sum their gradients. The effective batch
(hence the optimization behavior) stays the same no matter how many GPUs / how large a micro-batch you
use; only memory and speed change.
"""
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len # tokens per iteration for a single rank
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size # total tokens per iteration for all ranks
assert args.total_batch_size % world_tokens_per_fwdbwd == 0, f"total_batch_size ({args.total_batch_size}) must be a multiple of {world_tokens_per_fwdbwd}."
grad_accum_steps = args.total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {args.total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")
"""
[AI] token_bytes[i] = number of UTF-8 bytes of token i (0 for special tokens). Used by evaluate_bpb to turn
per-token loss into bits per byte, a metric that doesn't depend on the tokenizer's vocabulary.
"""
token_bytes = get_token_bytes(device=device)

# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
# Note that pretraining ramps weight_decay to zero by end of pretraining, so SFT continues with zero
"""
[AI] Note there is no DDP wrapper around the model: the optimizer itself synchronizes gradients across ranks
(reduce-scatter / all-reduce inside MuonAdamW.step), so during gradient accumulation no communication
happens until the single optimizer.step() per iteration.
"""
optimizer = model.setup_optimizer(unembedding_lr=args.unembedding_lr, embedding_lr=args.embedding_lr, matrix_lr=args.matrix_lr, weight_decay=0.0)

# Optionally warm-start optimizer from pretrained checkpoint (momentum buffers etc.)
# Note: load_state_dict overwrites param_group metadata (LRs, betas, etc.) with the
# pretrained values. Since pretraining warmdown brings LRs to ~0, we must save and
# restore our fresh SFT LRs after loading.
base_dir = get_base_dir()
"""
[AI] Each rank loads its own optimizer shard (optimizer state is sharded across ranks). Restoring momentum
buffers means the first SFT steps start from sensible running statistics; the LRs saved in the file are
overwritten again below.
"""
if args.load_optimizer:
    optimizer_data = load_optimizer_state("base", device, rank=ddp_rank, model_tag=args.model_tag, step=args.model_step)
    if optimizer_data is not None:
        base_lrs = [group["lr"] for group in optimizer.param_groups]
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr
        print0("Loaded optimizer state from pretrained checkpoint (momentum buffers only, LRs reset)")
    else:
        print0("WARNING: optimizer checkpoint not found, starting with fresh optimizer (slightly worse)")

# GradScaler for fp16 training (bf16/fp32 don't need it)
"""
[AI] fp16 has a small numeric range, so gradients can underflow to 0. GradScaler multiplies the loss by a large
scale before backward (and divides gradients later) to avoid that; it also skips steps with inf/NaN grads.
bf16 and fp32 have enough dynamic range, so no scaler is needed.
"""
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# Override the initial learning rate as a fraction of the base learning rate
"""
[AI] Start at init_lr_frac (default 0.8) of the base LRs: SFT begins a bit gentler than the pretraining peak.
"initial_lr" is stored so the scheduler can later set lr = initial_lr * multiplier each step.
"""
for group in optimizer.param_groups:
    group["lr"] = group["lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]

# SFT data mixture and DataLoader
"""
[AI] The SFT mixture (CONCEPT: multi-task fine-tuning on conversations). SmolTalk teaches general chat; MMLU
(multiple-choice questions) teaches answering multiple-choice; GSM8K (grade-school math with calculator
tool calls) teaches step-by-step math and tool use. Repeating MMLU / GSM8K N times in the list = N epochs
of them, because TaskMixture shuffles all (task, example) pairs together deterministically.
"""
train_tasks = [
    SmolTalk(split="train"), # 460K rows of general conversations
    *[MMLU(subset="all", split="auxiliary_train") for _ in range(args.mmlu_epochs)], # 100K rows per epoch
    *[GSM8K(subset="main", split="train") for _ in range(args.gsm8k_epochs)], # 8K rows per epoch
]
train_dataset = TaskMixture(train_tasks)
print0(f"Training mixture: {len(train_dataset):,} rows (MMLU x{args.mmlu_epochs}, GSM8K x{args.gsm8k_epochs})")
"""
[AI] Validation mixture: held-out splits, with MMLU/GSM8K truncated (stop=...) so the task proportions in
validation roughly match the proportions in the training mixture.
"""
val_dataset = TaskMixture([
    SmolTalk(split="test"), # 24K rows in test set
    MMLU(subset="all", split="test", stop=5200), # 14K rows in test set, use only 5.2K to match the train ratios
    GSM8K(subset="main", split="test", stop=420), # 1.32K rows in test set, use only 420 to match the train ratios
]) # total: 24K + 5.2K + 0.42K ~= 29.6K rows
# DataLoader is defined here, it emits inputs, targets : 2D tensors of shape (device_batch_size, max_seq_len)
# A big problem is that we don't know the final num_iterations in advance. So we create
# these two global variables and update them from within the data generator.
"""
[AI] The data loader yields (inputs, targets), each (device_batch_size, max_seq_len). targets are inputs
shifted left by one (next-token prediction); positions we do not want to learn from hold -1, which
cross-entropy ignores. Because the number of steps is unknown up front when training for "one epoch", the
generator communicates progress through these globals (it flips last_step and updates approx_progress /
current_epoch as it consumes data).
"""
last_step = False # we will toggle this to True when we reach the end of the training dataset
approx_progress = 0.0 # will go from 0 to 1 over the course of the epoch
current_epoch = 1 # track epoch for logging
"""
[AI] CONCEPT - data packing. Conversations have very different lengths. Feeding one conversation per row and
padding to max_seq_len would waste a lot of compute on padding tokens (padding wastes FLOPs because the
model still processes those positions). Instead we pack several whole conversations into each fixed-length
row. We use a greedy "best fit" strategy: always insert the longest buffered conversation that still fits
in the space that is left. Whatever space cannot be filled is padded (not truncated), so no training data
is thrown away. Each row starts at a conversation boundary, i.e. with <|bos|>. Distributed: rank r reads
dataset items r, r+world, r+2*world, ... so ranks never train on the same example in a pass.
"""
def sft_data_generator_bos_bestfit(split: str, buffer_size: int = 100) -> Iterator[tuple[Tensor, Tensor]]:
    """
    BOS-aligned dataloader for SFT with bestfit-pad packing.

    Each row in the batch starts with BOS (beginning of a conversation).
    Conversations are packed using best-fit algorithm. When no conversation fits,
    the row is padded (instead of cropping) to ensure no tokens are ever discarded.
    Padding positions have targets masked with -1 (ignore_index for cross-entropy).
    """
    global last_step, approx_progress, current_epoch
    """
    [AI] Which dataset to read; the val loader is rebuilt per evaluation, so it always starts again at example
    0.
    """
    assert split in {"train", "val"}, "split must be 'train' or 'val'"
    dataset = train_dataset if split == "train" else val_dataset
    dataset_size = len(dataset)
    assert dataset_size > 0
    """
    [AI] Each row needs max_seq_len + 1 tokens: inputs = row[:-1] and targets = row[1:], which are both
    max_seq_len long.
    """
    row_capacity = args.max_seq_len + 1  # +1 for target at last position
    bos_token = tokenizer.get_bos_token_id()

    # Conversation buffer: list of (token_ids, loss_mask) tuples
    """
    [AI] Look-ahead pool of already-tokenized conversations from which best-fit picks. Larger buffer_size =
    better packing (less padding) at the cost of more CPU work per pick (linear scan of the buffer, in
    pure Python).
    """
    conv_buffer: list[tuple[list[int], list[int]]] = []
    """
    [AI] cursor = next dataset index to fetch/tokenize (runs ahead of what has actually been used because of
    the buffer); consumed = number of conversations really placed into rows. consumed (not cursor) is used
    for progress/stopping.
    """
    cursor = ddp_rank  # Each rank processes different conversations (for fetching)
    consumed = ddp_rank  # Track actual consumption separately from buffering
    epoch = 1
    it = 0  # iteration counter

    """
    [AI] Tokenize more conversations until the buffer is full. render_conversation returns (ids, mask) where
    mask[i]=1 only for tokens the assistant should learn: assistant text, python tool calls and the
    <|assistant_end|> token. Mask is 0 for BOS, user messages, special-token markers and tool *outputs*
    (those come from the calculator at inference time, not from the model).
    """
    def refill_buffer() -> None:
        nonlocal cursor, epoch
        while len(conv_buffer) < buffer_size:
            conversation = dataset[cursor]
            ids, mask = tokenizer.render_conversation(conversation)
            conv_buffer.append((ids, mask))
            """
            [AI] Wrap-around: if we run past the end of the dataset we loop back to the start and count a new
            epoch.
            """
            cursor += ddp_world_size
            if cursor >= dataset_size:
                cursor = cursor % dataset_size
                epoch += 1
                # Note: last_step is now triggered based on consumption, not fetching

    while True:
        """
        [AI] Build one micro-batch: device_batch_size rows, each filled to row_capacity tokens by repeated
        best-fit selection.
        """
        rows = []
        mask_rows = []
        row_lengths = []  # Track actual content length (excluding padding) for each row
        for _ in range(args.device_batch_size):
            row = []
            mask_row = []
            padded = False
            # [AI] Fill this row until it is full or nothing fits any more.
            while len(row) < row_capacity:
                # Ensure buffer has conversations
                while len(conv_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - len(row)

                # Find largest conversation that fits entirely
                """
                [AI] Best-fit = pick the largest buffered conversation whose length is <= the remaining space
                (leaves the least waste).
                """
                best_idx = -1
                best_len = 0
                for i, (conv, _) in enumerate(conv_buffer):
                    conv_len = len(conv)
                    if conv_len <= remaining and conv_len > best_len:
                        best_idx = i
                        best_len = conv_len

                if best_idx >= 0:
                    # Found a conversation that fits - use it entirely
                    conv, conv_mask = conv_buffer.pop(best_idx)
                    row.extend(conv)
                    mask_row.extend(conv_mask)
                    consumed += ddp_world_size  # Track actual consumption
                else:
                    # No conversation fits - pad the remainder instead of cropping
                    # This ensures we never discard any tokens
                    """
                    [AI] PERFORMANCE: padded positions still go through the model (wasted FLOPs), but they
                    never contribute to the loss (targets are set to -1 for them below). Packing by best
                    fit keeps this waste small.
                    """
                    content_len = len(row)
                    """
                    [AI] Pad with BOS (any valid token id would do, since these positions are masked out of the
                    loss).
                    """
                    row.extend([bos_token] * remaining)  # Pad with BOS tokens
                    mask_row.extend([0] * remaining)
                    padded = True
                    break  # Row is now full (with padding)

            # Track content length: full row if no padding, otherwise the length before padding
            # [AI] row_lengths records where real content ends, used below to mask padded target positions.
            if padded:
                row_lengths.append(content_len)
            else:
                row_lengths.append(row_capacity)
            rows.append(row[:row_capacity])
            mask_rows.append(mask_row[:row_capacity])

        # Stopping condition to respect num_iterations, if given
        """
        [AI] Training stops either after num_iterations batches (if given) or when the whole dataset has been
        consumed (below).
        """
        it += 1
        if 0 < args.num_iterations <= it and split == "train":
            last_step = True

        # Update progress tracking (based on consumed, not cursor, to account for buffering)
        if split == "train":
            current_epoch = epoch
            if args.num_iterations > 0:
                approx_progress = it / args.num_iterations
            else:
                approx_progress = consumed / dataset_size
            # Trigger last_step when we've consumed enough (instead of when cursor wraps)
            if consumed >= dataset_size:
                last_step = True

        # Build tensors
        """
        [AI] Build tensors. pin_memory (page-locked host memory) + non_blocking=True lets the host-to-GPU copy
        run asynchronously so it can overlap with GPU compute. Inputs are the row minus its last token;
        targets are the row minus its first token (shift by one: at position t, predict token t+1).
        """
        use_cuda = device_type == "cuda"
        batch_tensor = torch.tensor(rows, dtype=torch.long, pin_memory=use_cuda)
        inputs = batch_tensor[:, :-1].to(device=device, dtype=torch.int32, non_blocking=use_cuda).contiguous()
        targets = batch_tensor[:, 1:].to(device=device, dtype=torch.int64, non_blocking=use_cuda).contiguous()

        # Apply the loss mask from render_conversation (mask=1 for assistant completions,
        # mask=0 for user prompts, BOS, special tokens, tool outputs). mask[1:] aligns
        # with targets (shifted by 1). Unmasked positions get -1 (ignore_index).
        """
        [AI] LOSS MASKING: the model is trained to imitate only the assistant. Targets that correspond to user
        text / special tokens / tool outputs are replaced by -1, which F.cross_entropy(ignore_index=-1)
        skips entirely, so they contribute neither loss nor gradient (the model still *reads* them as
        context).
        """
        mask_tensor = torch.tensor(mask_rows, dtype=torch.int8)
        mask_targets = mask_tensor[:, 1:].to(device=device)
        targets[mask_targets == 0] = -1

        # Mask out padding positions in targets (set to -1 = ignore_index)
        # For each row, positions >= (content_length - 1) in targets should be masked
        """
        [AI] targets[j] is the token at row position j+1, so row positions >= content_len (padding) correspond
        to targets at index >= content_len-1. These are already 0 in the mask (padding mask is 0 above),
        so this is a second, explicit safeguard that padding never contributes to the loss.
        """
        for i, content_len in enumerate(row_lengths):
            if content_len < row_capacity:
                targets[i, content_len-1:] = -1

        yield inputs, targets

"""
[AI] A generator object for training, and a factory for fresh validation generators (so every eval sees the
same data).
"""
train_loader = sft_data_generator_bos_bestfit("train")
build_val_loader = lambda: sft_data_generator_bos_bestfit("val")
progress = 0 # will go from 0 to 1 over the course of the epoch

# Learning rate schedule (linear warmup, constant, linear warmdown)
# Same shape as base_train but uses progress (0→1) instead of absolute step counts,
# because SFT doesn't always know num_iterations in advance (dataset-driven stopping).
"""
[AI] CONCEPT - LR schedule as a multiplier in [0, 1] applied to each parameter group's initial LR: warmup (ramp
0 -> 1) -> constant 1.0 -> linear warmdown to final_lr_frac. With the defaults (warmup_ratio=0,
warmdown_ratio=0.5, final_lr_frac=0) the LR is flat for the first half of training and decays linearly to
0 in the second half. progress is the fraction of training done (0..1).
"""
def get_lr_multiplier(progress: float) -> float:
    """
    [AI] The tiny 1e-8 keeps the multiplier from being exactly zero on the very first step. When warmup_ratio=0
    this branch is never taken, so there is no division by zero.
    """
    if progress < args.warmup_ratio:
        return (progress + 1e-8) / args.warmup_ratio
    elif progress <= 1.0 - args.warmdown_ratio:
        return 1.0
    else:
        """
        [AI] decay goes 0 -> 1 across the warmdown phase; the result linearly interpolates from 1.0 to
        final_lr_frac.
        """
        decay = (progress - (1.0 - args.warmdown_ratio)) / args.warmdown_ratio
        return (1 - decay) * 1.0 + decay * args.final_lr_frac

# Momentum scheduler for Muon optimizer
"""
[AI] Muon's momentum coefficient is ramped from 0.85 to 0.95 over the first 300 steps (the same schedule shape
that base_train.py uses): less inertia early when gradients are changing quickly, more smoothing later.
"""
def get_muon_momentum(it: int) -> float:
    frac = min(it / 300, 1)
    momentum = (1 - frac) * 0.85 + frac * 0.95
    return momentum

# -----------------------------------------------------------------------------
# Training loop
"""
[AI] Main loop. Each iteration = [maybe eval] -> [maybe checkpoint] -> forward/backward over grad_accum_steps
micro-batches -> one optimizer step -> logging. Prefetch the first batch so the loop body can always
assume (x, y) is ready.
"""
x, y = next(train_loader) # prefetch the very first batch of data
min_val_bpb = float("inf")
"""
[AI] The raw per-step loss is noisy, so we log an exponential moving average (EMA); because it starts at 0 it
is biased low early on, which is corrected ("debiased") at logging time, as in Adam.
"""
smooth_train_loss = 0 # EMA of training loss
ema_beta = 0.9 # EMA decay factor
total_training_time = 0 # total wall-clock time of training
step = 0
while True:
    """
    [AI] Cumulative training FLOPs so far (FLOPs/token * tokens per step * steps), only used as an x-axis for
    plots.
    """
    flops_so_far = num_flops_per_token * args.total_batch_size * step

    # Synchronize last_step across all ranks to avoid hangs in the distributed setting
    """
    [AI] Each rank runs its own data generator and could decide to stop at a slightly different iteration. If
    one rank left the loop while others still entered a collective operation (all-reduce, ...), the job
    would hang. So we take the MAX of last_step across ranks: if any rank is done, every rank is done.
    (.item() forces a tiny GPU->CPU sync.)
    """
    if ddp:
        last_step_tensor = torch.tensor(last_step, dtype=torch.int32, device=device)
        dist.all_reduce(last_step_tensor, op=dist.ReduceOp.MAX)
        last_step = bool(last_step_tensor.item())

    # once in a while: evaluate the val bpb (all ranks participate)
    """
    [AI] Validation: teacher-forced loss on held-out conversations, reported as bits per byte. evaluate_bpb
    sums the loss over target tokens (ignoring masked / special tokens) and divides by their total UTF-8
    byte count and ln(2), giving a number comparable across tokenizers. Because user tokens are masked to
    -1, it measures how well the model predicts the *assistant* part. Lower is better.
    """
    if last_step or (args.eval_every > 0 and step % args.eval_every == 0):
        model.eval()
        val_loader = build_val_loader()
        # [AI] Number of micro-batches per rank so that all ranks together see about eval_tokens tokens.
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        """
        [AI] evaluate_bpb runs under torch.no_grad (no autograd graph is stored, saving memory) and, with DDP,
        sums the per-rank numerators/denominators with all-reduce before dividing.
        """
        val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "val/bpb": val_bpb,
        })
        model.train()

    # once in a while: estimate the ChatCORE metric (all ranks participate)
    # use the original uncompiled model because the inputs keep changing shape
    """
    [AI] ChatCORE: accuracy on several benchmark tasks (ARC, MMLU, GSM8K, HumanEval), each centered so a
    random-guess baseline maps to 0 and perfect maps to 1, then averaged. This needs actual text
    GENERATION (Engine uses a KV cache, so each new token only computes attention for the newest position
    instead of re-running the whole sequence) and is much slower than val bpb, hence the max-problem
    limits and the less frequent schedule.
    """
    chatcore_results = {}
    if args.chatcore_every > 0 and (last_step or (step > 0 and step % args.chatcore_every == 0)):
        model.eval()
        engine = Engine(orig_model, tokenizer)
        all_tasks = ['ARC-Easy', 'ARC-Challenge', 'MMLU', 'GSM8K', 'HumanEval']
        categorical_tasks = {'ARC-Easy', 'ARC-Challenge', 'MMLU'}
        """
        [AI] Chance accuracy per task: 4-way multiple choice -> 0.25; free-form generation (GSM8K, HumanEval)
        -> 0.
        """
        baseline_accuracies = {
            'ARC-Easy': 0.25, 'ARC-Challenge': 0.25, 'MMLU': 0.25,
            'GSM8K': 0.0, 'HumanEval': 0.0,
        }
        task_results: dict[str, float] = {}
        for task_name in all_tasks:
            """
            [AI] Categorical tasks (multiple-choice) are scored by comparing logits of the answer letters and
            are cheap, whereas generative tasks need full sampling, so they have their own (smaller) cap.
            """
            limit = args.chatcore_max_cat if task_name in categorical_tasks else args.chatcore_max_sample
            max_problems = None if limit < 0 else limit  # -1 means no limit
            acc = run_chat_eval(task_name, orig_model, tokenizer, engine,
                                batch_size=args.device_batch_size, max_problems=max_problems)
            task_results[task_name] = acc
            print0(f"  {task_name}: {100*acc:.2f}%")
        # Compute ChatCORE metrics (mean centered accuracy, ranges from 0=random to 1=perfect)
        # [AI] Centered accuracy = (acc - baseline) / (1 - baseline): 0 = chance level, 1 = perfect.
        def centered_mean(tasks: Collection[str]) -> float:
            return sum((task_results[t] - baseline_accuracies[t]) / (1.0 - baseline_accuracies[t]) for t in tasks) / len(tasks)
        chatcore = centered_mean(all_tasks)
        chatcore_cat = centered_mean(categorical_tasks)
        print0(f"Step {step:05d} | ChatCORE: {chatcore:.4f} | ChatCORE_cat: {chatcore_cat:.4f}")
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "chatcore_metric": chatcore,
            "chatcore_cat": chatcore_cat,
            **{f"chatcore/{task_name}": acc for task_name, acc in task_results.items()},
        })
        model.train()

    # save checkpoint at the end of the run (all ranks participate so each saves its optimizer shard)
    """
    [AI] Checkpoint: model weights, optimizer state (sharded per rank, hence every rank calls save_checkpoint)
    and a metadata dict (config needed to rebuild the model, plus the user's CLI config). We save
    orig_model's weights (the uncompiled module) so the files load into a plain model. Saved under
    chatsft_checkpoints/<tag>.
    """
    if last_step:
        output_dirname = args.model_tag if args.model_tag else f"d{depth}" # e.g. d12
        checkpoint_dir = os.path.join(base_dir, "chatsft_checkpoints", output_dirname)
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(),
            optimizer.state_dict(),
            {
                "step": step,
                "val_bpb": val_bpb, # loss at last step
                "model_config": {
                    "sequence_len": args.max_seq_len,
                    "vocab_size": tokenizer.get_vocab_size(),
                    "n_layer": depth,
                    "n_head": model.config.n_head,
                    "n_kv_head": model.config.n_kv_head,
                    "n_embd": model.config.n_embd,
                    "window_pattern": model.config.window_pattern,
                },
                "user_config": user_config, # inputs to the training script
            },
            rank=ddp_rank,
        )

    if last_step:
        break

    # -------------------------------------------------------------------------
    # single training step
    # evaluate the gradient
    # [AI] Synchronize so t0 / t1 measure real GPU time (kernel launches are asynchronous).
    synchronize()
    t0 = time.time()
    """
    [AI] One optimizer step with gradient accumulation: run grad_accum_steps forward+backward passes, each
    adding its gradient into .grad, then update the weights once. Mathematically this equals one big batch
    of total_batch_size tokens.
    """
    for micro_step in range(grad_accum_steps):
        """
        [AI] Forward pass with targets: the model returns the mean cross-entropy over positions whose target is
        not -1, i.e. over assistant tokens only.
        """
        loss = model(x, y)
        """
        [AI] detach() (no .item()) avoids a GPU->CPU sync inside the micro-step loop; only the last
        micro-batch's loss is logged.
        """
        train_loss = loss.detach() # for logging
        loss = loss / grad_accum_steps # each .backward() is a grad sum => normalize loss here
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        """
        [AI] Data loading (CPU: tokenization / packing / host->device copy) runs while the GPU is still busy
        with the asynchronously launched backward pass, so the data prep is mostly hidden behind GPU
        compute.
        """
        x, y = next(train_loader) # prefetch the next batch while the GPU is busy with forward/backward
        """
        [AI] approx_progress comes from the data generator (which is already prefetching ahead), so take a
        running max.
        """
        progress = max(progress, approx_progress) # only increase progress monotonically
    # step the optimizer
    """
    [AI] Set this step's learning rates (initial_lr * schedule multiplier) and Muon momentum, then update the
    weights.
    """
    lrm = get_lr_multiplier(progress)
    muon_momentum = get_muon_momentum(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
    if scaler is not None:
        """
        [AI] fp16 path: unscale gradients back to true magnitude, then make all ranks agree on whether any
        gradient was inf/NaN (all_reduce MAX of the found-inf flags) so every rank either steps or skips
        together and the replicas cannot diverge. scaler.step skips the update if infs were found;
        scaler.update adapts the scale factor.
        """
        scaler.unscale_(optimizer)
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    # [AI] Free gradients (set to None rather than filling zeros: saves memory and a memset).
    model.zero_grad(set_to_none=True)
    synchronize()
    t1 = time.time()
    dt = t1 - t0
    # -------------------------------------------------------------------------

    # State
    step += 1

    # logging
    """
    [AI] .item() copies the loss to the CPU, which waits for the GPU to finish (this is why the timing above is
    taken before logging).
    """
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss.item() # EMA the training loss
    # [AI] EMA bias correction: dividing by (1 - beta^t) undoes the pull towards the 0 initial value.
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1)) # debias the EMA
    pct_done = 100 * progress
    """
    [AI] Throughput metrics. MFU = (FLOPs/token * tokens/sec) / (peak FLOPs of all GPUs): the fraction of the
    hardware's theoretical peak that the model actually uses (not 100% in practice; it is a quick
    efficiency indicator).
    """
    tok_per_sec = int(args.total_batch_size / dt)
    flops_per_sec = num_flops_per_token * args.total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    # [AI] Skip the first ~10 steps in the timing total: they include torch.compile / warmup overhead.
    if step > 10:
        total_training_time += dt # only count the time after the first 10 steps
    print0(f"step {step:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | mfu: {mfu:.2f} | epoch: {current_epoch} | total time: {total_training_time/60:.2f}m")
    if step % 10 == 0:
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "train/loss": debiased_smooth_loss,
            "train/lrm": lrm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/mfu": mfu,
            "train/epoch": current_epoch,
        })

    # The garbage collector spends ~500ms scanning for cycles quite frequently.
    # We manually manage it to avoid these pauses during training.
    """
    [AI] PERFORMANCE: Python's cyclic GC can pause the main thread for hundreds of ms at unpredictable points,
    which would stall GPU kernel launches. After step 1 (when all setup objects exist) we collect once,
    "freeze" the survivors so the GC never scans them again, and disable automatic GC. The training loop
    allocates little cyclic garbage, so this is generally safe; a rare manual collect every 5000 steps is
    a safety net.
    """
    if step == 1:
        gc.collect() # manually collect a lot of garbage from setup
        gc.freeze() # freeze all currently surviving objects and exclude them from GC
        gc.disable() # disable GC entirely except:
    elif step % 5000 == 0: # every 5000 steps...
        gc.collect() # manually collect, just to be safe for very long runs

# print a few more stats
# [AI] Final stats: the peak GPU memory is the largest amount allocated by tensors at any point during the run.
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
print0(f"Minimum validation bpb: {min_val_bpb:.4f}")

# cleanup
wandb_run.finish() # wandb run finish
compute_cleanup()
