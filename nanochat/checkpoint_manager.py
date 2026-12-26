# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Utilities for saving and loading model/optim/state checkpoints.
"""
import os
import re
import json
import logging
from typing import Any
import torch
from torch import Tensor

from nanochat.common import get_base_dir
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import RustBPETokenizer, get_tokenizer
from nanochat.common import setup_default_logging

# Set up logging
setup_default_logging()
logger = logging.getLogger(__name__)
# [AI] Log only on rank 0, so multi-GPU runs don't print every line once per process.
def log0(message: str) -> None:
    if int(os.environ.get('RANK', 0)) == 0:
        logger.info(message)

"""
[AI] BACKWARD COMPATIBILITY: the model architecture gained new config fields over time. Checkpoints saved before
that lack them, so we fill in the value that reproduces the old behavior (mutates the dict in place).
"""
def _patch_missing_config_keys(model_config_kwargs: dict[str, Any]) -> None:
    """Add default values for new config keys missing in old checkpoints."""
    # Old models were trained with full context (no sliding window)
    if "window_pattern" not in model_config_kwargs:
        """
        [AI] 'L' = every layer uses long (full-context) attention, i.e. no sliding-window attention, as in old
        models.
        """
        model_config_kwargs["window_pattern"] = "L"
        log0(f"Patching missing window_pattern in model config to 'L'")

"""
[AI] Same idea for weights: newer GPT versions have extra per-layer scalar parameters. If an old checkpoint lacks
them, insert neutral values so load_state_dict(strict=True) succeeds and the function computed is unchanged.
"""
def _patch_missing_keys(model_data: dict[str, Tensor], model_config: GPTConfig) -> None:
    """Add default values for new parameters that may be missing in old checkpoints."""
    n_layer = model_config.n_layer
    # resid_lambdas defaults to 1.0 (identity scaling)
    if "resid_lambdas" not in model_data:
        # [AI] Per-layer learnable scalars (one per layer): 1.0 means 'no rescaling' of the residual stream.
        model_data["resid_lambdas"] = torch.ones(n_layer)
        log0(f"Patching missing resid_lambdas in model data to 1.0")
    # x0_lambdas defaults to 0.0 (disabled)
    if "x0_lambdas" not in model_data:
        """
        [AI] Per-layer scalars controlling mixing of the initial embedding back in; 0.0 = disabled (old
        behavior).
        """
        model_data["x0_lambdas"] = torch.zeros(n_layer)
        log0(f"Patching missing x0_lambdas in model data to 0.0")

"""
[AI] CONCEPT (checkpointing): periodically persist training state so a run can be resumed or evaluated later.
Three artifacts per step: model weights (model_<step>.pt), a JSON metadata file (model config, step,
training hyperparameters, data position, ...) and optimizer state (optim_<step>_rank<r>.pt).
Zero-padded step numbers keep files sorted. Under DDP every rank holds identical model weights, so only
rank 0 writes the model + metadata; the optimizer state is different per rank (see below) so all write.
"""
def save_checkpoint(
    checkpoint_dir: str,
    step: int,
    model_data: dict[str, Tensor],
    optimizer_data: dict[str, Any] | None,
    meta_data: dict[str, Any],
    rank: int = 0,
) -> None:
    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        # Save the model state parameters
        model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
        # [AI] torch.save pickles a dict of tensors (state_dict) to disk.
        torch.save(model_data, model_path)
        logger.info(f"Saved model parameters to: {model_path}")
        # Save the metadata dict as json
        meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2)
        logger.info(f"Saved metadata to: {meta_path}")
    """
    [AI] CONCEPT (optimizer state): optimizers like Adam keep extra per-parameter tensors (momentum, variance).
    They can be as large as the model itself. With a distributed/sharded optimizer each rank owns only a
    slice, so each rank must write its own file; loading must use the same rank (and world size) to find
    the right slice.
    """
    # Note that optimizer state is sharded across ranks, so each rank must save its own.
    if optimizer_data is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
        torch.save(optimizer_data, optimizer_path)
        logger.info(f"Saved optimizer state to: {optimizer_path}")

"""
[AI] INTENT: inverse of save_checkpoint. map_location=device loads tensors directly onto the target device
(e.g. CPU on a laptop, even if saved from GPUs). Optimizer state is optional: it is only needed to resume
training, not for inference/eval, and is loaded only for this rank's shard.
"""
def load_checkpoint(
    checkpoint_dir: str,
    step: int,
    device: torch.device,
    load_optimizer: bool = False,
    rank: int = 0,
) -> tuple[dict[str, Tensor], dict[str, Any] | None, dict[str, Any]]: # [AI] (model_data, optimizer_data, meta_data)
    # Load the model state
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    model_data = torch.load(model_path, map_location=device)
    # Load the optimizer state if requested
    optimizer_data = None
    if load_optimizer:
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
        optimizer_data = torch.load(optimizer_path, map_location=device)
    # Load the metadata
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta_data = json.load(f)
    return model_data, optimizer_data, meta_data


"""
[AI] INTENT: reconstruct a ready-to-use GPT from a checkpoint directory + step. Handles dtype conversion,
torch.compile key prefixes, old-checkpoint patching, memory-efficient initialization and tokenizer loading.
"""
def build_model(checkpoint_dir: str, step: int, device: torch.device, phase: str) -> tuple[GPT, RustBPETokenizer, dict[str, Any]]:
    """
    A bunch of repetitive code to build a model from a given checkpoint.
    Returns:
    - base model - uncompiled, not wrapped in DDP
    - tokenizer
    - meta data saved during base model training
    """
    assert phase in ["train", "eval"], f"Invalid phase: {phase}"
    model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, step, device, load_optimizer=False)
    if device.type in {"cpu", "mps"}:
        # [AI] CPU/MPS often lack fast or complete bf16 kernels, so upcast bf16 weights to fp32 there.
        # Convert bfloat16 tensors to float for CPU inference
        model_data = {
            k: v.float() if v.dtype == torch.bfloat16 else v
            for k, v in model_data.items()
        }
    # Hack: fix torch compile issue, which prepends all keys with _orig_mod.
    """
    [AI] torch.compile wraps the model in an OptimizedModule whose parameters get saved with an '_orig_mod.'
    prefix; strip it so the keys match the plain, un-compiled GPT module.
    """
    model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
    model_config_kwargs = meta_data["model_config"]
    _patch_missing_config_keys(model_config_kwargs)
    log0(f"Building model with config: {model_config_kwargs}")
    model_config = GPTConfig(**model_config_kwargs)
    _patch_missing_keys(model_data, model_config)
    """
    [AI] PERFORMANCE/MEMORY: the 'meta' device creates tensors with shapes and dtypes but NO storage, so
    building the model here is instant and uses ~0 memory. We then allocate real (uninitialized) memory
    directly on the target device with to_empty, avoiding first materializing a full random-initialized
    copy elsewhere.
    """
    with torch.device("meta"):
        model = GPT(model_config)
    # Load the model state
    # [AI] Allocate uninitialized storage for every parameter/buffer on `device`.
    model.to_empty(device=device)
    model.init_weights() # note: this is dumb, but we need to init the rotary embeddings. TODO: fix model re-init
    """
    [AI] strict=True: checkpoint keys must match the model exactly (catches architecture mismatches).
    assign=True: adopt the loaded tensors as the module's parameters instead of copying them into the
    existing storage, which avoids an extra copy / temporary doubling of memory.
    """
    model.load_state_dict(model_data, strict=True, assign=True)
    # Put the model in the right training phase / mode
    # [AI] eval() vs train() sets the module's training flag (affects layers whose behavior differs, e.g. dropout).
    if phase == "eval":
        model.eval()
    else:
        model.train()
    # Load the Tokenizer
    tokenizer = get_tokenizer()
    # Sanity check: compatibility between model and tokenizer
    # [AI] The embedding table has vocab_size rows; a different tokenizer would map text to the wrong ids.
    assert tokenizer.get_vocab_size() == model_config_kwargs["vocab_size"], f"Tokenizer vocab size {tokenizer.get_vocab_size()} does not match model config vocab size {model_config_kwargs['vocab_size']}"
    return model, tokenizer, meta_data


"""
[AI] Heuristic default when the user doesn't name a model: pick the deepest one ('d<depth>' tags such as d12,
d20, where depth = number of transformer layers), else the most recently modified directory.
"""
def find_largest_model(checkpoints_dir: str) -> str:
    # attempt to guess the model tag: take the biggest model available
    model_tags = [f for f in os.listdir(checkpoints_dir) if os.path.isdir(os.path.join(checkpoints_dir, f))]
    if not model_tags:
        raise FileNotFoundError(f"No checkpoints found in {checkpoints_dir}")
    # 1) normally all model tags are of the form d<number>, try that first:
    candidates: list[tuple[int, str]] = []
    for model_tag in model_tags:
        """
        [AI] re.match anchors at the start of the string, so 'd20' -> depth 20 (names like 'abc_d20' are not
        matched).
        """
        match = re.match(r"d(\d+)", model_tag)
        if match:
            model_depth = int(match.group(1))
            candidates.append((model_depth, model_tag))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    # 2) if that failed, take the most recently updated model:
    model_tags.sort(key=lambda x: os.path.getmtime(os.path.join(checkpoints_dir, x)), reverse=True)
    return model_tags[0]


# [AI] Checkpoint files are named model_<step>.pt; parse the step numbers and return the maximum (latest).
def find_last_step(checkpoint_dir: str) -> int:
    # Look into checkpoint_dir and find model_<step>.pt with the highest step
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) if re.search(r'model_(\d+)\.pt$', f)]
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    last_step = max(int(f.split("_")[-1].split(".")[0]) for f in checkpoint_files)
    return last_step

# -----------------------------------------------------------------------------
# convenience functions that take into account nanochat's directory structure

"""
[AI] Convenience layer: resolves defaults (largest model tag, latest step) and then builds the model.
Layout on disk: <checkpoints_dir>/<model_tag>/{model,meta,optim}_<step>...
"""
def load_model_from_dir(
    checkpoints_dir: str,
    device: torch.device,
    phase: str,
    model_tag: str | None = None,
    step: int | None = None,
) -> tuple[GPT, RustBPETokenizer, dict[str, Any]]:
    if model_tag is None:
        # guess the model tag by defaulting to the largest model
        model_tag = find_largest_model(checkpoints_dir)
        log0(f"No model tag provided, guessing model tag: {model_tag}")
    checkpoint_dir = os.path.join(checkpoints_dir, model_tag)
    if step is None:
        # guess the step by defaulting to the last step
        step = find_last_step(checkpoint_dir)
    assert step is not None, f"No checkpoints found in {checkpoint_dir}"
    # build the model
    log0(f"Loading model from {checkpoint_dir} with step {step}")
    model, tokenizer, meta_data = build_model(checkpoint_dir, step, device, phase)
    return model, tokenizer, meta_data

"""
[AI] `source` names the training stage whose checkpoints to use: 'base' = pretrained base model, 'sft' = after
supervised fine-tuning (chat format), 'rl' = after reinforcement learning. Each stage has its own folder.
"""
def load_model(source: str, *args: Any, **kwargs: Any) -> tuple[GPT, RustBPETokenizer, dict[str, Any]]:
    model_dir = {
        "base": "base_checkpoints",
        "sft": "chatsft_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    return load_model_from_dir(checkpoints_dir, *args, **kwargs)

"""
[AI] Loads only this rank's optimizer shard (to resume training) without rebuilding the model.
Returns None if no optimizer checkpoint exists, so callers can fall back to a fresh optimizer.
"""
def load_optimizer_state(source: str, device: torch.device, rank: int, model_tag: str | None = None, step: int | None = None) -> dict[str, Any] | None:
    """Load just the optimizer shard for a given rank, without re-loading the model."""
    model_dir = {
        "base": "base_checkpoints",
        "sft": "chatsft_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    if model_tag is None:
        model_tag = find_largest_model(checkpoints_dir)
    checkpoint_dir = os.path.join(checkpoints_dir, model_tag)
    if step is None:
        step = find_last_step(checkpoint_dir)
    optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
    if not os.path.exists(optimizer_path):
        log0(f"Optimizer checkpoint not found: {optimizer_path}")
        return None
    log0(f"Loading optimizer state from {optimizer_path}")
    optimizer_data = torch.load(optimizer_path, map_location=device)
    return optimizer_data
