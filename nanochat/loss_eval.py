"""
A number of functions that help with evaluating a base model.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import math
import torch
import torch.distributed as dist
from torch import Tensor

if TYPE_CHECKING:
    from nanochat.gpt import GPT

"""[Codex] Validation needs forward scores only. Disabling gradient recording avoids saving
    intermediate activations for a backward pass that will never happen."""
@torch.no_grad()
def evaluate_bpb(
    model: GPT,
    batches: Iterable[tuple[Tensor, Tensor]],
    steps: int,
    token_bytes: Tensor,
) -> float:
    """
    Instead of the naive 'mean loss', this function returns the bits per byte (bpb),
    which is a tokenization vocab size-independent metric, meaning you are still comparing
    apples:apples if you change the vocab size. The way this works is that instead of just
    calculating the average loss as usual, you calculate the sum loss, and independently
    also the sum bytes (of all the target tokens), and divide. This normalizes the loss by
    the number of bytes that the target tokens represent.

    The added complexity is so that:
    1) All "normal" tokens are normalized by the length of the token in bytes
    2) No special tokens (e.g. <|bos|>) are included in the metric - they are masked out.
    3) No actively masked tokens (using ignore_index of e.g. -1) are included in the metric.

    In addition to evaluate_loss, we need the token_bytes tensor:
    It is a 1D tensor of shape (vocab_size,), indicating the number of bytes for
    each token id, or 0 if the token is to not be counted (e.g. special tokens).
    """
    """[Codex] Keep two running totals on the model device. Summing first gives every byte equal
        weight, including when examples or workers have different amounts of supervised text."""
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=model.get_device())
    total_bytes = torch.tensor(0, dtype=torch.int64, device=model.get_device())
    batch_iter = iter(batches)
    for _ in range(steps):
        x, y = next(batch_iter)
        loss2d: Tensor = model(x, y, loss_reduction='none')  # [Codex] Keep a loss per target to exclude special tokens before averaging.
        loss2d = loss2d.view(-1) # flatten
        y = y.view(-1) # flatten
        """[Codex] The conditional can wait for a device result.
            In exchange, ordinary pretraining batches can use the direct lookup below without
            allocating replacement IDs and an extra mask."""
        if (y.int() < 0).any(): # mps does not currently have kernel for < 0 for int64, only int32
            # slightly more complex code path if some target tokens are ignore_index (e.g. -1)
            # any target token < 0 is to be ignored: do NOT index token_bytes with negatives
            valid = y >= 0
            y_safe = torch.where(valid, y, torch.zeros_like(y))
            # map valid targets to their byte length; ignored targets contribute 0 bytes
            num_bytes2d = torch.where(
                valid,
                token_bytes[y_safe],
                torch.zeros_like(y, dtype=token_bytes.dtype)
            )
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()
        else:
            # fast path: no ignored targets, safe to index directly
            num_bytes2d = token_bytes[y]
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()
    """[Codex] Reduce the two totals once per evaluation.
        Averaging worker ratios would give a worker with very little valid text as much influence
        as a worker with many more bytes."""
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size > 1:
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
    # move both to cpu, calculate bpb and return
    total_nats = total_nats.item()
    total_bytes = total_bytes.item()
    """[Codex] No scored bytes means the metric is undefined. Otherwise convert natural-log loss to
        bits by dividing by ln(2), then normalize by the actual byte count."""
    if total_bytes == 0:
        return float('inf')
    bpb = total_nats / (math.log(2) * total_bytes)
    return bpb
