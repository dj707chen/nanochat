# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
A number of functions that help with evaluating a base model.
"""
import math
from collections.abc import Iterable
import torch
import torch.distributed as dist
from torch import Tensor

from nanochat.gpt import GPT

# [AI] no_grad: evaluation needs no gradients, so autograd does not record the graph; this saves memory and time.
"""
[AI] CONCEPT (bits per byte): cross-entropy loss is measured per TOKEN, so models with different tokenizers /
vocab sizes are not comparable by loss alone (bigger tokens => more info per token => higher loss).
Dividing total loss by the total number of UTF-8 BYTES the target tokens cover, and converting nats to bits,
gives a tokenizer-independent number: lower is better.   bpb = sum(loss_nats) / (ln 2 * sum(bytes)).
Args: batches = iterable yielding (x, y) of shape (B, T); steps = how many batches to evaluate;
token_bytes = (vocab_size,) tensor of byte lengths per token id (0 for special tokens).
"""
@torch.no_grad()
def evaluate_bpb(model: GPT, batches: Iterable[tuple[Tensor, Tensor]], steps: int, token_bytes: Tensor) -> float:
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
    # record the losses
    """
    [AI] Accumulators live on the model's device so per-step summation needs no GPU->CPU transfer. Loss is in
    nats (natural-log units, as produced by cross entropy); fp32 sum, int64 byte count (exact).
    """
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=model.get_device())
    total_bytes = torch.tensor(0, dtype=torch.int64, device=model.get_device())
    batch_iter = iter(batches)
    for _ in range(steps):
        x, y = next(batch_iter)
        # [AI] With targets given, the model returns a per-token loss (no averaging) of shape (B, T).
        loss2d: Tensor = model(x, y, loss_reduction='none') # (B, T)
        loss2d = loss2d.view(-1) # flatten
        y = y.view(-1) # flatten
        """
        [AI] Targets < 0 (e.g. ignore_index = -1) mark positions that must not count. Note: `if tensor.any()`
        forces a GPU->CPU sync each step; evaluation is not throughput-critical so this is acceptable.
        """
        if (y.int() < 0).any(): # mps does not currently have kernel for < 0 for int64, only int32
            # slightly more complex code path if some target tokens are ignore_index (e.g. -1)
            # any target token < 0 is to be ignored: do NOT index token_bytes with negatives
            valid = y >= 0
            """
            [AI] Replace negatives with 0 purely so indexing token_bytes[...] is valid; those entries are
            zeroed right after.
            """
            y_safe = torch.where(valid, y, torch.zeros_like(y))
            # map valid targets to their byte length; ignored targets contribute 0 bytes
            num_bytes2d = torch.where(
                valid,
                token_bytes[y_safe],
                torch.zeros_like(y, dtype=token_bytes.dtype)
            )
            """
            [AI] Multiplying by (bytes > 0) masks out tokens that contribute 0 bytes (special tokens, ignored
            targets), so they add to neither numerator nor denominator.
            """
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()
        else:
            """
            [AI] Common case: all targets valid. token_bytes[y] is a gather: byte length for each target token
            id.
            """
            # fast path: no ignored targets, safe to index directly
            num_bytes2d = token_bytes[y]
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()
    """
    [AI] CONCEPT (distributed eval): each DDP rank evaluated different batches. all_reduce(SUM) adds the
    partial sums from every rank and gives every rank the global totals (summing nats and bytes, not
    per-rank ratios).
    """
    # sum reduce across all ranks
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size > 1:
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
    # move both to cpu, calculate bpb and return
    # [AI] Single GPU->CPU transfer at the very end; convert to Python floats/ints.
    total_nats = total_nats.item()
    total_bytes = total_bytes.item()
    if total_bytes == 0:
        return float('inf')
    # [AI] nats -> bits: divide by ln(2). Then divide by bytes to get bits per byte.
    bpb = total_nats / (math.log(2) * total_bytes)
    return bpb
