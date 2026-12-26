# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Distributed dataloaders for pretraining.

BOS-aligned bestfit:
   - Every row starts with BOS token
   - Documents packed using best-fit algorithm to minimize cropping
   - When no document fits remaining space, crops a document to fill exactly
   - 100% utilization (no padding), ~35% tokens cropped at T=2048

Compared to the original tokenizing_distributed_data_loader:
BOS-aligned loses ~35% of tokens to cropping, but ensures that
there are fewer "confusing" tokens in the train/val batches as every token can
now attend back to the BOS token and sees the full context of the document.

Fallback to the original if you have very limited data AND long documents:
https://github.com/karpathy/nanochat/blob/3c3a3d7/nanochat/dataloader.py#L78-L117
"""

from collections.abc import Iterator
from typing import Any

import torch
import pyarrow.parquet as pq
from torch import Tensor

from nanochat.common import get_dist_info
from nanochat.dataset import list_parquet_files
from nanochat.tokenizer import RustBPETokenizer

"""
[AI] INTENT: the lowest layer of the pipeline -- an endless stream of raw-text document batches read from the
parquet shards (see dataset.py), already split between DDP ranks and resumable from a saved position.
CONCEPT: pretraining data is just a long stream of documents. The stream is infinite (we loop over the
data for multiple epochs); training length is decided by the training script, not by the data running out.
"""
def _document_batches(
    split: str,
    resume_state_dict: dict[str, int] | None,
    tokenizer_batch_size: int,
) -> Iterator[tuple[list[str], tuple[int, int, int]]]:
    """
    Infinite iterator over document batches (list of text strings) from parquet files.

    Handles DDP sharding and approximate resume. Each yield is (text_batch, (pq_idx, rg_idx, epoch))
    where text_batch is a list of document strings, indices track position for resumption,
    and epoch counts how many times we've cycled through the dataset (starts at 1).
    """
    # [AI] Rank / world size tell this process which row groups of each shard it owns (rank, rank+W, rank+2W, ...).
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()

    warn_on_legacy = ddp_rank == 0 and split == "train" # rank 0 on train split will warn on legacy
    parquet_paths = list_parquet_files(warn_on_legacy=warn_on_legacy)
    assert len(parquet_paths) != 0, "No dataset parquet files found, did you run dataset.py?"
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]

    """
    [AI] Resume state = (which parquet file, which row group, which epoch). If we are not resuming, start at the
    first file; resume_rg_idx=None means 'start from this rank's first row group'.
    """
    resume_pq_idx = resume_state_dict["pq_idx"] if resume_state_dict is not None else 0
    resume_rg_idx = resume_state_dict["rg_idx"] if resume_state_dict is not None else None
    resume_epoch = resume_state_dict.get("epoch", 1) if resume_state_dict is not None else 1
    first_pass = True
    pq_idx = resume_pq_idx
    epoch = resume_epoch

    """
    [AI] Outer loop = one pass over the dataset (an epoch). `first_pass` ensures the resume position is only used
    for the very first epoch; later epochs restart from file 0.
    """
    while True:  # iterate infinitely (multi-epoch)
        pq_idx = resume_pq_idx if first_pass else 0
        while pq_idx < len(parquet_paths):
            filepath = parquet_paths[pq_idx]
            pf = pq.ParquetFile(filepath)
            # Start from resume point if resuming on same file, otherwise from DDP rank
            """
            [AI] Resuming mid-file. The saved rg_idx came from whichever rank wrote the checkpoint; dividing by
            world size recovers the 'round' of strided reads, and +1 moves past it so we don't replay
            data. This is approximate: documents that were read into the loader's buffer but not yet
            trained on are skipped, and the position is only meaningful if world_size is unchanged.
            """
            if first_pass and (resume_rg_idx is not None) and (pq_idx == resume_pq_idx):
                base_idx = resume_rg_idx // ddp_world_size
                base_idx += 1  # advance by 1 so we don't repeat data after resuming
                # [AI] Re-apply this rank's stride offset to land on one of this rank's own row groups.
                rg_idx = base_idx * ddp_world_size + ddp_rank
                if rg_idx >= pf.num_row_groups:
                    pq_idx += 1
                    continue
                resume_rg_idx = None  # only do this once
            else:
                rg_idx = ddp_rank
            while rg_idx < pf.num_row_groups:
                # [AI] Disk read + decompress of one row group (a chunk of many documents).
                rg = pf.read_row_group(rg_idx)
                batch = rg.column('text').to_pylist()
                """
                [AI] Hand documents to the tokenizer in small batches (default 128) so tokenization can be
                multi-threaded and the downstream buffer fills in modest increments. The state tuple lets
                the training script save a checkpoint-able position along with each batch.
                """
                for i in range(0, len(batch), tokenizer_batch_size):
                    yield batch[i:i+tokenizer_batch_size], (pq_idx, rg_idx, epoch)
                """
                [AI] Stride by world_size: the other ranks read the row groups in between, so no document is
                seen twice per epoch.
                """
                rg_idx += ddp_world_size
            pq_idx += 1
        first_pass = False
        epoch += 1


"""
[AI] INTENT: yield training batches (inputs, targets, resume_state) of fixed shape (B, T), already on `device`.
CONCEPT (next-token prediction): a language model is trained to predict token t+1 from tokens <= t, so
`targets` is just `inputs` shifted left by one position. B = rows per batch (per rank), T = sequence length.
CONCEPT (packing): documents have wildly different lengths but the model wants rectangular (B, T) tensors.
Rather than padding short docs (wasted compute), we pack several documents back-to-back into each row.
Pipeline: parquet row groups -> text batches -> tokenize (+BOS) -> doc_buffer -> best-fit pack -> pinned
CPU buffer -> one async copy to GPU.
Args: buffer_size = how many tokenized docs to hold as candidates for best-fit (bigger = tighter packing,
but more memory and a longer Python scan per placement); tokenizer_threads/batch_size control tokenization.
"""
def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer: RustBPETokenizer, B: int, T: int, split: str,
    tokenizer_threads: int = 4, tokenizer_batch_size: int = 128,
    device: str | torch.device = "cuda", resume_state_dict: dict[str, int] | None = None,
    buffer_size: int = 1000
) -> Iterator[tuple[Tensor, Tensor, dict[str, int]]]:
    """
    BOS-aligned dataloader with Best-Fit Cropping.

    Reduces token waste compared to simple greedy cropping by searching a buffer
    for documents that fit well, while maintaining 100% utilization (no padding).

    Algorithm for each row:
    1. From buffered docs, pick the LARGEST doc that fits entirely
    2. Repeat until no doc fits
    3. When nothing fits, crop a doc to fill remaining space exactly

    Key properties:
    - Every row starts with BOS
    - 100% utilization (no padding, every token is trained on)
    - Approximately 35% of all tokens are discarded due to cropping
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"

    # [AI] T+1 tokens per row because inputs = row[:-1] and targets = row[1:] each need T tokens.
    row_capacity = T + 1
    # [AI] Generator of raw text batches; we pull from it lazily whenever the doc buffer runs low.
    batches = _document_batches(split, resume_state_dict, tokenizer_batch_size)
    # [AI] BOS = 'beginning of sequence' special token; marks where each document starts.
    bos_token = tokenizer.get_bos_token_id()
    # [AI] Pool of already-tokenized documents (each a list[int]) waiting to be packed into rows.
    doc_buffer: list[list[int]] = []
    pq_idx, rg_idx, epoch = 0, 0, 1

    """
    [AI] Pull one text batch, tokenize it (prepending BOS to each doc, using a multi-threaded tokenizer), and
    add the token lists to doc_buffer. nonlocal: also remember the stream position so it can be saved for
    resumption.
    """
    def refill_buffer() -> None:
        nonlocal pq_idx, rg_idx, epoch
        doc_batch, (pq_idx, rg_idx, epoch) = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
        for tokens in token_lists:
            doc_buffer.append(tokens)

    """
    [AI] PERFORMANCE: allocate all batch memory once, outside the loop, instead of creating new tensors per step.
    One flat host buffer holds inputs then targets so they can be shipped to the GPU in a SINGLE copy.
    pin_memory=True (CUDA only) allocates page-locked host RAM, which the GPU can DMA from directly; that is
    what makes the non_blocking=True host-to-device copy below genuinely asynchronous.
    """
    # Pre-allocate buffers once: layout is [inputs (B*T) | targets (B*T)]
    # This gives us contiguous views and a single HtoD transfer
    use_cuda = device == "cuda"
    # [AI] Scratch space (B, T+1) where each row is assembled from packed documents.
    row_buffer = torch.empty((B, row_capacity), dtype=torch.long) # for building rows without creating Python lists
    # [AI] Host staging area: [inputs flattened | targets flattened], length 2*B*T.
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda) # staging area (CPU)
    # [AI] Device-side mirror of cpu_buffer, reused every step (no per-step GPU allocation).
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device) # on-device buffer
    # [AI] Views share storage with the flat buffers (no copies); view(B, T) gives the 2-D shape.
    cpu_inputs = cpu_buffer[:B * T].view(B, T) # a few views into these buffers just for convenience
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    """
    [AI] These GPU views are what we yield. NOTE: the same tensors are overwritten in place on the next
    iteration, so a consumer must not hold on to them across steps without cloning.
    """
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)

    # [AI] Infinite generator: one iteration of this loop produces one (B, T) batch.
    while True:
        # [AI] Build each of the B rows independently: fill exactly T+1 token slots with packed documents.
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                # Ensure buffer has documents
                # [AI] Keep a large pool of candidate documents so best-fit has a good choice.
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                # [AI] Free slots left in this row.
                remaining = row_capacity - pos

                # Find largest doc that fits entirely
                """
                [AI] BEST-FIT: scan all buffered docs and choose the LONGEST one that still fits entirely in
                `remaining`. Placing big docs first and filling the gaps with smaller ones leaves little
                unused space and avoids cutting documents. Cost: an O(buffer_size) pure-Python scan per
                placed document (CPU work done synchronously in the consumer's thread; there is no
                prefetch thread here).
                """
                best_idx = -1
                best_len = 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = i
                        best_len = doc_len

                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    doc_len = len(doc)
                    # [AI] Copy the doc's token ids into the row (list[int] -> int64 tensor slice).
                    row_buffer[row_idx, pos:pos + doc_len] = torch.tensor(doc, dtype=torch.long)
                    pos += doc_len
                else:
                    """
                    [AI] Nothing fits whole. We must still fill the row exactly (no padding), so cut one doc to
                    size. Choosing the SHORTEST doc minimizes the discarded tail (len(doc) - remaining),
                    since every buffered doc is longer than `remaining`. The cut-off tail is thrown away;
                    this is the source of the cropped-token waste mentioned in the module docstring.
                    Because docs start with BOS, every row begins with BOS.
                    """
                    # No doc fits - crop shortest in buffer to fill remaining and minimize waste
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining

        """
        [AI] Shift-by-one: at position t the input is token t and the target is token t+1. Two strided copies
        into the pinned staging buffer (CPU-side, fast memcpy) ...
        """
        # Copy to pinned CPU buffer, then single HtoD transfer
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])

        """
        [AI] Snapshot of the data-stream position (last row group pulled into the buffer) so the training
        script can store it in a checkpoint and resume near here. Approximate because of the read-ahead in
        doc_buffer.
        """
        state_dict = {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}

        # Single HtoD copy into persistent GPU buffer and yield
        """
        [AI] ... then ONE host->device transfer for inputs+targets together. With a pinned source and
        non_blocking=True the call returns immediately and the copy is queued on the current CUDA stream,
        so it is ordered before later kernels in that stream and can overlap with CPU-side work. On
        cpu/mps this is an ordinary copy.
        """
        gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        yield inputs, targets, state_dict

# [AI] Convenience wrapper for callers that don't need resume state (e.g. evaluation): drops the 3rd tuple item.
def tokenizing_distributed_data_loader_bos_bestfit(*args: Any, **kwargs: Any) -> Iterator[tuple[Tensor, Tensor]]:
    """Helper that omits state_dict from yields."""
    for inputs, targets, state_dict in tokenizing_distributed_data_loader_with_state_bos_bestfit(*args, **kwargs):
        yield inputs, targets
