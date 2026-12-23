"""
Dataloaders for pretraining.

BOS-aligned bestfit:
   - Every row starts with BOS token
   - Documents packed using best-fit algorithm to minimize cropping
   - When no document fits remaining space, crops a document to fill exactly
   - 100% utilization (no padding), ~35% tokens cropped at T=2048
"""

import torch
import pyarrow.parquet as pq

from nanochat.dataset import list_parquet_files


def _document_batches(split, resume_state_dict, tokenizer_batch_size):
    """
    Infinite iterator over document batches (list of text strings) from parquet files.

    Supports approximate resume. Each yield is (text_batch, (pq_idx, rg_idx, epoch))
    where text_batch is a list of document strings, indices track position for resumption,
    and epoch counts how many times we've cycled through the dataset (starts at 1).
    """
    parquet_paths = list_parquet_files(warn_on_legacy=split == "train")
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]
    if not parquet_paths:
        raise FileNotFoundError(f"No {split} data. Run python -m nanochat.dataset -n 1 first.")

    state = resume_state_dict or {}
    pq_idx = state.get("pq_idx", 0)
    # Continue after the row group that was already read into the token buffer.
    start_rg = state.get("rg_idx", -1) + 1
    epoch = state.get("epoch", 1)
    while True:
        for i in range(pq_idx, len(parquet_paths)):
            pf = pq.ParquetFile(parquet_paths[i])
            for rg_idx in range(start_rg, pf.num_row_groups):
                batch = pf.read_row_group(rg_idx).column("text").to_pylist()
                for j in range(0, len(batch), tokenizer_batch_size):
                    yield batch[j:j+tokenizer_batch_size], (i, rg_idx, epoch)
            start_rg = 0
        pq_idx = 0
        epoch += 1


def tokenizing_data_loader_with_state_bos_bestfit(
    tokenizer, B, T, split,
    tokenizer_threads=4, tokenizer_batch_size=128,
    device="mps", resume_state_dict=None,
    buffer_size=1000
):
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

    row_capacity = T + 1
    batches = _document_batches(split, resume_state_dict, tokenizer_batch_size)
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    pq_idx, rg_idx, epoch = 0, 0, 1

    def refill_buffer():
        nonlocal pq_idx, rg_idx, epoch
        doc_batch, (pq_idx, rg_idx, epoch) = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
        for tokens in token_lists:
            doc_buffer.append(tokens)

    row_buffer = torch.empty((B, row_capacity), dtype=torch.long)
    # Keep both shifted views contiguous and transfer them together.
    batch = torch.empty((2, B, T), dtype=torch.long)

    while True:
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                # Ensure buffer has documents
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - pos

                # Find largest doc that fits entirely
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
                    row_buffer[row_idx, pos:pos + doc_len] = torch.tensor(doc, dtype=torch.long)
                    pos += doc_len
                else:
                    # No doc fits - crop shortest in buffer to fill remaining and minimize waste
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining

        batch[0].copy_(row_buffer[:, :-1])
        batch[1].copy_(row_buffer[:, 1:])
        inputs, targets = batch.to(device).unbind()
        yield inputs, targets, {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}


def tokenizing_data_loader_bos_bestfit(*args, **kwargs):
    """Helper that omits state_dict from yields."""
    for inputs, targets, state_dict in tokenizing_data_loader_with_state_bos_bestfit(*args, **kwargs):
        yield inputs, targets
