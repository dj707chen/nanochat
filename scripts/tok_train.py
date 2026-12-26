"""
Train a tokenizer using our own BPE Tokenizer library.
In the style of GPT-4 tokenizer.
"""
import os
import time
import argparse
from collections.abc import Iterator

import torch
from nanochat.tokenizer import RustBPETokenizer
from nanochat.common import get_base_dir
from nanochat.dataset import parquets_iter_batched

# -----------------------------------------------------------------------------
# Parse command line arguments

"""[Codex] The text budget controls how much evidence BPE sees. Vocabulary size also changes the
    number of embedding rows and the cost of the model's output projection."""
parser = argparse.ArgumentParser(description='Train a BPE tokenizer')
parser.add_argument('--max-chars', type=int, default=2_000_000_000, help='Maximum characters to train on (default: 2B)')
parser.add_argument('--doc-cap', type=int, default=10_000, help='Maximum characters per document (default: 10,000)')
parser.add_argument('--vocab-size', type=int, default=32768, help='Vocabulary size (default: 32768 = 2^15)')
args = parser.parse_args()
print(f"max_chars: {args.max_chars:,}")
print(f"doc_cap: {args.doc_cap:,}")
print(f"vocab_size: {args.vocab_size:,}")

# -----------------------------------------------------------------------------
# Text iterator

def text_iterator() -> Iterator[str]:
    """
    1) Flatten the batches into a single iterator
    2) Crop every document to args.doc_cap characters
    3) Break when we've seen args.max_chars characters
    """
    nchars = 0
    """[Codex] Stream one row group at a time.
        Capping individual documents keeps one very long example from consuming the character
        budget, which is checked after yielding a document."""
    for batch in parquets_iter_batched(split="train"):
        for doc in batch:
            doc_text = doc
            if len(doc_text) > args.doc_cap:
                doc_text = doc_text[:args.doc_cap]
            nchars += len(doc_text)
            yield doc_text
            if nchars > args.max_chars:
                return
text_iter = text_iterator()

# -----------------------------------------------------------------------------
# Train the tokenizer
"""[Codex] Measure learning separately from serialization and the checks below. The Rust
    implementation counts neighboring byte sequences and learns merges from the iterator."""
t0 = time.time()
tokenizer: RustBPETokenizer = RustBPETokenizer.train_from_iterator(text_iter, args.vocab_size)
t1 = time.time()
train_time = t1 - t0
print(f"Training time: {train_time:.2f}s")

# -----------------------------------------------------------------------------
# Save the tokenizer to disk
base_dir = get_base_dir()
"""[Codex] Save the same split pattern and merge priorities used during training. Reusing this
    directory with a different vocabulary would change what existing checkpoints' IDs mean."""
tokenizer_dir = os.path.join(base_dir, "tokenizer")
tokenizer.save(tokenizer_dir)

# -----------------------------------------------------------------------------
# Quick inline sanity check
test_text = """Hello world! This is a test.
Numbers: 123, 4567, 89
Contractions: I'm, you're, it's
Special chars: @#$%^&*()
Unicode: 你好世界 🌍"""
"""[Codex] A round trip tests that punctuation, spaces, numbers and multibyte characters survive
    splitting into pieces. This small check runs once before building the byte table."""
encoded: list[int] = tokenizer.encode(test_text)
decoded = tokenizer.decode(encoded)
assert decoded == test_text

# -----------------------------------------------------------------------------
# One more thing: we wish to cache a mapping from token id to number of bytes of that token
# for efficient evaluation of bits per byte. Unlike the typical mean loss, this
# allows us to report a loss that is invariant to the vocab size of the tokenizer.
# The bits per byte on the validation set is then one of the primary metrics we care about.
vocab_size = tokenizer.get_vocab_size()
"""[Codex] Assign zero bytes to control IDs so a role marker never counts as natural text.
    The lookup costs one pass over the vocabulary here and replaces per-token decoding during
    validation."""
special_ids: set[int] = set(tokenizer.encode_special(s) for s in tokenizer.get_special_tokens())
byte_counts: list[int] = []
for token_id in range(vocab_size):
    if token_id in special_ids:
        byte_counts.append(0) # special tokens are not counted
    else:
        # use the raw bytes of the token: decoding to a string first corrupts
        # tokens that are not valid standalone UTF-8 (e.g. the raw bytes >= 0x80)
        num_bytes = len(tokenizer.decode_single_token_bytes(token_id))
        byte_counts.append(num_bytes)
"""[Codex] Keep the saved table on CPU. The evaluator loads it onto the requested device once and
    gathers many target lengths in parallel."""
token_bytes: torch.Tensor = torch.tensor(byte_counts, dtype=torch.int32, device='cpu')
token_bytes_path = os.path.join(tokenizer_dir, "token_bytes.pt")
with open(token_bytes_path, "wb") as f:
    torch.save(token_bytes, f)
print(f"Saved token_bytes to {token_bytes_path}")
