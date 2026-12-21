# NOTE: comments tagged "[AI]" were added later to explain the code; untagged comments are the original ones.
"""
Train a tokenizer using our own BPE Tokenizer library.
In the style of GPT-4 tokenizer.
"""
# [AI] OVERVIEW: a neural network cannot read text, only integers. A *tokenizer* splits text into "tokens"
# [AI] (sub-word pieces) and maps each to an integer id; the model's vocabulary is the set of all tokens.
# [AI] This script LEARNS such a vocabulary from data using Byte-Pair Encoding (BPE):
# [AI]   1. start with the 256 possible byte values as the base vocabulary (so any text can be encoded),
# [AI]   2. repeatedly find the most frequent adjacent pair of tokens in the training text and merge it into
# [AI]      a new token, until the vocabulary has reached the desired size,
# [AI]   3. save the result, plus a table of "bytes per token" used later for the bits-per-byte metric.
# [AI] Frequent words / fragments end up as single tokens, so text needs fewer tokens (shorter sequences
# [AI] = cheaper training and a longer effective context). The heavy lifting runs in a Rust library (rustbpe)
# [AI] because BPE training over billions of characters is slow in pure Python.
import os
import time
import argparse
import torch
from nanochat.tokenizer import RustBPETokenizer
from nanochat.common import get_base_dir
from nanochat.dataset import parquets_iter_batched

# -----------------------------------------------------------------------------
# Parse command line arguments

# [AI] CLI flags: how much data to learn the merges from, and how big the vocabulary should be.
parser = argparse.ArgumentParser(description='Train a BPE tokenizer')
# [AI] Training budget in characters. More text gives better merge statistics but slower training (2B chars
# [AI] here).
parser.add_argument('--max-chars', type=int, default=2_000_000_000, help='Maximum characters to train on (default: 2B)')
# [AI] Crop every document to this many characters, so a few huge documents (e.g. giant books) cannot dominate
# [AI] the merge statistics; the tokenizer sees a broader variety of documents for the same character budget.
parser.add_argument('--doc-cap', type=int, default=10_000, help='Maximum characters per document (default: 10,000)')
# [AI] Final vocabulary size, including the special tokens. 32768 = 2^15, a power of two (convenient for GPU
# [AI] efficiency). Bigger vocab => fewer tokens per text, but a bigger embedding table / output layer and more
# [AI] rare tokens that are seen few times in training. The number of BPE merges learned is roughly
# [AI] vocab_size - 256 base bytes - number of special tokens.
parser.add_argument('--vocab-size', type=int, default=32768, help='Vocabulary size (default: 32768 = 2^15)')
args = parser.parse_args()
print(f"max_chars: {args.max_chars:,}")
print(f"doc_cap: {args.doc_cap:,}")
print(f"vocab_size: {args.vocab_size:,}")

# -----------------------------------------------------------------------------
# Text iterator

# [AI] A generator that streams training text lazily from the parquet dataset files so the whole corpus never has
# [AI] to sit in memory. rustbpe consumes this iterator directly.
def text_iterator():
    """
    1) Flatten the batches into a single iterator
    2) Crop every document to args.doc_cap characters
    3) Break when we've seen args.max_chars characters
    """
    nchars = 0
    # [AI] parquets_iter_batched yields lists of documents, one parquet row group at a time. Only the "train"
    # [AI] split is used: the validation shard is held out (it is used later to evaluate the model, and the
    # [AI] tokenizer is not supposed to peek at it).
    for batch in parquets_iter_batched(split="train"):
        for doc in batch:
            doc_text = doc
            if len(doc_text) > args.doc_cap:
                doc_text = doc_text[:args.doc_cap]
            nchars += len(doc_text)
            yield doc_text
            # [AI] stop (ending the iterator, hence the training data) once the character budget is exceeded
            if nchars > args.max_chars:
                return
text_iter = text_iterator()

# -----------------------------------------------------------------------------
# Train the tokenizer
t0 = time.time()
# [AI] The actual BPE training. Internally the text is first split by a regex (GPT-4 style, but with numbers
# [AI] limited to 1-2 digit chunks) into "words" so merges never cross word / punctuation boundaries; then the
# [AI] most frequent byte pairs are merged repeatedly. The special tokens are added afterwards on top of the
# [AI] learned vocabulary, outside the merge process.
tokenizer = RustBPETokenizer.train_from_iterator(text_iter, args.vocab_size)
t1 = time.time()
train_time = t1 - t0
print(f"Training time: {train_time:.2f}s")

# -----------------------------------------------------------------------------
# Save the tokenizer to disk
base_dir = get_base_dir()
tokenizer_dir = os.path.join(base_dir, "tokenizer")
tokenizer.save(tokenizer_dir)

# -----------------------------------------------------------------------------
# Quick inline sanity check
# [AI] Sanity check: encode -> decode must reproduce the text exactly (BPE over bytes is lossless, including
# [AI] for emoji / non-English characters). Failing the assert means a broken tokenizer.
test_text = """Hello world! This is a test.
Numbers: 123, 4567, 89
Contractions: I'm, you're, it's
Special chars: @#$%^&*()
Unicode: 你好世界 🌍"""
encoded = tokenizer.encode(test_text)
decoded = tokenizer.decode(encoded)
assert decoded == test_text

# -----------------------------------------------------------------------------
# One more thing: we wish to cache a mapping from token id to number of bytes of that token
# for efficient evaluation of bits per byte. Unlike the typical mean loss, this
# allows us to report a loss that is invariant to the vocab size of the tokenizer.
# The bits per byte on the validation set is then one of the primary metrics we care about.
vocab_size = tokenizer.get_vocab_size()
# [AI] ids of special tokens such as <|bos|> (document start marker); they do not correspond to real text
special_ids = set(tokenizer.encode_special(s) for s in tokenizer.get_special_tokens())
token_bytes = []
# [AI] Build token_bytes[id] = number of bytes of that token's text; special tokens get 0 so they are excluded
# [AI] from the byte count (and therefore from the bpb metric).
for token_id in range(vocab_size):
    if token_id in special_ids:
        token_bytes.append(0) # special tokens are not counted
    else:
        # use the raw bytes of the token: decoding to a string first corrupts
        # tokens that are not valid standalone UTF-8 (e.g. the raw bytes >= 0x80)
        num_bytes = len(tokenizer.decode_single_token_bytes(token_id))
        token_bytes.append(num_bytes)
# [AI] Stored as int32 on CPU; loaded later by evaluation code (get_token_bytes) and moved to the GPU.
token_bytes = torch.tensor(token_bytes, dtype=torch.int32, device='cpu')
token_bytes_path = os.path.join(tokenizer_dir, "token_bytes.pt")
with open(token_bytes_path, "wb") as f:
    torch.save(token_bytes, f)
print(f"Saved token_bytes to {token_bytes_path}")
