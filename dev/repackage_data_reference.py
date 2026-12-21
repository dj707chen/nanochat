# NOTE: comments tagged "[AI]" were added later to explain the code; untagged comments are the original ones.
"""
Repackage a given dataset into simple parquet shards:

- each shard is ~100MB in size (after zstd compression)
- parquets are written with row group size of 1000
- shuffle the dataset

This will be uploaded to HuggingFace for hosting.
The big deal is that our DataLoader will be able to stream
the data and cache it along the way on disk, decreasing the
training latency.

Historical context:
Originally, nanochat used the FinewebEdu-100B dataset.
Then we switched to the ClimbMix-400B dataset due to superior performance.
This script documents how both were prepared.

The outputs are here:

https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle
https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle

NOTE: This file is meant only as reference/documentation of the
dataset preparation and it is not used during the project runtime.
(For that reason, it imports `datasets`, which is not a nanochat
dependency - pip install it ad hoc if you actually want to run this.)
"""
# [AI] -----------------------------------------------------------------------------
# [AI] OVERVIEW: pretraining needs a huge pile of plain text. Public datasets come in awkward formats (different
# [AI] column names, token ids instead of text, arbitrary ordering, huge files). This one-off script converts a
# [AI] source dataset into a uniform layout: a folder of "shards" (shard_00000.parquet, shard_00001.parquet, ...),
# [AI] each holding a single column called "text" with ~250M characters of documents. Uniform, shuffled,
# [AI] similarly-sized shards let nanochat download only as many shards as a run needs (python -m
# [AI] nanochat.dataset -n 8) and stream them in order during training.
# [AI] Parquet = a compressed columnar file format; a "row group" is a chunk of rows inside the file that can be
# [AI] read independently, which is what makes streaming/sharding across GPUs convenient.
import os
import time

# [AI] `datasets` (HuggingFace) downloads/streams the source corpus; pyarrow writes the parquet shards.
from datasets import load_dataset
import pyarrow.parquet as pq
import pyarrow as pa

# You can change these:
# [AI] which source corpus to repackage: "climbmix" (current default) or "fineweb_edu" (original), see below
dataset_tag = "climbmix"
# [AI] push the finished shards to a HuggingFace dataset repo at the end (needs an HF_TOKEN env var)
upload_to_hf = True

# Dataset configurations:
# [AI] Each branch fills in the same variables so that the rest of the script is dataset-agnostic:
# [AI] dataset_kwargs (how to load), data_column_name (where the document lives), tokenizer (to decode token ids
# [AI] back into text if the dataset ships pre-tokenized, else None), and names for the output/upload.
if dataset_tag == "fineweb_edu":
    dataset_kwargs = {
        "path": "HuggingFaceFW/fineweb-edu",
        "split": "train",
        "name": "sample-100BT", # ~100B GPT-2 tokens at ~3 chars/token => ~300B chars total
    }
    output_dirname = "fineweb_edu"
    data_column_name = "text"
    # [AI] FineWeb-Edu stores raw text already, so no tokenizer / decoding is needed
    tokenizer = None
    upload_tag = "fineweb-edu-100b-shuffle"

elif dataset_tag == "climbmix":
    # [AI] ClimbMix ships as lists of integer token ids (GPT-2 BPE), not text. We decode them back to text so that
    # [AI] nanochat can train its own tokenizer and re-tokenize with it (the original token ids are useless to us).
    import tiktoken # the ClimbMix data is stored tokenized with GPT-2 tokenizer
    dataset_kwargs = {
        "path": "nvidia/Nemotron-ClimbMix",
        "split": "train",
    }
    output_dirname = "climbmix"
    data_column_name = "tokens"
    tokenizer = tiktoken.encoding_for_model("gpt-2")
    upload_tag = "climbmix-400b-shuffle"

else:
    raise ValueError(f"Unknown dataset tag: {dataset_tag}")

# Source dataset
# [AI] (this can download a very large amount of data the first time; it is cached on disk by HuggingFace)
ds = load_dataset(**dataset_kwargs)

# Shuffle to scramble the order
# [AI] Why shuffle: source datasets can be ordered (by crawl date, source, quality bucket...). Shuffling
# [AI] with a fixed seed makes every shard a representative sample of the whole corpus, so training on just the
# [AI] first N shards (as the scripts do) sees a similar distribution to using all of them, and it is reproducible.
ds = ds.shuffle(seed=42)
ndocs = len(ds) # total number of documents to process
# [AI] (only used for the progress / time-remaining estimate printed after each shard)
print(f"Total number of documents: {ndocs}")

# Repackage into parquet files
# [AI] (hard-coded to the author's machine; adjust the path if you actually run this)
output_dir = f"/home/ubuntu/.cache/nanochat/base_data_{output_dirname}"
os.makedirs(output_dir, exist_ok=True)

# Write to parquet files
# [AI] A shard is closed once it holds >= 250M characters of text (~100MB after zstd compression, as noted in the
# [AI] docstring). Sizing shards by characters rather than documents keeps shard sizes similar when documents
# [AI] vary in length.
chars_per_shard = 250_000_000
row_group_size = 1024 # HF uses 1000 but we use multiple of 2, nicer for distributed data loader later
# [AI] (as the comment says, a power of two is friendlier to a distributed loader that splits row groups
# [AI] across GPU ranks; the loader itself lives in nanochat/dataset.py)
# [AI] running state for the shard currently being filled, plus global counters for the ETA print-out
shard_docs = []
shard_index = 0
shard_characters = 0
total_docs_processed = 0
total_time_spent = 0
t0 = time.time()
# [AI] Single pass over the shuffled corpus: accumulate documents in memory, flush a shard when it is big enough.
for doc in ds:
    data = doc[data_column_name]
    text = tokenizer.decode(data) if tokenizer is not None else data
    # [AI] (token ids -> text for ClimbMix; unchanged text for FineWeb-Edu)
    shard_docs.append(text)
    shard_characters += len(text)
    # [AI] Only cut a shard when BOTH conditions hold: enough characters, and the document count is an exact
    # [AI] multiple of row_group_size so that every row group in the file is completely full (no ragged last
    # [AI] row group). Documents aren't split across shards. The shard may therefore slightly exceed 250M chars.
    collected_enough_chars = shard_characters >= chars_per_shard
    docs_multiple_of_row_group_size = len(shard_docs) % row_group_size == 0
    if collected_enough_chars and docs_multiple_of_row_group_size: # leads to ~100MB of text (compressed)
        shard_path = os.path.join(output_dir, f"shard_{shard_index:05d}.parquet")
        # [AI] one-column Arrow table: each row is one document; the column name "text" is what nanochat reads
        shard_table = pa.Table.from_pydict({"text": shard_docs})
        pq.write_table(
            shard_table,
            shard_path,
            row_group_size=row_group_size,
            # [AI] Format/perf choices (all about small, fast-to-read text files):
            # [AI] zstd level 3 = a modest compression level (zstd's own default) that keeps decompression fast
            # [AI] for streaming; dictionary encoding helps repeated categorical values, but not free-form text.
            use_dictionary=False, # this is usually used for categorical data
            compression="zstd", # Valid values: {‘NONE’, ‘SNAPPY’, ‘GZIP’, ‘BROTLI’, ‘LZ4’, ‘ZSTD’}
            compression_level=3,
            write_statistics=False, # not needed for text
        )
        # [AI] bookkeeping: per-shard wall time, then a running average per doc to extrapolate the remaining time
        t1 = time.time()
        dt = t1 - t0 # for this shard alone
        t0 = t1
        total_docs_processed += len(shard_docs)
        total_time_spent += dt
        remaining_docs = ndocs - total_docs_processed
        avg_time_per_doc = total_time_spent / total_docs_processed
        remaining_time = remaining_docs * avg_time_per_doc
        remaining_time_hours = remaining_time / 3600
        print(f"Wrote {shard_path}. #documents: {len(shard_docs)} | #characters: {shard_characters} | time: {dt:.2f}s | remaining time: {remaining_time_hours:.2f}h")
        shard_docs = []
        shard_characters = 0
        shard_index += 1
        # [AI] (state for the next shard is reset just above; the shard index advances so the next file is
        # [AI] shard_{index:05d}.parquet, zero-padded so that files sort lexicographically in order)

# [AI] (Any leftover documents at the very end that never fill a complete shard are simply not written.)
# Demonstration of how the data was later uploaded to HuggingFace
# [AI] Upload with huggingface_hub: upload_large_folder is designed for many big files, uploading in chunks and
# [AI] being resumable. The token comes from the HF_TOKEN environment variable so no secrets live in the script.
if upload_to_hf:
    from huggingface_hub import HfApi
    token = os.getenv("HF_TOKEN")
    api = HfApi(token=token)
    api.upload_large_folder(
        folder_path=output_dir,
        repo_id=f"karpathy/{upload_tag}",
        repo_type="dataset",
    )
