"""
Base class for all Tasks.
A Task is basically a dataset of conversations, together with some
metadata and often also evaluation criteria.
Example tasks: MMLU, ARC-Easy, ARC-Challenge, GSM8K, HumanEval, SmolTalk.
"""

from __future__ import annotations

import os
import json
import random
import urllib.request
from collections.abc import Sequence
from typing import Any, Generic, Literal, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray
import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from nanochat.common import get_base_dir


class HubDataset:
    """
    Minimal stand-in for a HuggingFace datasets Dataset: wraps a pyarrow
    Table and offers lazy row access and a seeded shuffle.
    """

    def __init__(self, table: pa.Table, permutation: NDArray[np.int64] | None = None) -> None:
        self.table = table
        self.permutation = permutation

    def __len__(self) -> int:
        return self.table.num_rows

    def shuffle(self, seed: int) -> HubDataset:
        # matches datasets.Dataset.shuffle(seed=seed) exactly, row order comes out identical
        """[Codex] Keep the Arrow data in place. Only the ordering takes extra memory, one integer
            per row. A fixed seed makes two processes agree on which example comes first."""
        permutation = np.random.default_rng(seed).permutation(len(self))
        return HubDataset(self.table, permutation)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """[Codex] Translate the visible index once, then materialize just this row as Python
            objects. Repeated scalar conversion costs CPU time but avoids keeping a second
            copy of the whole dataset in Python."""
        physical_index = index if self.permutation is None else int(self.permutation[index])
        row: dict[str, Any] = {column: self.table[column][physical_index].as_py() for column in self.table.column_names}
        return row


def load_hub_dataset(repo_id: str, subset: str = "default", split: str = "train") -> HubDataset:
    """
    Minimal stand-in for HuggingFace datasets.load_dataset(repo_id, subset, split=split).
    Every dataset on the hub has an auto-generated parquet export. We list the parquet
    shards via the hub API, download them (once) into the local cache directory, and
    read them with pyarrow. Under torchrun, only one rank downloads, the others wait.
    """
    base_dir = get_base_dir()
    slug = repo_id.replace("/", "--")
    shards_dir = os.path.join(base_dir, "task_data", slug, subset, split)
    # the manifest is written last, so its existence means the download completed
    """[Codex] Separate cache entries by dataset, configuration and split. A saved file list lets
        the common case skip the network and read the local shards in the same order."""
    manifest_path = os.path.join(shards_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        os.makedirs(shards_dir, exist_ok=True)
        with FileLock(manifest_path + ".lock"):
            # only a single rank acquires the lock and downloads, the others block
            # here and then skip the download because they recheck the manifest
            if not os.path.exists(manifest_path):
                listing_url = f"https://huggingface.co/api/datasets/{repo_id}/parquet/{subset}/{split}"
                with urllib.request.urlopen(listing_url) as response:
                    shard_urls: list[str] = json.loads(response.read())
                filenames: list[str] = []
                for shard_index, shard_url in enumerate(shard_urls):
                    filename = f"{shard_index:05d}.parquet"
                    print(f"Downloading {shard_url} ...")
                    """[Codex] This loop buffers a complete shard in RAM before writing it.
                        Serial downloads keep the number of simultaneous requests low but make
                        the first run wait for each shard in turn."""
                    with urllib.request.urlopen(shard_url) as response:
                        content = response.read()
                    with open(os.path.join(shards_dir, filename), "wb") as f:
                        f.write(content)
                    filenames.append(filename)
                """[Codex] Publish the list only after all shard files have been written. A failure
                    earlier in the loop leaves no new manifest, so a later run can try again."""
                with open(manifest_path, "w") as f:
                    json.dump(filenames, f)
    with open(manifest_path, "r") as f:
        filenames = json.load(f)
    shard_paths = [os.path.join(shards_dir, filename) for filename in filenames]
    """[Codex] Loading is eager at the Arrow level. Even if the caller asks for ten examples, each
        process reads every shard for this split. Only the conversion to Python rows is lazy."""
    tables = [pq.read_table(path) for path in shard_paths]
    table = pa.concat_tables(tables)
    return HubDataset(table)


# Indexing a task, a mixture or a sequence returns the underlying example type.
ExampleT = TypeVar("ExampleT")
ItemT = TypeVar("ItemT", covariant=True)


class ExampleSource(Protocol[ItemT]):
    """Mixtures read examples from tasks without calling their grading methods."""

    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> ItemT: ...


class Task(Generic[ExampleT]):
    """
    Base class of a Task. Allows for lightweight slicing of the underlying dataset.
    """

    def __init__(self, start: int = 0, stop: int | None = None, step: int = 1) -> None:
        # allows a lightweight logical view over a dataset
        assert start >= 0, f"Start must be non-negative, got {start}"
        assert stop is None or stop >= start, f"Stop should be greater than or equal to start, got {stop} and {start}"
        assert step >= 1, f"Step must be strictly positive, got {step}"
        self.start = start
        self.stop = stop # could be None here
        self.step = step

    @property
    def eval_type(self) -> Literal["categorical", "generative"]:
        # one of 'generative' | 'categorical'
        raise NotImplementedError

    def num_examples(self) -> int:
        raise NotImplementedError

    def get_example(self, index: int) -> ExampleT:
        raise NotImplementedError

    def __len__(self) -> int:
        start = self.start
        stop = self.num_examples() if self.stop is None else self.stop
        step = self.step
        """[Codex] Count indices in a half-open range in constant time. For [5:10:2], the span is
            five and ceiling division gives three usable rows (5, 7, 9)."""
        span = stop - start
        num = (span + step - 1) // step # ceil_div(span, step)
        assert num >= 0, f"Negative number of examples???: {num}" # prevent footguns
        return num

    def __getitem__(self, index: int) -> ExampleT:
        assert isinstance(index, int), f"Index must be an integer, got {type(index)}"
        """[Codex] Map a slice position back to its source row with one multiply and one add.
            Subclasses can render just that example, even for a slice with millions of
            positions."""
        physical_index = self.start + index * self.step
        conversation = self.get_example(physical_index)
        return conversation

    def evaluate(self, problem: ExampleT, completion: str, /) -> int:
        raise NotImplementedError


class TaskMixture(Task[ExampleT]):
    """
    For SFT Training it becomes useful to train on a mixture of datasets.
    Fun trick: if you wish to oversample any task, just pass it in multiple times in the list.
    """

    def __init__(self, tasks: Sequence[ExampleSource[ExampleT]], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # tasks is a list of Task objects
        self.tasks = tasks
        self.lengths = [len(task) for task in self.tasks]
        self.num_conversations = sum(self.lengths)
        # Build list of all (task_idx, local_idx) pairs
        """[Codex] Build a lookup table of pairs instead of copying conversations.
            This pays linear setup time and memory for constant-time selection of a source task
            and its row during training."""
        self.index_map: list[tuple[int, int]] = []
        for task_idx, task_length in enumerate(self.lengths):
            for local_idx in range(task_length):
                self.index_map.append((task_idx, local_idx))
        # Deterministically shuffle to mix tasks throughout training
        """[Codex] Shuffle the pairs together.
            A task with twice as many rows supplies twice as many examples per pass, although its
            share of training tokens also depends on message lengths."""
        rng = random.Random(42)
        rng.shuffle(self.index_map)
        # Note: this is not the most elegant or best solution, but it's ok for now

    def num_examples(self) -> int:
        return self.num_conversations

    def get_example(self, index: int) -> ExampleT:
        """
        Access conversations according to a deterministic shuffle of all examples.
        This ensures tasks are mixed throughout training, regardless of dataset size.
        """
        assert 0 <= index < self.num_conversations, f"Index {index} out of range for mixture with {self.num_conversations} conversations"
        task_idx, local_idx = self.index_map[index]
        return self.tasks[task_idx][local_idx]


class TaskSequence(Task[ExampleT]):
    """
    For SFT Training sometimes we want to sequentially train on a list of tasks.
    This is useful for cases that require a training curriculum.
    """

    def __init__(self, tasks: Sequence[ExampleSource[ExampleT]], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tasks = tasks
        self.lengths = [len(task) for task in self.tasks]
        self.num_conversations = sum(self.lengths)

    def num_examples(self) -> int:
        return self.num_conversations

    def get_example(self, index: int) -> ExampleT:
        assert 0 <= index < self.num_conversations, f"Index {index} out of range for sequence with {self.num_conversations} conversations"
        """[Codex] Walk the task lengths, subtracting whole tasks until the index becomes local.
            This stores one count per task but may inspect every task for a single lookup."""
        for task_idx, task_length in enumerate(self.lengths):
            if index < task_length:
                return self.tasks[task_idx][index]
            index -= task_length
        raise IndexError("Index exceeds the combined task lengths")


def render_mc(question: str, letters: Sequence[str], choices: Sequence[str]) -> str:
    """
    The common multiple choice rendering format we will use.

    Note two important design decisions:
    1)
    Bigger models don't care as much, but smaller models prefer to have
    the letter *after* the choice, which results in better binding.
    2)
    There is no whitespace between the delimiter (=) and the letter.
    This is actually critical because the tokenizer has different token ids
    for " A" vs. "A". The assistant responses will be just the letter itself,
    i.e. "A", so it is important that here in the prompt it is the exact same
    token, i.e. "A" with no whitespace before it. Again, bigger models don't care
    about this too much, but smaller models do care about some of these details.
    """
    """[Codex] Use one template for training and evaluation.
        A longer question or more choices adds tokens to the prompt, increasing attention work
        even though the final answer is one letter."""
    query = f"Multiple Choice question: {question}\n"
    query += "".join([f"- {choice}={letter}\n" for letter, choice in zip(letters, choices)])
    query += "\nRespond only with the letter of the correct answer."
    return query


if __name__ == "__main__":
    # very lightweight test of slicing
    from tasks.mmlu import MMLU

    """[Codex] Compare two ways to fetch the same question. The second construction can reuse the
        disk cache, but it still loads the split and constructs the seeded permutation again."""
    ds = MMLU(subset="all", split="auxiliary_train")
    print("Length of MMLU: ", len(ds))
    ex = ds[5]
    print("5th example: ", ex)

    ds = MMLU(subset="all", split="auxiliary_train", start=5, stop=10)
    print("Length of sliced MMLU[5:10]: ", len(ds))
    print("0th example of sliced MMLU: ", ds[0])

    print("They match: ", ex == ds[0])
