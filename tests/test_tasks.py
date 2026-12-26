"""
Test the Task container machinery: slicing views, mixtures, and the
HubDataset parquet wrapper (in-memory, no network).

python -m pytest tests/test_tasks.py -v
"""

from typing import Any, TypedDict

import numpy as np
import pyarrow as pa
from tasks.common import Task, TaskMixture, HubDataset, render_mc


"""[Codex] Tag each synthetic row with its source and index. This lets a test detect a missing or
    duplicated item without loading, formatting or tokenizing real questions."""
class ToyExample(TypedDict):
    i: int
    tag: str


class ToyTask(Task[ToyExample]):
    """A trivial task: example i is just {'i': i, 'tag': tag}."""

    def __init__(self, n: int = 10, tag: str = "a", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.n = n
        self.tag = tag

    def num_examples(self) -> int:
        return self.n

    def get_example(self, index: int) -> ToyExample:
        return {"i": index, "tag": self.tag}


def test_task_full() -> None:
    """[Codex] The first and last positions check both ends of the default half-open slice before we
        try offsets and strides."""
    task = ToyTask(n=10)
    assert len(task) == 10
    assert task[0] == {"i": 0, "tag": "a"}
    assert task[9] == {"i": 9, "tag": "a"}


def test_task_slicing() -> None:
    # a view of [5, 10) has 5 examples and maps logical to physical indices
    task = ToyTask(n=10, start=5, stop=10)
    assert len(task) == 5
    assert task[0]["i"] == 5
    # step slicing uses ceil division for the length
    """[Codex] A stride of three leaves a final valid item at index nine.
        This example catches length calculations that round the number of steps down."""
    task = ToyTask(n=10, start=0, stop=10, step=3) # 0, 3, 6, 9
    assert len(task) == 4
    assert [task[i]["i"] for i in range(4)] == [0, 3, 6, 9]


def test_mixture_covers_all_examples_deterministically() -> None:
    mixture = TaskMixture([ToyTask(n=3, tag="a"), ToyTask(n=5, tag="b")])
    assert len(mixture) == 8
    examples = [mixture[i] for i in range(8)]
    # every example appears exactly once
    """[Codex] Sorting removes order from the coverage check. Separately rebuild the mixture and
        compare its unsorted sequence to check reproducibility."""
    keys = sorted((ex["tag"], ex["i"]) for ex in examples)
    assert keys == [("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("b", 2), ("b", 3), ("b", 4)]
    # the shuffle is deterministic: a second instance yields the same order
    mixture2 = TaskMixture([ToyTask(n=3, tag="a"), ToyTask(n=5, tag="b")])
    assert examples == [mixture2[i] for i in range(8)]
    # and the tasks are actually interleaved, not concatenated
    assert [ex["tag"] for ex in examples] != ["a"] * 3 + ["b"] * 5


def test_mixture_oversampling() -> None:
    # passing a task twice doubles its examples
    """[Codex] Repeating a source gives it more draws per pass.
        Even identical examples contribute separate entries to the mixture's index table."""
    mixture = TaskMixture([ToyTask(n=3), ToyTask(n=3)])
    assert len(mixture) == 6


def test_hub_dataset_rows() -> None:
    """[Codex] An in-memory Arrow table exercises conversion to a Python row without a network
        download or a Parquet file."""
    table = pa.table({"x": list(range(100)), "y": [str(i) for i in range(100)]})
    ds = HubDataset(table)
    assert len(ds) == 100
    assert ds[7] == {"x": 7, "y": "7"}


def test_hub_dataset_shuffle_matches_numpy() -> None:
    # the shuffle must reproduce datasets.Dataset.shuffle(seed) exactly,
    # which is a np.random.default_rng(seed) permutation
    table = pa.table({"x": list(range(100))})
    ds = HubDataset(table).shuffle(seed=42)
    """[Codex] Match the entire index sequence against the seeded permutation, then check that
        creating a shuffled view left the underlying table in its original order."""
    perm = np.random.default_rng(42).permutation(100)
    assert [ds[i]["x"] for i in range(100)] == [int(p) for p in perm]
    # shuffling returns a view; the original order is untouched
    assert HubDataset(table)[0] == {"x": 0}


def test_render_mc_letter_binding() -> None:
    """[Codex] Spacing affects tokenization. A bare letter after '=' should match the form of the
        single-letter answer used for categorical scoring."""
    query = render_mc("What is 1+1?", ("A", "B"), ("1", "2"))
    # the letter must directly follow '=' with no whitespace, so that the
    # prompt token for "A" matches the assistant's bare "A" response token
    assert "=A\n" in query and "=B\n" in query
