# NOTE: comments tagged "[AI]" were added later to explain the code; untagged comments are the original ones.
"""
Test the Task container machinery: slicing views, mixtures, and the
HubDataset parquet wrapper (in-memory, no network).

python -m pytest tests/test_tasks.py -v
"""

# [AI] BACKGROUND: a "Task" is a dataset of conversations (MMLU, GSM8K, SmolTalk, ...) used for SFT training and
# [AI] evaluation. tasks/common.py provides the shared machinery tested here, with no network or model needed:
# [AI]   Task        - base class with a cheap "view" (start/stop/step slicing) over an underlying dataset
# [AI]   TaskMixture - concatenates several tasks and shuffles them deterministically, for SFT training mixes
# [AI]   HubDataset  - tiny stand-in for HuggingFace `datasets`, backed by a pyarrow table in memory
# [AI]   render_mc   - the prompt format for multiple-choice questions
import numpy as np
import pyarrow as pa
from tasks.common import Task, TaskMixture, HubDataset, render_mc


# [AI] A minimal concrete Task for testing the base-class logic in isolation: example i is just {'i': i, 'tag': tag}.
# [AI] The tag lets mixture tests tell which source task an example came from.
class ToyTask(Task):
    """A trivial task: example i is just {'i': i, 'tag': tag}."""

    def __init__(self, n=10, tag="a", **kwargs):
        super().__init__(**kwargs)
        self.n = n
        self.tag = tag

    def num_examples(self):
        return self.n

    def get_example(self, index):
        return {"i": index, "tag": self.tag}


# [AI] Sanity check of the default view (start=0, stop=None, step=1): length = number of examples, and
# [AI] indexing maps directly onto the underlying get_example().
def test_task_full():
    task = ToyTask(n=10)
    assert len(task) == 10
    assert task[0] == {"i": 0, "tag": "a"}
    assert task[9] == {"i": 9, "tag": "a"}


# [AI] Slicing makes a *logical* view without copying data: SFT/eval use it to take sub-ranges (e.g. only the
# [AI] first N problems, or every k-th one). Task.__len__ must be ceil((stop-start)/step) and __getitem__ must
# [AI] map logical index -> physical index = start + index*step. Off-by-one bugs here would silently drop or
# [AI] repeat training/eval examples.
def test_task_slicing():
    # a view of [5, 10) has 5 examples and maps logical to physical indices
    task = ToyTask(n=10, start=5, stop=10)
    assert len(task) == 5
    assert task[0]["i"] == 5
    # step slicing uses ceil division for the length
    task = ToyTask(n=10, start=0, stop=10, step=3) # 0, 3, 6, 9
    assert len(task) == 4
    assert [task[i]["i"] for i in range(4)] == [0, 3, 6, 9]


# [AI] SFT trains on a blend of tasks. TaskMixture builds a list of (task, local index) pairs and shuffles it
# [AI] with a fixed seed. Properties that matter: (1) nothing lost or duplicated (a permutation of all examples);
# [AI] (2) the same order on every construction -- required so that, under multi-GPU training / resume,
# [AI] every process sees the identical data order; (3) tasks are interleaved, so a batch isn't all one task.
def test_mixture_covers_all_examples_deterministically():
    mixture = TaskMixture([ToyTask(n=3, tag="a"), ToyTask(n=5, tag="b")])
    assert len(mixture) == 8
    examples = [mixture[i] for i in range(8)]
    # every example appears exactly once
    keys = sorted((ex["tag"], ex["i"]) for ex in examples)
    assert keys == [("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("b", 2), ("b", 3), ("b", 4)]
    # the shuffle is deterministic: a second instance yields the same order
    mixture2 = TaskMixture([ToyTask(n=3, tag="a"), ToyTask(n=5, tag="b")])
    assert examples == [mixture2[i] for i in range(8)]
    # and the tasks are actually interleaved, not concatenated
    assert [ex["tag"] for ex in examples] != ["a"] * 3 + ["b"] * 5


# [AI] Documented trick: to oversample a task (e.g. weight GSM8K more), just list it several times. Each copy
# [AI] contributes its full set of examples, so the mixture length is the sum of the parts.
def test_mixture_oversampling():
    # passing a task twice doubles its examples
    mixture = TaskMixture([ToyTask(n=3), ToyTask(n=3)])
    assert len(mixture) == 6


# [AI] HubDataset must behave like a list of row dicts: len() is the row count and indexing returns
# [AI] {column: python value} (via .as_py()), converting from Arrow's columnar storage lazily per row.
def test_hub_dataset_rows():
    table = pa.table({"x": list(range(100)), "y": [str(i) for i in range(100)]})
    ds = HubDataset(table)
    assert len(ds) == 100
    assert ds[7] == {"x": 7, "y": "7"}


# [AI] Reproducibility: tasks used to be loaded with HuggingFace's Dataset.shuffle(seed). HubDataset replaces
# [AI] that library, and must produce the *same* row order for the same seed (a numpy default_rng permutation),
# [AI] so results stay comparable with earlier runs. The shuffle is a lazy index permutation, not a data copy.
def test_hub_dataset_shuffle_matches_numpy():
    # the shuffle must reproduce datasets.Dataset.shuffle(seed) exactly,
    # which is a np.random.default_rng(seed) permutation
    table = pa.table({"x": list(range(100))})
    ds = HubDataset(table).shuffle(seed=42)
    perm = np.random.default_rng(42).permutation(100)
    assert [ds[i]["x"] for i in range(100)] == [int(p) for p in perm]
    # shuffling returns a view; the original order is untouched
    assert HubDataset(table)[0] == {"x": 0}


# [AI] Multiple-choice prompts show each choice as "<choice>=<letter>". The model is trained to answer with
# [AI] just the bare letter. Tokenizers give "A" and " A" (leading space) different token ids, so the prompt's
# [AI] letter must have no space after "=", making it the same token the model is asked to emit. This test
# [AI] guards that formatting detail (the render_mc docstring notes smaller models are sensitive to it).
def test_render_mc_letter_binding():
    query = render_mc("What is 1+1?", ("A", "B"), ("1", "2"))
    # the letter must directly follow '=' with no whitespace, so that the
    # prompt token for "A" matches the assistant's bare "A" response token
    assert "=A\n" in query and "=B\n" in query
