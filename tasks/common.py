# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Base class for all Tasks.
A Task is basically a dataset of conversations, together with some
metadata and often also evaluation criteria.
Example tasks: MMLU, ARC-Easy, ARC-Challenge, GSM8K, HumanEval, SmolTalk.
"""

"""
[AI] OVERVIEW. A "Task" is a dataset of CONVERSATIONS plus (optionally) a way to grade a model's answer. All
tasks produce the same data structure, so the same training / evaluation code works for every dataset. A
conversation is a plain dict:
  {"messages": [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}, ...], <extra keys>}
  - role is "system" (optional, first), "user" or "assistant"; user/assistant normally alternate.
  - content is usually a string, but may be a list of parts like {"type": "text" | "python" |
    "python_output", "text": ...} (used by GSM8K to represent calculator tool calls).
  - extra keys carry task-specific info for evaluation (e.g. "letters", "entry_point", "test").
Evaluation styles: 'categorical' (compare logits of the answer letters) vs 'generative' (sample text, then
grade).
"""
import os
import json
import random
import urllib.request
from collections.abc import Sequence
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock

from nanochat.common import get_base_dir


"""
[AI] Why this exists: it avoids depending on the HuggingFace `datasets` library. Data lives in an Arrow table
(a columnar in-memory format from pyarrow), and rows are converted to Python dicts only when requested.
"""
class HubDataset:
    """
    Minimal stand-in for a HuggingFace datasets Dataset: wraps a pyarrow
    Table and offers lazy row access and a seeded shuffle.
    """

    """
    [AI] permutation: optional integer array that maps logical row i -> physical row permutation[i]. This
    implements shuffling WITHOUT copying or reordering the underlying table.
    """
    def __init__(self, table: pa.Table, permutation: np.ndarray | None = None) -> None:
        self.table = table
        self.permutation = permutation

    def __len__(self) -> int:
        return self.table.num_rows

    """
    [AI] Returns a new HubDataset sharing the same table but with a seeded random order, so every run (and
    every distributed rank) sees the same deterministic ordering.
    """
    def shuffle(self, seed: int) -> "HubDataset":
        # matches datasets.Dataset.shuffle(seed=seed) exactly, row order comes out identical
        permutation = np.random.default_rng(seed).permutation(len(self))
        return HubDataset(self.table, permutation)

    def __getitem__(self, index: int) -> dict[str, Any]:
        # [AI] Translate the logical (possibly shuffled) index to the row number in the Arrow table.
        physical_index = index if self.permutation is None else int(self.permutation[index])
        """
        [AI] Lazily materialize just this one row: for each column take the cell and convert it to a Python
        object.
        """
        row = {column: self.table[column][physical_index].as_py() for column in self.table.column_names}
        return row


"""
[AI] Downloads (once) and loads a dataset split from the HuggingFace Hub using only urllib + pyarrow. Layout on
disk: <base_dir>/task_data/<repo>/<subset>/<split>/{00000.parquet, ..., manifest.json}. Parquet is a
compressed columnar file format; each dataset has an auto-generated parquet export on the Hub.
"""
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
    manifest_path = os.path.join(shards_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        os.makedirs(shards_dir, exist_ok=True)
        """
        [AI] Under torchrun all ranks run this code at the same time; the file lock makes sure only ONE
        downloads while the others wait, and then they all find the finished manifest. Avoids duplicate
        downloads / corrupted files.
        """
        with FileLock(manifest_path + ".lock"):
            # only a single rank acquires the lock and downloads, the others block
            # here and then skip the download because they recheck the manifest
            if not os.path.exists(manifest_path):
                listing_url = f"https://huggingface.co/api/datasets/{repo_id}/parquet/{subset}/{split}"
                with urllib.request.urlopen(listing_url) as response:
                    shard_urls = json.loads(response.read())
                filenames = []
                for shard_index, shard_url in enumerate(shard_urls):
                    filename = f"{shard_index:05d}.parquet"
                    print(f"Downloading {shard_url} ...")
                    with urllib.request.urlopen(shard_url) as response:
                        content = response.read()
                    with open(os.path.join(shards_dir, filename), "wb") as f:
                        f.write(content)
                    filenames.append(filename)
                with open(manifest_path, "w") as f:
                    json.dump(filenames, f)
    with open(manifest_path, "r") as f:
        filenames = json.load(f)
    shard_paths = [os.path.join(shards_dir, filename) for filename in filenames]
    """
    [AI] Read every shard fully into memory (Arrow tables) and concatenate them into one table, so the whole
    split is held in RAM; row access afterwards is a cheap in-memory lookup.
    """
    tables = [pq.read_table(path) for path in shard_paths]
    table = pa.concat_tables(tables)
    return HubDataset(table)


"""
[AI] Interface of every task. Subclasses implement: eval_type, num_examples(), get_example(i) -> conversation,
and evaluate(conversation, response) -> correct/incorrect. The base class adds slicing (start/stop/step).
"""
class Task:
    """
    Base class of a Task. Allows for lightweight slicing of the underlying dataset.
    """

    """
    [AI] Logical view over the dataset like Python's slice(start, stop, step): nothing is copied. Useful for
    e.g. holding out part of a dataset or evaluating only a subset.
    """
    def __init__(self, start: int = 0, stop: int | None = None, step: int = 1) -> None:
        # allows a lightweight logical view over a dataset
        assert start >= 0, f"Start must be non-negative, got {start}"
        assert stop is None or stop >= start, f"Stop should be greater than or equal to start, got {stop} and {start}"
        assert step >= 1, f"Step must be strictly positive, got {step}"
        self.start = start
        self.stop = stop # could be None here
        self.step = step

    """
    [AI] 'generative': the model must write its answer (grade the text, e.g. GSM8K, HumanEval). 'categorical':
    multiple choice, graded by which answer letter gets the highest logit (e.g. MMLU, ARC).
    """
    @property
    def eval_type(self) -> str:
        # one of 'generative' | 'categorical'
        raise NotImplementedError

    def num_examples(self) -> int:
        raise NotImplementedError

    def get_example(self, index: int) -> dict[str, Any]:
        raise NotImplementedError

    # [AI] Number of items in the sliced view = ceil((stop - start) / step), computed with integer arithmetic.
    def __len__(self) -> int:
        start = self.start
        stop = self.num_examples() if self.stop is None else self.stop
        step = self.step
        span = stop - start
        num = (span + step - 1) // step # ceil_div(span, step)
        assert num >= 0, f"Negative number of examples???: {num}" # prevent footguns
        return num

    """
    [AI] Map the logical index in the view to the underlying dataset index (start + index * step) and build the
    conversation lazily (get_example is called every time; nothing is cached).
    """
    def __getitem__(self, index: int) -> dict[str, Any]:
        assert isinstance(index, int), f"Index must be an integer, got {type(index)}"
        physical_index = self.start + index * self.step
        conversation = self.get_example(physical_index)
        return conversation

    def evaluate(self, problem: dict[str, Any], completion: str) -> bool | int:
        raise NotImplementedError


"""
[AI] A Task that interleaves several tasks. Used in SFT (supervised fine-tuning) to train on a blend of
datasets, so the model learns many skills at once and each batch contains a mix, instead of finishing one
dataset before starting the next (which could cause the model to forget earlier ones).
"""
class TaskMixture(Task):
    """
    For SFT Training it becomes useful to train on a mixture of datasets.
    Fun trick: if you wish to oversample any task, just pass it in multiple times in the list.
    """

    def __init__(self, tasks: Sequence[Task], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # tasks is a list of Task objects
        self.tasks = tasks
        # [AI] Sizes of each sub-task; the mixture contains all of their examples (concatenated, then shuffled).
        self.lengths = [len(task) for task in self.tasks]
        self.num_conversations = sum(self.lengths)
        # Build list of all (task_idx, local_idx) pairs
        """
        [AI] index_map[k] = (which task, which example within that task) for the k-th conversation of the
        mixture. The list is shuffled once with a fixed seed (42), so the order is deterministic and
        reproducible across runs/ranks.
        """
        self.index_map: list[tuple[int, int]] = []
        for task_idx, task_length in enumerate(self.lengths):
            for local_idx in range(task_length):
                self.index_map.append((task_idx, local_idx))
        # Deterministically shuffle to mix tasks throughout training
        rng = random.Random(42)
        rng.shuffle(self.index_map)
        # Note: this is not the most elegant or best solution, but it's ok for now

    def num_examples(self) -> int:
        return self.num_conversations

    """
    [AI] Look up the shuffled position, then delegate to the sub-task. Listing a task twice in `tasks` simply
    adds its examples twice to index_map, i.e. oversamples it.
    """
    def get_example(self, index: int) -> dict[str, Any]:
        """
        Access conversations according to a deterministic shuffle of all examples.
        This ensures tasks are mixed throughout training, regardless of dataset size.
        """
        assert 0 <= index < self.num_conversations, f"Index {index} out of range for mixture with {self.num_conversations} conversations"
        task_idx, local_idx = self.index_map[index]
        return self.tasks[task_idx][local_idx]


"""
[AI] Unlike TaskMixture, no shuffling: tasks are concatenated in order (task 1's examples, then task 2's, ...).
Useful for a curriculum, e.g. easy data first, harder data later.
"""
class TaskSequence(Task):
    """
    For SFT Training sometimes we want to sequentially train on a list of tasks.
    This is useful for cases that require a training curriculum.
    """

    def __init__(self, tasks: Sequence[Task], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tasks = tasks
        self.lengths = [len(task) for task in self.tasks]
        self.num_conversations = sum(self.lengths)

    def num_examples(self) -> int:
        return self.num_conversations

    """
    [AI] Walk through the sub-tasks, subtracting each task's length until the index falls inside one of them (a
    linear scan over the number of tasks, which is small).
    """
    def get_example(self, index: int) -> dict[str, Any]:
        assert 0 <= index < self.num_conversations, f"Index {index} out of range for sequence with {self.num_conversations} conversations"
        for task_idx, task_length in enumerate(self.lengths):
            if index < task_length:
                return self.tasks[task_idx][index]
            index -= task_length


"""
[AI] Renders a multiple-choice question as a user prompt. Example output for letters A,B and choices "4","5":
  Multiple Choice question: What is 2+2?
  - 4=A
  - 5=B
"""
#[AI] 
"""
[AI]   Respond only with the letter of the correct answer.
The model is expected to reply with just the letter, which categorical evaluation reads off the logits.
"""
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
    query = f"Multiple Choice question: {question}\n"
    query += "".join([f"- {choice}={letter}\n" for letter, choice in zip(letters, choices)])
    query += "\nRespond only with the letter of the correct answer."
    return query


"""
[AI] Smoke test of slicing: a slice [5:10] of a dataset must give the same item at 0 as item 5 of the full
dataset. (auxiliary_train is MMLU's large training split.)
"""
if __name__ == "__main__":
    # very lightweight test of slicing
    from tasks.mmlu import MMLU

    ds = MMLU(subset="all", split="auxiliary_train")
    print("Length of MMLU: ", len(ds))
    ex = ds[5]
    print("5th example: ", ex)

    ds = MMLU(subset="all", split="auxiliary_train", start=5, stop=10)
    print("Length of sliced MMLU[5:10]: ", len(ds))
    print("0th example of sliced MMLU: ", ds[0])

    print("They match: ", ex == ds[0])
