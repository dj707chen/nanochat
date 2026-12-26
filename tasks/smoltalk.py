# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
SmolTalk by HuggingFace. Good "general" conversational dataset.
https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk
We use the "smol" version, which is more appropriate for smaller models.
"""

"""
[AI] SmolTalk is a general-purpose chat dataset (multi-turn user/assistant dialogues) used for SFT, to teach
the model how to behave as a conversational assistant. It has no correct answer to grade, so this Task
only implements data access (no evaluate / eval_type): it is meant for training, not for scoring.
"""
from typing import Any
from tasks.common import Task, load_hub_dataset

class SmolTalk(Task):
    """ smol-smoltalk dataset. train is 460K rows, test is 24K rows. """

    def __init__(self, split: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        assert split in ["train", "test"], "SmolTalk split must be train|test"
        # [AI] Shuffle with a fixed seed so training sees a deterministic but non-sequential order.
        self.ds = load_hub_dataset("HuggingFaceTB/smol-smoltalk", split=split).shuffle(seed=42)
        # [AI] Cache the number of rows for num_examples().
        self.length = len(self.ds)

    def num_examples(self) -> int:
        return self.length

    def get_example(self, index: int) -> dict[str, Any]:
        """
        [AI] Each row already has the conversation format we need: row["messages"] = list of {"role",
        "content"} dicts.
        """
        row = self.ds[index]
        messages = row["messages"]
        # ---------------------------------------------------------------------
        """
        [AI] Validate the structure: optional leading "system" message, then strictly alternating
        user/assistant turns (starting with user), each with plain-string content. (When rendered, the
        tokenizer folds a system message into the first user message.) This catches malformed rows early,
        because the tokenizer's chat rendering assumes this alternation.
        """
        # sanity checking asserts here
        # TODO: we could remove these asserts later, for now just don't want any footguns
        # there is an optional system message at the beginning
        assert len(messages) >= 1
        first_message = messages[0]
        if first_message["role"] == "system":
            rest_messages = messages[1:] # optional system message is OK
        else:
            rest_messages = messages
        assert len(rest_messages) >= 2, "SmolTalk messages must have at least 2 messages"
        for i, message in enumerate(rest_messages):
            # user and assistant alternate as user,assistant,user,assistant,...
            expected_role = "user" if i % 2 == 0 else "assistant"
            assert message["role"] == expected_role, f"Message {i} has role {message['role']} but should be {expected_role}"
            assert isinstance(message["content"], str), "Content must be a string"
        # ---------------------------------------------------------------------
        # create and return the Conversation object (ok to emit the system message too)
        conversation = {
            "messages": messages,
        }
        return conversation
