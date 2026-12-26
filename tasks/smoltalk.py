"""
SmolTalk by HuggingFace. Good "general" conversational dataset.
https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk
We use the "smol" version, which is more appropriate for smaller models.
"""

from typing import Any

from nanochat.conversation import Conversation, Message

from tasks.common import Task, load_hub_dataset

class SmolTalk(Task[Conversation]):
    """ smol-smoltalk dataset. train is 460K rows, test is 24K rows. """

    def __init__(self, split: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        assert split in ["train", "test"], "SmolTalk split must be train|test"
        """[Codex] Load and shuffle once per task instance. Keeping the row count lets the task
            mixture compute its sampling weights without rendering any conversations."""
        self.ds = load_hub_dataset("HuggingFaceTB/smol-smoltalk", split=split).shuffle(seed=42)
        self.length = len(self.ds)

    def num_examples(self) -> int:
        return self.length

    def get_example(self, index: int) -> Conversation:
        row = self.ds[index]
        messages: list[Message] = row["messages"]
        # ---------------------------------------------------------------------
        # sanity checking asserts here
        # TODO: we could remove these asserts later, for now just don't want any footguns
        # there is an optional system message at the beginning
        """[Codex] Allow an initial instruction before checking alternating turns. The slice copies
            references to the remaining messages and keeps the original conversation intact."""
        assert len(messages) >= 1
        first_message = messages[0]
        if first_message["role"] == "system":
            rest_messages = messages[1:] # optional system message is OK
        else:
            rest_messages = messages
        assert len(rest_messages) >= 2, "SmolTalk messages must have at least 2 messages"
        """[Codex] This linear scan catches malformed roles before tokenization.
            Role order determines which positions become assistant targets and which supply
            context only."""
        for i, message in enumerate(rest_messages):
            # user and assistant alternate as user,assistant,user,assistant,...
            expected_role = "user" if i % 2 == 0 else "assistant"
            assert message["role"] == expected_role, f"Message {i} has role {message['role']} but should be {expected_role}"
            assert isinstance(message["content"], str), "Content must be a string"
        # ---------------------------------------------------------------------
        # create and return the Conversation object (ok to emit the system message too)
        """[Codex] Return the original turns, including any system instruction.
            No formatted prompt string or token array is allocated here."""
        conversation: Conversation = {
            "messages": messages,
        }
        return conversation
