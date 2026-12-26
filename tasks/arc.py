"""
The ARC dataset from Allen AI.
https://huggingface.co/datasets/allenai/ai2_arc
"""

from typing import Any, Literal

from nanochat.conversation import ChoiceConversation, Message

from tasks.common import Task, load_hub_dataset, render_mc

class ARC(Task[ChoiceConversation]):

    def __init__(self, subset: str, split: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        """[Codex] Reject invalid names before any network request. Shuffle the rows reproducibly so
            evaluating a short slice covers the same questions each time."""
        assert subset in ["ARC-Easy", "ARC-Challenge"], "ARC subset must be ARC-Easy or ARC-Challenge"
        assert split in ["train", "validation", "test"], "ARC split must be train|validation|test"
        self.ds = load_hub_dataset("allenai/ai2_arc", subset, split=split).shuffle(seed=42)

    @property
    def eval_type(self) -> Literal["categorical"]:
        return 'categorical'

    def num_examples(self) -> int:
        return len(self.ds)

    def get_example(self, index: int) -> ChoiceConversation:
        """[Codex] ARC stores its labels alongside the choices.
            Keep their original order so each string still names the right answer, even if the
            row uses digits in place of A, B, C, D."""
        row = self.ds[index]
        question: str = row["question"] # the question text
        choices: list[str] = row["choices"]["text"] # the text of each choice
        answer_string: str = row["answerKey"] # e.g. "A", "B", "C", "D"
        letters: list[str] = row["choices"]["label"] # e.g. ["A", "B", "C", "D"]
        assert answer_string in letters, f"ARC answer {answer_string} must be one of {letters}" # sanity check
        # create and return the Conversation object
        """[Codex] Put the reference answer in a separate turn.
            Training can learn to emit it, while evaluation can remove that turn and compare the
            next-token scores for just the permitted labels."""
        user_message = render_mc(question, letters, choices)
        messages: list[Message] = [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": answer_string}
        ]
        conversation: ChoiceConversation = {
            "messages": messages,
            "letters": letters, # useful during evaluation, so we can narrow and clamp the assistant prediction to one of the letters
        }
        return conversation

    def evaluate(self, conversation: ChoiceConversation, assistant_response: str) -> bool:
        # the assert here is not strictly speaking needed, but currently the way we eval, we expect this to be true
        # I'm going to leave the assert here to prevent footguns, but possibly in the future can remove it.
        """[Codex] The caller has already chosen one valid option.
            Exact string equality scores it without generating or parsing an explanation."""
        assert assistant_response in conversation['letters'], f"ARC answer {assistant_response} is expected to be one of {conversation['letters']}"
        assistant_message = conversation['messages'][-1]['content'] # e.g. "A"
        return assistant_response == assistant_message
