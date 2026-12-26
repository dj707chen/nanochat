# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
The ARC dataset from Allen AI.
https://huggingface.co/datasets/allenai/ai2_arc
"""

"""
[AI] ARC (AI2 Reasoning Challenge): grade-school science multiple-choice questions. 'ARC-Easy' vs
'ARC-Challenge' is a difficulty split. It is a CATEGORICAL task: graded by comparing logits of the answer
letters, not by generating text. Chance level is ~25% (most questions have 4 options).
"""
from typing import Any
from tasks.common import Task, load_hub_dataset, render_mc

"""
[AI] Each example is converted to a conversation: user = formatted multiple-choice prompt, assistant = the
correct letter.
"""
class ARC(Task):

    def __init__(self, subset: str, split: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        assert subset in ["ARC-Easy", "ARC-Challenge"], "ARC subset must be ARC-Easy or ARC-Challenge"
        assert split in ["train", "validation", "test"], "ARC split must be train|validation|test"
        """
        [AI] Fixed-seed shuffle: the order is deterministic, so slices (start/stop) and --max-problems pick the
        same examples each time and are not biased by the original file order.
        """
        self.ds = load_hub_dataset("allenai/ai2_arc", subset, split=split).shuffle(seed=42)

    @property
    # [AI] Tells scripts/chat_eval.py to use the logit-based multiple-choice loop.
    def eval_type(self) -> str:
        return 'categorical'

    def num_examples(self) -> int:
        return len(self.ds)

    def get_example(self, index: int) -> dict[str, Any]:
        row = self.ds[index]
        question = row["question"] # the question text
        choices = row["choices"]["text"] # the text of each choice
        answer_string = row["answerKey"] # e.g. "A", "B", "C", "D"
        """
        [AI] The labels come from the data itself (usually "A".."D", but some ARC rows use other labels such as
        "1".."4"), so the number of choices can vary between questions.
        """
        letters = row["choices"]["label"] # e.g. ["A", "B", "C", "D"]
        assert answer_string in letters, f"ARC answer {answer_string} must be one of {letters}" # sanity check
        # create and return the Conversation object
        user_message = render_mc(question, letters, choices)
        messages = [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": answer_string}
        ]
        """
        [AI] Conversation dict: "messages" is the chat; "letters" is an extra key used by categorical
        evaluation to restrict the model's prediction to the valid answer tokens.
        """
        conversation = {
            "messages": messages,
            "letters": letters, # useful during evaluation, so we can narrow and clamp the assistant prediction to one of the letters
        }
        return conversation

    """
    [AI] Grading is a string comparison of the predicted letter with the reference letter (the last message's
    content).
    """
    def evaluate(self, conversation: dict[str, Any], assistant_response: str) -> bool:
        # the assert here is not strictly speaking needed, but currently the way we eval, we expect this to be true
        # I'm going to leave the assert here to prevent footguns, but possibly in the future can remove it.
        assert assistant_response in conversation['letters'], f"ARC answer {assistant_response} is expected to be one of {conversation['letters']}"
        assistant_message = conversation['messages'][-1]['content'] # e.g. "A"
        return assistant_response == assistant_message
