"""
The MMLU dataset.
https://huggingface.co/datasets/cais/mmlu
"""

from typing import Any, Literal

from nanochat.conversation import ChoiceConversation, Message

from tasks.common import Task, load_hub_dataset, render_mc

class MMLUConversation(ChoiceConversation):
    subject: str


class MMLU(Task[ChoiceConversation]):

    letters = ('A', 'B', 'C', 'D')
    groups = ('abstract_algebra', 'anatomy', 'astronomy', 'business_ethics', 'clinical_knowledge', 'college_biology', 'college_chemistry', 'college_computer_science', 'college_mathematics', 'college_medicine', 'college_physics', 'computer_security', 'conceptual_physics', 'econometrics', 'electrical_engineering', 'elementary_mathematics', 'formal_logic', 'global_facts', 'high_school_biology', 'high_school_chemistry', 'high_school_computer_science', 'high_school_european_history', 'high_school_geography', 'high_school_government_and_politics', 'high_school_macroeconomics', 'high_school_mathematics', 'high_school_microeconomics', 'high_school_physics', 'high_school_psychology', 'high_school_statistics', 'high_school_us_history', 'high_school_world_history', 'human_aging', 'human_sexuality', 'international_law', 'jurisprudence', 'logical_fallacies', 'machine_learning', 'management', 'marketing', 'medical_genetics', 'miscellaneous', 'moral_disputes', 'moral_scenarios', 'nutrition', 'philosophy', 'prehistory', 'professional_accounting', 'professional_law', 'professional_medicine', 'professional_psychology', 'public_relations', 'security_studies', 'sociology', 'us_foreign_policy', 'virology', 'world_religions')

    def __init__(self, subset: str, split: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        assert subset in ["all"], f"subset {subset} must be all"
        assert split in ["auxiliary_train", "validation", "dev", "test"], f"split {split} must be auxiliary_train|validation|dev|test"
        self.subset = subset
        self.split = split
        """[Codex] Load the combined subjects and shuffle before slicing. The fixed seed makes small
            runs comparable, though a short slice need not represent every subject equally."""
        self.ds = load_hub_dataset("cais/mmlu", subset, split=split).shuffle(seed=42)

    @property
    def eval_type(self) -> Literal["categorical"]:
        return 'categorical'

    def num_examples(self) -> int:
        return len(self.ds)

    def get_example(self, index: int) -> MMLUConversation:
        """[Codex] Convert a numeric class index into the text the model should predict.
            For instance, index 2 selects C, so the tokenizer sees the same letter in the prompt
            and the answer."""
        row = self.ds[index]
        question: str = row["question"] # the question text
        choices: list[str] = row["choices"] # the text of each choice
        answer: int = row["answer"] # index of the answer, e.g. 0,1,2,3 (for A,B,C,D)
        subject: str = row["subject"] # e.g. "college_biology", "college_chemistry", etc.
        assert len(choices) == 4, "MMLU should have 4 choices"
        # create and return the Conversation object
        user_message = render_mc(question, self.letters, choices)
        assistant_message = self.letters[answer]
        messages: list[Message] = [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_message}
        ]
        """[Codex] Keep the subject and allowed answers as metadata. This permits grouping scores
            and restricting the prediction without spending context tokens on these fields."""
        conversation: MMLUConversation = {
            "messages": messages,
            "subject": subject, # might be useful later for grouping metrics by subject
            "letters": self.letters, # useful during evaluation, so we can narrow and clamp the assistant prediction to one of the letters
        }
        return conversation

    def evaluate(self, conversation: ChoiceConversation, assistant_response: str) -> bool:
        # the assert here is not strictly speaking needed, but currently the way we eval, we expect this to be true
        # I'm going to leave the assert here to prevent footguns, but possibly in the future can remove it.
        """[Codex] The categorical evaluator can choose among four token scores in a single forward
            pass. Once that choice has been decoded, grading only needs a label comparison."""
        assert assistant_response in self.letters, f"MMLU answer {assistant_response} is expected to be one of {self.letters}"
        assistant_message = conversation['messages'][-1]['content'] # e.g. "A"
        return assistant_response == assistant_message
