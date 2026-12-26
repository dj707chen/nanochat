# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
GSM8K evaluation.
https://huggingface.co/datasets/openai/gsm8k

Example problem instance:

Question:
Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?
Answer:
Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.
Working 50 minutes, she earned 0.2 x 50 = $<<0.2*50=10>>10.
#### 10

Notice that GSM8K uses tool calls inside << >> tags.
"""

"""
[AI] GSM8K = grade-school math word problems with multi-step solutions. It is a GENERATIVE task: the model
writes a solution and we only grade the final number after "####". The reference solutions embed
calculator calls as <<expression=result>>; we convert them into structured "python" / "python_output"
message parts, which the tokenizer renders with special tokens (<|python_start|> expr <|python_end|>
<|output_start|> result <|output_end|>). At inference the Engine watches for <|python_end|>, evaluates the
expression with a safe calculator, and injects the result tokens back into the model's context (tool use).
"""
import re
from typing import Any
from tasks.common import Task, load_hub_dataset


"""
[AI] Matches the final-answer line "#### 72": captures an optional minus sign followed by digits, dots or
commas.
"""
GSM_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
"""
[AI] Returns the answer as a normalized string (thousands separators removed), or None if no "#### <number>"
exists (then the response can never match a reference answer, so it counts as wrong).
"""
def extract_answer(completion: str) -> str | None:
    """
    Extract the numerical answer after #### marker.
    Follows official code for normalization:
    https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/dataset.py#L28
    """
    # [AI] search finds the first "#### <number>" anywhere in the text.
    match = GSM_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return match_str
    return None


# [AI] Subsets: "main" (original solutions) or "socratic" (solutions phrased as guiding sub-questions).
class GSM8K(Task):

    def __init__(self, subset: str, split: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        assert subset in ["main", "socratic"], "GSM8K subset must be main|socratic"
        assert split in ["train", "test"], "GSM8K split must be train|test"
        # [AI] Fixed-seed shuffle for a deterministic order.
        self.ds = load_hub_dataset("openai/gsm8k", subset, split=split).shuffle(seed=42)

    @property
    def eval_type(self) -> str:
        return 'generative'

    def num_examples(self) -> int:
        return len(self.ds)

    def get_example(self, index: int) -> dict[str, Any]:
        """ Get a single problem from the dataset. """
        row = self.ds[index]
        question = row['question'] # string of the question prompt
        answer = row['answer'] # string of the full solution and the answer after #### marker
        # Create and return the Conversation object
        # This is tricky because GSM8K uses tool calls, which we need to parse here.
        """
        [AI] Build the assistant message as a LIST OF PARTS instead of one string, so tool calls stay separate
        from text.
        """
        assistant_message_parts: list[dict[str, str]] = []
        """
        [AI] The capturing group (...) makes re.split KEEP the <<...>> segments in the result: e.g. "a
        <<1+2=3>> b" -> ["a ", "<<1+2=3>>", " b"]. Then each piece is either a tool call or plain text.
        """
        parts = re.split(r'(<<[^>]+>>)', answer)
        for part in parts:
            if part.startswith('<<') and part.endswith('>>'):
                # This is a calculator tool call
                # [AI] For "<<12/60=0.2>>" this is "12/60=0.2".
                inner = part[2:-2]  # Remove << >>
                # Split on = to get expression and result
                """
                [AI] rsplit('=', 1) splits at the LAST "=" so that expression and result are separated even if
                the expression contains "=" itself; the result is what the calculator is expected to
                output.
                """
                if '=' in inner:
                    expr, result = inner.rsplit('=', 1)
                else:
                    expr, result = inner, ""
                # Add the tool call as a part
                """
                [AI] Part type "python": the expression the model should write between <|python_start|> and
                <|python_end|>.
                """
                assistant_message_parts.append({"type": "python", "text": expr})
                # Add the result as a part
                """
                [AI] Part type "python_output": the calculator's answer, which at inference time is injected by
                the Engine rather than sampled from the model (in training the tokenizer masks it out of
                the loss, as the model cannot predict it by itself).
                """
                assistant_message_parts.append({"type": "python_output", "text": result})
            else:
                # Regular text in between tool calls
                # [AI] Plain reasoning text (it also contains the final "#### <answer>" line in the last part).
                assistant_message_parts.append({"type": "text", "text": part})
        # Now put it all together
        # [AI] The user content is a simple string; the assistant content is the list of parts built above.
        messages = [
            {"role": "user", "content": question}, # note: simple string
            {"role": "assistant", "content": assistant_message_parts}, # note: list of parts (as dicts)
        ]
        conversation = {
            "messages": messages,
        }
        return conversation

    """
    [AI] Grading for GENERATIVE evaluation: exact match on the extracted final number (string comparison, so
    "10" and "10.0" would differ). Returns 1 if correct else 0.
    """
    def evaluate(self, conversation: dict[str, Any], assistant_response: str) -> int:
        """
        Given (conversation, completion), return evaluation outcome (0 = wrong, 1 = correct)
        Note that:
        - the conversation has both user AND assistant message (containing the ground truth answer)
        - the assistant_response is usually the alternative assistant message achieved via sampling

        TODO: Technically, assistant_response should be a Message (either a string or a list of parts)
              We can handle this later possibly. For now just assume string.
        """
        assert isinstance(assistant_response, str), "Assuming simple string response for now"
        # First extract the ground truth answer
        assistant_message = conversation['messages'][-1]
        assert assistant_message['role'] == "assistant", "Last message must be from the Assistant"
        assert isinstance(assistant_message['content'], list), "This is expected to be a list of parts"
        # [AI] The last part is a text part that ends with "#### <answer>", the ground-truth final answer.
        last_text_part = assistant_message['content'][-1]['text'] # this contains the final answer in GSM8K
        # Extract both the ground truth answer and the predicted answer
        """
        [AI] Compare ONLY the final numbers; the intermediate reasoning of the model may differ from the
        reference.
        """
        ref_num = extract_answer(last_text_part)
        pred_num = extract_answer(assistant_response)
        # Compare and return the success as int
        is_correct = int(pred_num == ref_num)
        return is_correct

    """
    [AI] RL (reinforcement learning) needs a scalar reward per sampled completion: here 1.0 if the final answer
    is right, else 0.0 (a sparse, verifiable reward).
    """
    def reward(self, conversation: dict[str, Any], assistant_response: str) -> float:
        """
        Used during RL. To keep things simple, just re-use the evaluation above.
        Later this could be made more complex (e.g. format matching etc.)
        """
        is_correct = self.evaluate(conversation, assistant_response)
        is_correct_float = float(is_correct)
        return is_correct_float
