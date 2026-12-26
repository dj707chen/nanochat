"""
Evaluate the Chat model on HumanEval dataset.
Btw this dataset is a misnomer and has nothing to do with humans.
It is a coding benchmark.
"""

import re
from typing import Any, Literal

from nanochat.conversation import CodeConversation, Message
from nanochat.execution import execute_code
from tasks.common import Task, load_hub_dataset

def extract_imports(prompt: str) -> str:
    """Extract import statements from the beginning of a code block."""
    """[Codex] Recover leading dependency lines that a generated solution might omit. This scans
        only the prompt prefix and does not attempt to parse all legal Python import syntax."""
    imports: list[str] = []
    for line in prompt.split('\n'):
        stripped = line.strip()
        if stripped.startswith('import ') or stripped.startswith('from '):
            imports.append(stripped)
        elif stripped and not stripped.startswith('#'):
            # Stop at first non-import, non-comment line
            break
    return '\n'.join(imports)

def extract_program(completion: str) -> str:
    """
    Extract Python code from LLM completion.

    Handles various output formats:
    - Code wrapped in ```python ... ``` or ``` ... ``` blocks
    - Plain code without markdown blocks
    - Extra text before/after code blocks

    Returns the first code block if found, otherwise returns the whole completion.
    """
    # Try to find markdown code blocks (```python or just ```)
    # Match ```python\n...\n``` or ```\n...\n```
    """[Codex] DOTALL lets one match span the body of a function.
        findall collects all matching blocks even though this evaluator uses only the first one."""
    pattern = r'```(?:python)?\s*\n(.*?)\n```'
    matches = re.findall(pattern, completion, re.DOTALL)

    if matches:
        # Return the first code block found
        return matches[0].strip()

    # No code blocks found, return the whole completion
    return completion.strip()

class HumanEval(Task[CodeConversation]):

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # note: this dataset has no named subsets, its parquet config on the hub is "openai_humaneval"
        self.ds = load_hub_dataset("openai/openai_humaneval", subset="openai_humaneval", split="test").shuffle(seed=42)

    @property
    def eval_type(self) -> Literal["generative"]:
        return 'generative'

    def num_examples(self) -> int:
        return len(self.ds)

    def get_example(self, index: int) -> CodeConversation:
        """ Get a single problem from the dataset. """
        """[Codex] Keep the specification, reference implementation and grading code separate.
            The generator needs the user turn, while the tests and expected function name stay
            with the evaluator."""
        row = self.ds[index]
        prompt: str = row['prompt'] # prompts in HumanEval are the beginning of the program
        solution: str = row['canonical_solution'] # the correct continuation of the program
        entry_point: str = row['entry_point'] # the function to check
        test: str = row['test'] # the test cases
        complete_solution = f"{prompt}\n{solution}"
        messages: list[Message] = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": complete_solution},
        ]
        conversation: CodeConversation = {
            "messages": messages,
            "entry_point": entry_point, # needed during evaluation
            "test": test, # needed during evaluation
        }
        return conversation

    def evaluate(self, conversation: CodeConversation, completion: str) -> bool:
        """ Given (conversation, completion), return boolean success of the completion. """
        # the prompt will contain the imports and the function signature
        prompt = conversation['messages'][0]['content']
        assert isinstance(prompt, str)
        imports = extract_imports(prompt)
        # the completion will usually contain the whole function
        # but not always with the needed imports, so we manually append them
        completion_code = extract_program(completion)
        """[Codex] Assemble the candidate and the benchmark's check function into one program.
            Calling check on the named function tests behavior, so different correct
            implementations can pass."""
        program = (
            imports
            + "\n\n"
            + completion_code
            + "\n\n"
            + conversation['test']
            + "\n"
            + f"check({conversation['entry_point']})"
        )
        """[Codex] Each grading call starts a separate process and can wait up to its timeout.
            The execution guards are limited. Run untrusted model output only in an isolated
            environment."""
        result = execute_code(program)
        success = result.success
        return success
