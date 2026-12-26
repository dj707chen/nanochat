# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Evaluate the Chat model on HumanEval dataset.
Btw this dataset is a misnomer and has nothing to do with humans.
It is a coding benchmark.
"""

"""
[AI] HumanEval: 164 hand-written Python programming problems. Each gives a function signature + docstring (the
"prompt"); the model must write the function body. A GENERATIVE task graded by EXECUTION: we run the
model's code together with the problem's unit tests in a subprocess and count the problem as solved if all
tests pass ("functional correctness", the basis of the pass@k metric: k samples per problem, solved if any
passes).
"""
import re
from typing import Any
from nanochat.execution import execute_code
from tasks.common import Task, load_hub_dataset

"""
[AI] The model's code may omit imports that the original prompt had at the top, so we copy them from the
prompt.
"""
def extract_imports(prompt: str) -> str:
    """Extract import statements from the beginning of a code block."""
    imports = []
    for line in prompt.split('\n'):
        stripped = line.strip()
        if stripped.startswith('import ') or stripped.startswith('from '):
            imports.append(stripped)
        # [AI] The first line that is neither blank, import, nor comment ends the import header (e.g. a `def`).
        elif stripped and not stripped.startswith('#'):
            # Stop at first non-import, non-comment line
            break
    return '\n'.join(imports)

# [AI] LLMs often answer in markdown. Pull the code out of the first fenced block if present.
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
    """
    [AI] Non-greedy (.*?) with re.DOTALL ('.' also matches newlines) captures the code between the opening
    fence (with an optional "python" tag) and the next closing fence.
    """
    pattern = r'```(?:python)?\s*\n(.*?)\n```'
    matches = re.findall(pattern, completion, re.DOTALL)

    if matches:
        # Return the first code block found
        return matches[0].strip()

    # No code blocks found, return the whole completion
    return completion.strip()

# [AI] This dataset has a single "test" split of 164 problems.
class HumanEval(Task):

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # note: this dataset has no named subsets, its parquet config on the hub is "openai_humaneval"
        # [AI] Fixed-seed shuffle for a deterministic order.
        self.ds = load_hub_dataset("openai/openai_humaneval", subset="openai_humaneval", split="test").shuffle(seed=42)

    @property
    def eval_type(self) -> str:
        return 'generative'

    def num_examples(self) -> int:
        return len(self.ds)

    def get_example(self, index: int) -> dict[str, Any]:
        """ Get a single problem from the dataset. """
        row = self.ds[index]
        prompt = row['prompt'] # prompts in HumanEval are the beginning of the program
        solution = row['canonical_solution'] # the correct continuation of the program
        entry_point = row['entry_point'] # the function to check
        test = row['test'] # the test cases
        """
        [AI] The reference answer: the prompt (signature + docstring) followed by the canonical body, i.e. a
        full function.
        """
        complete_solution = f"{prompt}\n{solution}"
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": complete_solution},
        ]
        """
        [AI] Extra keys needed at grading time: the function name to test and the test code (defines
        check(candidate)).
        """
        conversation = {
            "messages": messages,
            "entry_point": entry_point, # needed during evaluation
            "test": test, # needed during evaluation
        }
        return conversation

    """
    [AI] Build one runnable Python program: imports from the prompt + the model's function + the unit tests + a
    call that runs the tests against the function. If an assertion fails or the code crashes, the run
    fails.
    """
    def evaluate(self, conversation: dict[str, Any], completion: str) -> bool:
        """ Given (conversation, completion), return boolean success of the completion. """
        # the prompt will contain the imports and the function signature
        imports = extract_imports(conversation['messages'][0]['content'])
        # the completion will usually contain the whole function
        # but not always with the needed imports, so we manually append them
        completion_code = extract_program(completion)
        """
        [AI] The pieces are concatenated into one source string; the "test" field defines `check(candidate)`
        with asserts, so appending check(<entry_point>) runs those asserts against the model's function.
        """
        program = (
            imports
            + "\n\n"
            + completion_code
            + "\n\n"
            + conversation['test']
            + "\n"
            + f"check({conversation['entry_point']})"
        )
        """
        [AI] nanochat.execution.execute_code runs the program in a separate, restricted subprocess with a
        timeout and memory limit (protects against infinite loops and accidental destructive calls; it is
        NOT a security sandbox against malicious code). The result says whether it exited successfully.
        """
        result = execute_code(program)
        success = result.success
        return success
