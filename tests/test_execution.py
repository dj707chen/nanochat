"""
Test the sandboxed Python execution used by tool use / HumanEval.
Each test adversarially checks one property of the sandbox.

python -m pytest tests/test_execution.py -v
"""

import os
import time
import pytest
from nanochat.execution import execute_code


def test_happy_path() -> None:
    """[Codex] Each call pays for interpreter startup. The simplest successful program checks that
        output, including its trailing newline, crosses the process boundary intact."""
    result = execute_code("print('hello world')")
    assert result.success
    assert result.stdout == "hello world\n"


def test_exception_is_captured() -> None:
    """[Codex] A failing child should report the Python exception as data so the parent can continue
        scoring other candidates."""
    result = execute_code("1/0")
    assert not result.success
    assert result.error is not None
    assert "ZeroDivisionError" in result.error


def test_timeout_kills_infinite_loop() -> None:
    """[Codex] The loop cannot finish on its own. Allow some extra wall time for process startup and
        cleanup while still detecting a timeout that returns too late."""
    start = time.time()
    result = execute_code("while True: pass", timeout=2.0)
    elapsed = time.time() - start
    assert result.timeout and not result.success
    assert elapsed < 5, f"process was not killed promptly ({elapsed:.1f}s)"


def test_memory_limit() -> None:
    """[Codex] The child requests 1 GiB against a 256 MiB limit.
        The guard skips resource limits on macOS, where this test can allocate the full amount
        and its expected failure is not enforced."""
    result = execute_code("x = bytearray(1024 * 1024 * 1024)")
    assert not result.success
    assert result.memory_exceeded


"""[Codex] Each case starts a separate child and expects a particular operation to fail.
    These probes cover a small set of functions and cannot establish that arbitrary code is safe."""
@pytest.mark.parametrize("evil", [
    "import os; os.system('echo pwned')",
    "import shutil; shutil.rmtree('/tmp')",
    "import subprocess; subprocess.Popen(['ls'])",
    "import os; os.kill(1, 9)",
    "import os; os.fork()",
])
def test_destructive_functions_disabled(evil: str) -> None:
    result = execute_code(evil)
    assert not result.success


def test_stdin_disabled() -> None:
    """[Codex] A blocking read would waste the whole execution budget.
        Check that a program asking for interactive input cannot complete normally."""
    result = execute_code("input()")
    assert not result.success


def test_writes_go_to_tempdir() -> None:
    """[Codex] The child should see its own relative write, while the parent working directory stays
        clean. This checks the temporary working directory used for each run."""
    result = execute_code("open('landmine.txt', 'w').write('x'); print(open('landmine.txt').read())")
    assert result.success and result.stdout == "x\n"
    assert not os.path.exists("landmine.txt"), "file leaked outside the sandbox tempdir"


def test_environment_is_scrubbed() -> None:
    """[Codex] Add a recognizable dummy variable only for this test. The finally block restores the
        parent environment even if the assertion about the child fails."""
    os.environ["FAKE_SECRET_KEY"] = "hunter2"
    try:
        result = execute_code("import os; print('FAKE_SECRET_KEY' in os.environ)")
        assert result.success and result.stdout.strip() == "False"
    finally:
        del os.environ["FAKE_SECRET_KEY"]


def test_tricky_string_content() -> None:
    # quotes, backslashes and braces must survive being embedded into the runner
    tricky = '''s = 'it\\'s "quoted" \\\\ {braces} \\n'; print(len(s))'''
    """[Codex] Exercise the code transport with embedded delimiters. The child should parse the
        original string even after the runner wraps it in a second Python program."""
    result = execute_code(tricky)
    assert result.success


def test_fresh_globals() -> None:
    # user code must not see the guard prelude's imports
    """[Codex] Check whether the candidate sees the runner's GUARD name. This checks one name in its
        namespace, without trying to enumerate every object the child can reach."""
    result = execute_code("print('GUARD' in dir())")
    assert result.success and result.stdout.strip() == "False"
