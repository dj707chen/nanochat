# NOTE: comments tagged "[AI]" were added later to explain the code; untagged comments are the original ones.
"""
Test the sandboxed Python execution used by tool use / HumanEval.
Each test adversarially checks one property of the sandbox.

python -m pytest tests/test_execution.py -v
"""

# [AI] BACKGROUND: during evaluation (HumanEval) and tool use, the model writes Python code that we must run to
# [AI] see whether it is right. That code is untrusted: it can hang, eat memory, delete files, or read secrets.
# [AI] nanochat.execution.execute_code runs it in a throw-away subprocess with limits. Each test below plays the
# [AI] role of a "bad" or "tricky" program and checks the sandbox handles it. This is accident-proofing, not a
# [AI] real security boundary (see the module docstring in nanochat/execution.py).
import os
import time
import pytest
from nanochat.execution import execute_code


# [AI] Baseline: a normal program must work and return its printed output exactly. If this fails, every
# [AI] other (negative) test would be meaningless, since they all assert "something failed".
def test_happy_path():
    result = execute_code("print('hello world')")
    assert result.success
    assert result.stdout == "hello world\n"


# [AI] A crashing program (uncaught ZeroDivisionError) must not crash the caller: the child's traceback is
# [AI] captured and its last line is returned in result.error, with success=False. Evals depend on this to
# [AI] score the answer as wrong instead of aborting the whole run.
def test_exception_is_captured():
    result = execute_code("1/0")
    assert not result.success
    assert "ZeroDivisionError" in result.error


# [AI] Liveness: model code like `while True: pass` must be killed by the wall-clock timeout (subprocess.run
# [AI] kills the child), otherwise one bad sample would hang the whole evaluation forever. We also check that
# [AI] the parent returned reasonably soon after the 2s limit (5s bound leaves slack for process startup).
def test_timeout_kills_infinite_loop():
    start = time.time()
    result = execute_code("while True: pass", timeout=2.0)
    elapsed = time.time() - start
    assert result.timeout and not result.success
    assert elapsed < 5, f"process was not killed promptly ({elapsed:.1f}s)"


# [AI] Resource limit: the guard sets RLIMIT_AS/DATA/STACK to the byte limit, so allocating far more than
# [AI] that makes Python raise MemoryError in the child, which execute_code reports via memory_exceeded.
# [AI] Without this a runaway allocation could exhaust RAM on the machine running training. (The guard skips
# [AI] setting rlimits on macOS, so this behaviour is only enforced on Linux.)
def test_memory_limit():
    # 1GB allocation against the 256MB default limit
    result = execute_code("x = bytearray(1024 * 1024 * 1024)")
    assert not result.success
    assert result.memory_exceeded


# [AI] The guard replaces os.system / shutil.rmtree / subprocess.Popen / os.kill / os.fork (etc.) with None, so
# [AI] calling them raises TypeError ('NoneType' is not callable) -> success=False. Each parametrized snippet
# [AI] is one destructive capability: running shell commands, deleting a directory tree, spawning processes,
# [AI] killing PID 1, forking. This protects against *accidental* damage from generated code, e.g. an LLM
# [AI] "cleaning up" with rmtree. (Adversarial code can bypass it; that is explicitly out of scope.)
@pytest.mark.parametrize("evil", [
    "import os; os.system('echo pwned')",
    "import shutil; shutil.rmtree('/tmp')",
    "import subprocess; subprocess.Popen(['ls'])",
    "import os; os.kill(1, 9)",
    "import os; os.fork()",
])
def test_destructive_functions_disabled(evil):
    result = execute_code(evil)
    assert not result.success


# [AI] stdin is /dev/null, so input() hits EOF immediately and raises EOFError instead of blocking forever
# [AI] waiting for a human to type (which would otherwise look like a hang until timeout).
def test_stdin_disabled():
    result = execute_code("input()")
    assert not result.success


# [AI] Isolation: the child's working directory is a fresh temp dir. A relative-path write works inside the
# [AI] sandbox (it can read back what it wrote), but must not appear in the caller's cwd; the temp dir is
# [AI] deleted afterwards, so generated code can't leave files behind or litter the repository.
def test_writes_go_to_tempdir():
    result = execute_code("open('landmine.txt', 'w').write('x'); print(open('landmine.txt').read())")
    assert result.success and result.stdout == "x\n"
    assert not os.path.exists("landmine.txt"), "file leaked outside the sandbox tempdir"


# [AI] Secrets hygiene: the child gets an env containing only PATH, so API keys/tokens in the parent's
# [AI] environment (e.g. WANDB / HF tokens) are invisible to generated code. We plant a fake secret in
# [AI] os.environ and verify it is not visible in the child; try/finally restores the parent's environment so
# [AI] the test doesn't pollute other tests.
def test_environment_is_scrubbed():
    os.environ["FAKE_SECRET_KEY"] = "hunter2"
    try:
        result = execute_code("import os; print('FAKE_SECRET_KEY' in os.environ)")
        assert result.success and result.stdout.strip() == "False"
    finally:
        del os.environ["FAKE_SECRET_KEY"]


# [AI] Robustness of the plumbing: the user code is embedded into a wrapper program as a repr() literal. If
# [AI] quoting were done naively (string concatenation / .format), quotes, backslashes, newlines or {braces}
# [AI] in the code could break the wrapper with a SyntaxError or get misinterpreted. This code mixes all of
# [AI] them (the odd-looking backslashes are Python escaping for the test source itself) and must just run.
def test_tricky_string_content():
    # quotes, backslashes and braces must survive being embedded into the runner
    tricky = '''s = 'it\\'s "quoted" \\\\ {braces} \\n'; print(len(s))'''
    result = execute_code(tricky)
    assert result.success


# [AI] Namespace hygiene: the guard's own imports (faulthandler, builtins, os, ...) live in the wrapper's
# [AI] globals, but user code is exec'd in a brand-new globals dict, so none of the guard's names leak in.
# [AI] (dir() with no argument lists the names in the current scope; 'GUARD' is not among them.)
# [AI] This keeps behaviour identical to running the code standalone, which matters for correctness checks.
def test_fresh_globals():
    # user code must not see the guard prelude's imports
    result = execute_code("print('GUARD' in dir())")
    assert result.success and result.stdout.strip() == "False"
