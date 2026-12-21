# NOTE: comments tagged "[AI]" were added later to explain the code; untagged comments are the original ones.
"""
Sandboxed execution utilities for running Python code that comes out of an LLM.
Inspired by the OpenAI HumanEval code:
https://github.com/openai/human-eval/blob/master/human_eval/execution.py

The code runs in a fresh Python subprocess. What is covered:
- Each execution runs in its own process (killed hard by the parent on timeout)
- A fresh interpreter: no access to the parent process memory, and a scrubbed environment
- Memory limits are enforced via rlimits (256MB by default)
- stdout and stderr are captured, stdin is disabled
- Code runs in a temporary directory that is deleted afterwards
- Destructive functions are disabled (examples: os.system, os.kill, shutil.rmtree, subprocess.Popen)

What is not covered:
- Not a true security sandbox
- Network access is not blocked (e.g. sockets could be opened)
- Python's dynamic features (e.g. ctypes) could bypass restrictions
- No kernel-level isolation (no seccomp, no containers, no virtualization)

Overall this sandbox is good for evaluation of generated code and protects against
accidental destructive behavior, but it is not safe against malicious adversarial code.
"""

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional

# -----------------------------------------------------------------------------
# [AI] INTENT: LLM-written code (e.g. HumanEval-style coding evals or RL rewards) can't be trusted: it may loop
# [AI] forever, eat all memory, or delete files. We therefore never exec() it inside the main training/eval process;
# [AI] instead we run it in a separate, short-lived Python process with limits, and report what happened.

# [AI] @dataclass auto-generates __init__/__repr__ from the annotated fields below; this is just a plain record.
@dataclass
class ExecutionResult:
    """Result of executing Python code in a sandbox."""
    success: bool
    stdout: str
    stderr: str
    error: Optional[str] = None
    timeout: bool = False
    memory_exceeded: bool = False


# The guard runs in the subprocess before the untrusted code. It applies the
# resource limits and disables destructive functions to protect against
# accidents (a fork bomb, deleting files, killing other processes, ...).
# It is trivially bypassable by adversarial code, see docstring above.
#[AI] 
# [AI] HOW it is used: GUARD is a *template string* of Python source (raw string, so backslashes stay literal).
# [AI] execute_code() fills in the memory limit with str.format() and prepends it to the untrusted code, so the
# [AI] guard executes first, inside the child process. (Comments cannot go inside the string itself, so the
# [AI] explanation of each step is here:)
# [AI]   - RLIMIT_AS / RLIMIT_DATA / RLIMIT_STACK: OS-level (Unix `setrlimit`) caps on virtual address space, data
# [AI]     segment and stack; exceeding them makes allocations fail with MemoryError. Skipped on macOS, where
# [AI]     these calls are unreliable.
# [AI]   - faulthandler.disable(): turn off the crash-traceback dumper so a crash can't spew output.
# [AI]   - builtins.exit/quit/help = None: stop the code from exiting the interpreter early / opening interactive help.
# [AI]   - OMP_NUM_THREADS=1: keep numeric libraries (OpenMP) from spawning many threads.
# [AI]   - os.* / shutil.* / subprocess.Popen set to None: "monkey-patching" so that calling them raises TypeError
# [AI]     instead of deleting files, forking, killing processes, changing directory, etc.
# [AI]   - sys.modules[name] = None: makes `import name` raise ImportError for those modules (this also hides
# [AI]     `resource`, so the code can't raise its own limits through that module).
# [AI] Note the template contains `{maximum_memory_bytes}` as a format placeholder (hence any other literal
# [AI] braces in it would need doubling).
GUARD = r"""
import faulthandler, builtins, os, shutil, subprocess, sys
maximum_memory_bytes = {maximum_memory_bytes}
if maximum_memory_bytes is not None and sys.platform != "darwin":
    # (the resource limit calls seem to fail on macOS, skip them there)
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (maximum_memory_bytes, maximum_memory_bytes))
    resource.setrlimit(resource.RLIMIT_DATA, (maximum_memory_bytes, maximum_memory_bytes))
    resource.setrlimit(resource.RLIMIT_STACK, (maximum_memory_bytes, maximum_memory_bytes))
faulthandler.disable()
builtins.exit = None
builtins.quit = None
builtins.help = None
os.environ["OMP_NUM_THREADS"] = "1"
for name in ("kill", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir",
             "setuid", "fork", "forkpty", "killpg", "rename", "renames", "truncate",
             "replace", "unlink", "fchmod", "fchown", "chmod", "chown", "chroot",
             "lchflags", "lchmod", "lchown", "getcwd", "chdir"):
    setattr(os, name, None)
for name in ("rmtree", "move", "chown"):
    setattr(shutil, name, None)
subprocess.Popen = None
for name in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
    sys.modules[name] = None
"""


# [AI] Main entry point: run `code` (a string of Python source) in a child process and return an ExecutionResult
# [AI] instead of raising, so callers (evals / RL reward functions) can treat every outcome as plain data.
def execute_code(
    code: str,
    timeout: float = 5.0, # 5 seconds default
    maximum_memory_bytes: Optional[int] = 256 * 1024 * 1024, # 256MB default
) -> ExecutionResult:
    """
    Execute Python code in a sandboxed environment.

    Args:
        code: Python code to execute as a string
        timeout: Maximum execution time in seconds (default: 5.0)
        maximum_memory_bytes: Memory limit in bytes (default: 256MB, None to disable)

    Returns:
        ExecutionResult with success status, stdout/stderr, and error information

    Example:
        >>> result = execute_code("print('hello world')")
        >>> result.success
        True
        >>> result.stdout
        'hello world\\n'
    """
    # the guard runs first, then the untrusted code (with fresh globals, as a repr'd literal)
    # [AI] `{code!r}` embeds the code as a Python string literal (repr escapes quotes/newlines), so arbitrary code
    # [AI] text can't break out of the wrapper line. The code is exec'd with a fresh globals dict whose __name__ is
    # [AI] "__main__", so `if __name__ == "__main__":` blocks (common in solutions/tests) run as expected.
    # [AI] `{{` / `}}` are f-string escapes for literal braces.
    guard = GUARD.format(maximum_memory_bytes=maximum_memory_bytes)
    program = guard + f"\nexec(compile({code!r}, '<llm>', 'exec'), {{'__name__': '__main__'}})\n"

    # [AI] TemporaryDirectory is deleted (with any files the code created) when the `with` block exits.
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            # [AI] Run a brand-new interpreter (sys.executable = same Python as the parent) on `program` via -c.
            # [AI] A separate OS process means a crash, infinite loop or memory blowup can't take down the parent.
            process = subprocess.run(
                [sys.executable, "-c", program],
                cwd=tmpdir, # writes land in the tempdir, deleted afterwards
                env={"PATH": "/usr/bin:/bin"}, # scrub the environment
                stdin=subprocess.DEVNULL,
                capture_output=True, # [AI] collect stdout/stderr into process.stdout / process.stderr
                text=True, # [AI] decode bytes to str
                timeout=timeout, # [AI] wall-clock limit in seconds; infinite loops raise TimeoutExpired below
            )
        except subprocess.TimeoutExpired:
            # subprocess.run kills the child process on timeout
            return ExecutionResult(
                success=False,
                stdout="",
                stderr="",
                error="Execution timed out (process killed)",
                timeout=True,
            )

    # [AI] exit code 0 means the program ran to completion without an uncaught exception
    success = process.returncode == 0
    stderr = process.stderr
    # the last line of the traceback identifies the exception, e.g. "TypeError: ..."
    error = None if success else (stderr.strip().splitlines() or ["Execution failed"])[-1]
    # [AI] heuristic: a blown RLIMIT shows up as a MemoryError traceback in the child's stderr
    memory_exceeded = "MemoryError" in stderr
    result = ExecutionResult(
        success=success,
        stdout=process.stdout,
        stderr=stderr,
        error=error,
        memory_exceeded=memory_exceeded,
    )
    return result
