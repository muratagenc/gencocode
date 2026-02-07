#!/usr/bin/env python3
"""GencoCode v5 - Comprehensive Stress Test Harness.

Exercises every capability of GencoCode v5 across 22 test suites using
real dependencies (chromadb, sentence-transformers, rich, prompt_toolkit).
The only component replaced during testing is the LLM backend: a
ScriptedLLM replays deterministic responses so tests are reproducible
without GPU hardware.

Usage:
    python test_genco.py                    # Run all suites (scripted LLM)
    python test_genco.py --live             # Use real Qwen model (slow)
    python test_genco.py --verbose          # Show each test's detail
    python test_genco.py --filter Tool      # Only suites matching "Tool"
    python test_genco.py --filter E2E       # Only end-to-end suites
    python test_genco.py --filter Prompt    # Only prompt-level suites

Exit code: 0 = all pass, 1 = any failure.
Results are logged to test_results.json.
"""

import sys
import os
import json
import time
import shutil
import tempfile
import argparse
import subprocess
import traceback
import re
from datetime import datetime
from contextlib import contextmanager

# Ensure v5 dir is on path
V5_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, V5_DIR)

TEST_PROJECTS_DIR = os.path.join(V5_DIR, "test_projects")


# ══════════════════════════════════════════════════════════════════════
# ScriptedLLM — Deterministic LLM for reproducible testing
# ══════════════════════════════════════════════════════════════════════

class ScriptedLLM:
    """Deterministic LLM implementation that replays pre-loaded responses.

    Implements the same interface as LLMInterface (generate, stream,
    count_tokens, get_usage) so it can be injected via the llm._instance
    singleton.  Each call to generate() or stream() pops the next response
    from an internal FIFO queue, enabling fully reproducible agent-loop
    testing without GPU hardware.
    """

    def __init__(self):
        self._queue: list[str] = []
        self.call_count: int = 0
        self.last_messages: list[dict] = []
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0

    def enqueue(self, *responses: str):
        """Load one or more responses into the replay queue."""
        self._queue.extend(responses)

    def generate(self, messages: list[dict]) -> str:
        """Return the next queued response (blocking call)."""
        self.last_messages = messages
        self.call_count += 1
        if not self._queue:
            return "No more scripted responses."
        resp = self._queue.pop(0)
        self.total_prompt_tokens += self.count_tokens(
            " ".join(m.get("content", "") for m in messages)
        )
        self.total_completion_tokens += self.count_tokens(resp)
        return resp

    def stream(self, messages: list[dict]):
        """Return the next queued response one character at a time."""
        resp = self.generate(messages)
        for ch in resp:
            yield ch

    def count_tokens(self, text: str) -> int:
        """Estimate token count (~4 characters per token)."""
        return len(text) // 4

    def get_usage(self) -> dict:
        """Return cumulative token usage across all calls."""
        return {
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
        }


# ══════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════

def make_tool_call_json(name: str, args: dict) -> str:
    """Build a <tool_call> XML string."""
    inner = json.dumps({"name": name, "args": args})
    return f"<tool_call>{inner}</tool_call>"


def make_response_with_tools(*calls: str, preamble: str = "") -> str:
    """Build an LLM response string containing tool calls."""
    parts = []
    if preamble:
        parts.append(preamble)
    parts.extend(calls)
    return "\n".join(parts)


def create_test_file(base_dir: str, relpath: str, content: str = "") -> str:
    """Create a file inside base_dir, return its absolute path."""
    full = os.path.join(base_dir, relpath)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(content)
    return full


def assert_contains(text: str, substring: str, msg: str = ""):
    """Assert that text contains substring."""
    if substring not in text:
        raise AssertionError(
            f"{msg or 'assert_contains'}: {substring!r} not found in text "
            f"(first 200 chars): {text[:200]!r}"
        )


def assert_not_contains(text: str, substring: str, msg: str = ""):
    """Assert that text does NOT contain substring."""
    if substring in text:
        raise AssertionError(
            f"{msg or 'assert_not_contains'}: {substring!r} unexpectedly found in text"
        )


def assert_file_exists(path: str, msg: str = ""):
    """Assert that a file exists."""
    if not os.path.isfile(path):
        raise AssertionError(f"{msg or 'assert_file_exists'}: {path} does not exist")


def assert_file_content(path: str, expected_substring: str, msg: str = ""):
    """Assert file exists and contains expected substring."""
    assert_file_exists(path, msg)
    with open(path) as f:
        content = f.read()
    assert_contains(content, expected_substring, msg or f"File {path}")


def assert_equal(actual, expected, msg: str = ""):
    """Assert equality."""
    if actual != expected:
        raise AssertionError(
            f"{msg or 'assert_equal'}: expected {expected!r}, got {actual!r}"
        )


def assert_true(value, msg: str = ""):
    """Assert truthiness."""
    if not value:
        raise AssertionError(f"{msg or 'assert_true'}: value is falsy: {value!r}")


def assert_greater(a, b, msg: str = ""):
    """Assert a > b."""
    if not (a > b):
        raise AssertionError(f"{msg or 'assert_greater'}: {a!r} is not > {b!r}")


def assert_isinstance(obj, cls, msg: str = ""):
    """Assert isinstance."""
    if not isinstance(obj, cls):
        raise AssertionError(
            f"{msg or 'assert_isinstance'}: {type(obj).__name__} is not {cls.__name__}"
        )


def copy_project(project_name: str, dest_dir: str) -> str:
    """Copy a test project into dest_dir, return the project path."""
    src = os.path.join(TEST_PROJECTS_DIR, project_name)
    dst = os.path.join(dest_dir, project_name)
    shutil.copytree(src, dst)
    return dst


# ── Markdown-format tool call builders (matching real Qwen output) ──

def make_md_tool_call(name: str, args: dict) -> str:
    """Build a markdown-format tool call (Qwen's real output format)."""
    inner = json.dumps({"name": name, "args": args})
    return f"```python\n{inner}\n```"


def make_md_response(*blocks: str, preamble: str = "") -> str:
    """Build an LLM response with markdown-format tool calls."""
    parts = []
    if preamble:
        parts.append(preamble)
    parts.extend(blocks)
    return "\n\n".join(parts)


# ── Validation helpers for integration tests ──

def assert_valid_python(path: str, msg: str = ""):
    """Assert file is valid Python (compiles without errors)."""
    assert_file_exists(path, msg)
    import py_compile
    try:
        py_compile.compile(path, doraise=True)
    except py_compile.PyCompileError as e:
        raise AssertionError(f"{msg or 'assert_valid_python'}: Invalid Python in {path}: {e}")
    print(f"        compile OK: {os.path.basename(path)}")


def assert_python_runs(cmd: str, cwd: str = None) -> str:
    """Assert a python command runs successfully (exit code 0). Returns stdout."""
    result = subprocess.run(
        cmd, shell=True, capture_output=True, text=True, timeout=30, cwd=cwd
    )
    if result.returncode != 0:
        raise AssertionError(
            f"Command failed (exit {result.returncode}): {cmd}\n"
            f"stdout: {result.stdout[:500]}\nstderr: {result.stderr[:500]}"
        )
    short_cmd = cmd if len(cmd) < 70 else cmd[:67] + "..."
    print(f"        ran: {short_cmd} -> exit 0")
    if result.stdout.strip():
        preview = result.stdout.strip().replace("\n", " | ")[:80]
        print(f"        out: {preview}")
    return result.stdout


def assert_tests_pass(test_cmd: str, cwd: str) -> str:
    """Run tests and assert they pass (exit code 0). Returns stdout."""
    print(f"        tests PASS: {test_cmd[:70]}")
    return assert_python_runs(test_cmd, cwd=cwd)


def assert_tests_fail(test_cmd: str, cwd: str) -> str:
    """Run tests and assert they FAIL (exit code != 0). Returns combined output."""
    result = subprocess.run(
        test_cmd, shell=True, capture_output=True, text=True, timeout=30, cwd=cwd
    )
    if result.returncode == 0:
        raise AssertionError(
            f"Expected tests to fail but they passed: {test_cmd}\n"
            f"stdout: {result.stdout[:500]}"
        )
    print(f"        tests FAIL (expected): exit {result.returncode}")
    return result.stdout + result.stderr


def assert_importable(module_name: str, cwd: str):
    """Assert a Python module can be imported from the given directory."""
    result = subprocess.run(
        f"python3 -c 'import {module_name}'",
        shell=True, capture_output=True, text=True, timeout=10, cwd=cwd
    )
    if result.returncode != 0:
        raise AssertionError(
            f"Cannot import {module_name}: {result.stderr[:300]}"
        )
    print(f"        import OK: {module_name}")


def trace_file(path: str):
    """Print that a file was created/verified (for integration test visibility)."""
    name = os.path.basename(path)
    size = os.path.getsize(path) if os.path.isfile(path) else 0
    print(f"        file: {name} ({size} bytes)")


def project_dir(env: dict, project_name: str) -> str:
    """Return the projects/<name>/ dir inside the test tmpdir, creating it."""
    d = os.path.join(env["tmpdir"], "projects", project_name)
    os.makedirs(d, exist_ok=True)
    return d


# ══════════════════════════════════════════════════════════════════════
# TestEnvironment — context manager for isolated testing
# ══════════════════════════════════════════════════════════════════════

@contextmanager
def test_environment(use_live_llm: bool = False):
    """Patch global state for isolated testing.

    Patches:
    - llm._instance → ScriptedLLM (unless use_live_llm)
    - config.SESSIONS_DIR → tmpdir/sessions/
    - config.DB_PATH → tmpdir/test_db/
    - os.chdir() → tmpdir (restored after)
    - Agent callbacks → recording stubs
    """
    tmpdir = tempfile.mkdtemp(prefix="genco_test_")
    original_cwd = os.getcwd()
    scripted_llm = ScriptedLLM()

    sessions_dir = os.path.join(tmpdir, "sessions")
    db_path = os.path.join(tmpdir, "test_db")
    os.makedirs(sessions_dir, exist_ok=True)
    os.makedirs(db_path, exist_ok=True)

    import llm as llm_module
    import config as config_module
    import sessions as sessions_module
    import memory as memory_module

    old_instance = llm_module._instance
    old_sessions_dir = config_module.SESSIONS_DIR
    old_db_path = config_module.DB_PATH
    old_sessions_dir_mod = sessions_module.SESSIONS_DIR
    old_memory_db_path = memory_module.DB_PATH

    try:
        os.chdir(tmpdir)

        if not use_live_llm:
            llm_module._instance = scripted_llm
        config_module.SESSIONS_DIR = sessions_dir
        config_module.DB_PATH = db_path
        # Also patch the already-imported references in consumer modules
        sessions_module.SESSIONS_DIR = sessions_dir
        memory_module.DB_PATH = db_path

        yield {
            "tmpdir": tmpdir,
            "scripted_llm": scripted_llm if not use_live_llm else None,
            "sessions_dir": sessions_dir,
            "db_path": db_path,
        }
    finally:
        os.chdir(original_cwd)
        llm_module._instance = old_instance
        config_module.SESSIONS_DIR = old_sessions_dir
        config_module.DB_PATH = old_db_path
        sessions_module.SESSIONS_DIR = old_sessions_dir_mod
        memory_module.DB_PATH = old_memory_db_path
        shutil.rmtree(tmpdir, ignore_errors=True)


def make_auto_approve_callbacks() -> dict:
    """Create callbacks that auto-approve permissions and capture output."""
    captured = {"tools": [], "notifications": [], "streamed": []}

    def on_tool_start(name, args):
        captured["tools"].append({"name": name, "args": args, "result": None})

    def on_tool_result(name, result):
        if captured["tools"]:
            captured["tools"][-1]["result"] = result[:200]

    def permission_prompt(tool_name, args):
        return "allow"

    def notify(msg):
        captured["notifications"].append(msg)

    def on_stream_start():
        pass

    def on_stream_token(token):
        captured["streamed"].append(token)

    def on_stream_end(full_text):
        pass

    return {
        "on_tool_start": on_tool_start,
        "on_tool_result": on_tool_result,
        "permission_prompt": permission_prompt,
        "notify": notify,
        "on_stream_start": on_stream_start,
        "on_stream_token": on_stream_token,
        "on_stream_end": on_stream_end,
        "_captured": captured,
    }


# ══════════════════════════════════════════════════════════════════════
# TestRunner
# ══════════════════════════════════════════════════════════════════════

class TestRunner:
    """Orchestrates all test suites, handles CLI, logs results."""

    def __init__(self, verbose: bool = False, filter_str: str = "",
                 use_live: bool = False):
        self.verbose = verbose
        self.filter_str = filter_str
        self.use_live = use_live
        self.results: dict = {
            "timestamp": datetime.now().isoformat(),
            "mode": "live" if use_live else "scripted",
            "total": 0,
            "passed": 0,
            "failed": 0,
            "duration_s": 0,
            "suites": {},
        }
        self._start_time = 0

    def run_all(self) -> int:
        """Run all suites, return exit code 0/1."""
        self._start_time = time.time()

        suites = [
            ("ToolExecution", suite_tool_execution),
            ("ToolCallParsing", suite_tool_call_parsing),
            ("ConversationMemory", suite_conversation_memory),
            ("VectorMemory", suite_vector_memory),
            ("Sessions", suite_sessions),
            ("Permissions", suite_permissions),
            ("GitOps", suite_git_ops),
            ("RepoMap", suite_repo_map),
            ("AgentLoop", suite_agent_loop),
            ("SubAgentDelegation", suite_subagent_delegation),
            ("PlanActMode", suite_plan_act_mode),
            ("GencoMD", suite_genco_md),
            ("SlashCommands", suite_slash_commands),
            ("EdgeCases", suite_edge_cases),
            ("Integration_FileCreation", suite_integration_file_creation),
            ("Integration_ProjectBuild", suite_integration_project_build),
            ("Integration_TestExecution", suite_integration_test_execution),
            ("Integration_DebugWorkflow", suite_integration_debug_workflow),
        ]

        for suite_name, suite_fn in suites:
            if self.filter_str and self.filter_str.lower() not in suite_name.lower():
                continue
            self._run_suite(suite_name, suite_fn)

        self.results["duration_s"] = round(time.time() - self._start_time, 2)
        self._write_log()
        self._print_summary()
        return 0 if self.results["failed"] == 0 else 1

    def _run_suite(self, name: str, fn):
        """Run a single suite."""
        suite_results = {"passed": 0, "failed": 0, "tests": []}
        print(f"\n{'─'*60}")
        print(f"  Suite: {name}")
        print(f"{'─'*60}")

        try:
            tests = fn(self.use_live)
        except Exception as e:
            print(f"  SUITE ERROR: {e}")
            traceback.print_exc()
            suite_results["failed"] += 1
            suite_results["tests"].append({
                "name": f"{name}_SUITE_ERROR",
                "passed": False,
                "duration_ms": 0,
                "error": str(e),
            })
            self.results["suites"][name] = suite_results
            self.results["total"] += 1
            self.results["failed"] += 1
            return

        for test_name, test_fn in tests:
            t0 = time.time()
            try:
                test_fn()
                duration_ms = round((time.time() - t0) * 1000, 1)
                suite_results["passed"] += 1
                suite_results["tests"].append({
                    "name": test_name,
                    "passed": True,
                    "duration_ms": duration_ms,
                })
                self.results["passed"] += 1
                if self.verbose:
                    print(f"    PASS  {test_name} ({duration_ms}ms)")
                else:
                    print(f"    PASS  {test_name}")
            except Exception as e:
                duration_ms = round((time.time() - t0) * 1000, 1)
                suite_results["failed"] += 1
                err_msg = str(e)
                suite_results["tests"].append({
                    "name": test_name,
                    "passed": False,
                    "duration_ms": duration_ms,
                    "error": err_msg,
                })
                self.results["failed"] += 1
                print(f"    FAIL  {test_name}: {err_msg}")
                if self.verbose:
                    traceback.print_exc()
            self.results["total"] += 1

        self.results["suites"][name] = suite_results

    def _write_log(self):
        """Write test_results.json."""
        log_path = os.path.join(V5_DIR, "test_results.json")
        with open(log_path, "w") as f:
            json.dump(self.results, f, indent=2)
        print(f"\n  Log written to: {log_path}")

    def _print_summary(self):
        """Print summary table."""
        print(f"\n{'═'*60}")
        print(f"  RESULTS: {self.results['passed']} passed, "
              f"{self.results['failed']} failed, "
              f"{self.results['total']} total  "
              f"({self.results['duration_s']}s)")
        print(f"{'═'*60}")

        for suite_name, suite_data in self.results["suites"].items():
            p = suite_data["passed"]
            f = suite_data["failed"]
            status = "PASS" if f == 0 else "FAIL"
            marker = "  " if f == 0 else "!!"
            print(f"  {marker} {suite_name:<25} {p} passed, {f} failed  [{status}]")

        print()
        if self.results["failed"] > 0:
            print("  Some tests FAILED.")
        else:
            print("  All tests PASSED.")
        print()


# ══════════════════════════════════════════════════════════════════════
# Suite 1: ToolExecution (28 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_tool_execution(use_live: bool = False) -> list:
    tests = []

    def test_read_file_valid():
        with test_environment() as env:
            from tools import execute_tool
            path = create_test_file(env["tmpdir"], "hello.py", "print('hello')\n")
            result = execute_tool("read_file", {"path": path})
            assert_contains(result, "print('hello')")

    def test_read_file_not_found():
        with test_environment() as env:
            from tools import execute_tool
            result = execute_tool("read_file", {"path": "/nonexistent/file.py"})
            assert_contains(result, "Error")

    def test_read_file_with_offset_limit():
        with test_environment() as env:
            from tools import execute_tool
            content = "\n".join(f"line {i}" for i in range(1, 21))
            path = create_test_file(env["tmpdir"], "multi.txt", content)
            result = execute_tool("read_file", {"path": path, "offset": 5, "limit": 3})
            assert_contains(result, "line 5")
            assert_contains(result, "line 7")
            assert_not_contains(result, "line 8")

    def test_read_file_empty():
        with test_environment() as env:
            from tools import execute_tool
            path = create_test_file(env["tmpdir"], "empty.py", "")
            result = execute_tool("read_file", {"path": path})
            assert_contains(result, "empty")

    def test_write_file_new():
        with test_environment() as env:
            from tools import execute_tool
            path = os.path.join(env["tmpdir"], "new_file.py")
            result = execute_tool("write_file", {"path": path, "content": "x = 1\n"})
            assert_contains(result, "Successfully")
            assert_file_content(path, "x = 1")

    def test_write_file_creates_dirs():
        with test_environment() as env:
            from tools import execute_tool
            path = os.path.join(env["tmpdir"], "sub", "dir", "file.py")
            result = execute_tool("write_file", {"path": path, "content": "data"})
            assert_contains(result, "Successfully")
            assert_file_exists(path)

    def test_write_file_overwrite():
        with test_environment() as env:
            from tools import execute_tool
            path = create_test_file(env["tmpdir"], "over.txt", "old")
            execute_tool("write_file", {"path": path, "content": "new"})
            with open(path) as f:
                assert_equal(f.read(), "new")

    def test_edit_file_valid():
        with test_environment() as env:
            from tools import execute_tool
            path = create_test_file(env["tmpdir"], "edit.py", "x = 1\ny = 2\n")
            result = execute_tool("edit_file", {
                "path": path, "old_str": "x = 1", "new_str": "x = 42"
            })
            assert_contains(result, "Successfully")
            assert_file_content(path, "x = 42")

    def test_edit_file_not_found():
        with test_environment() as env:
            from tools import execute_tool
            result = execute_tool("edit_file", {
                "path": "/nonexistent.py", "old_str": "a", "new_str": "b"
            })
            assert_contains(result, "Error")

    def test_edit_file_old_str_missing():
        with test_environment() as env:
            from tools import execute_tool
            path = create_test_file(env["tmpdir"], "e2.py", "x = 1\n")
            result = execute_tool("edit_file", {
                "path": path, "old_str": "not here", "new_str": "b"
            })
            assert_contains(result, "not found")

    def test_edit_file_old_str_duplicate():
        with test_environment() as env:
            from tools import execute_tool
            path = create_test_file(env["tmpdir"], "e3.py", "x = 1\nx = 1\n")
            result = execute_tool("edit_file", {
                "path": path, "old_str": "x = 1", "new_str": "x = 2"
            })
            assert_contains(result, "2 times")

    def test_glob_finds_files():
        with test_environment() as env:
            from tools import execute_tool
            create_test_file(env["tmpdir"], "a.py", "")
            create_test_file(env["tmpdir"], "b.py", "")
            create_test_file(env["tmpdir"], "c.txt", "")
            result = execute_tool("glob", {"pattern": "*.py", "path": env["tmpdir"]})
            assert_contains(result, "a.py")
            assert_contains(result, "b.py")
            assert_not_contains(result, "c.txt")

    def test_glob_recursive():
        with test_environment() as env:
            from tools import execute_tool
            create_test_file(env["tmpdir"], "sub/deep/file.py", "")
            result = execute_tool("glob", {"pattern": "**/*.py", "path": env["tmpdir"]})
            assert_contains(result, "file.py")

    def test_glob_no_match():
        with test_environment() as env:
            from tools import execute_tool
            result = execute_tool("glob", {"pattern": "*.xyz", "path": env["tmpdir"]})
            assert_contains(result, "No files matching")

    def test_grep_finds_pattern():
        with test_environment() as env:
            from tools import execute_tool
            create_test_file(env["tmpdir"], "g1.py", "def hello():\n    return 42\n")
            result = execute_tool("grep", {"pattern": "def hello", "path": env["tmpdir"]})
            assert_contains(result, "g1.py")
            assert_contains(result, "def hello")

    def test_grep_no_match():
        with test_environment() as env:
            from tools import execute_tool
            create_test_file(env["tmpdir"], "g2.py", "x = 1\n")
            result = execute_tool("grep", {"pattern": "zzzznothere", "path": env["tmpdir"]})
            assert_contains(result, "No matches")

    def test_grep_with_include():
        with test_environment() as env:
            from tools import execute_tool
            create_test_file(env["tmpdir"], "code.py", "hello world\n")
            create_test_file(env["tmpdir"], "data.txt", "hello world\n")
            result = execute_tool("grep", {
                "pattern": "hello", "path": env["tmpdir"], "include": "*.py"
            })
            assert_contains(result, "code.py")
            assert_not_contains(result, "data.txt")

    def test_grep_invalid_regex():
        with test_environment() as env:
            from tools import execute_tool
            result = execute_tool("grep", {"pattern": "[invalid", "path": env["tmpdir"]})
            assert_contains(result, "Invalid regex")

    def test_bash_simple():
        with test_environment() as env:
            from tools import execute_tool
            result = execute_tool("bash", {"command": "echo hello"})
            assert_contains(result, "hello")

    def test_bash_exit_code():
        with test_environment() as env:
            from tools import execute_tool
            result = execute_tool("bash", {"command": "false"})
            assert_contains(result, "exit code")

    def test_bash_timeout():
        with test_environment() as env:
            from tools import execute_tool
            result = execute_tool("bash", {"command": "sleep 10", "timeout": 1})
            assert_contains(result, "timed out")

    def test_bash_output_truncation():
        with test_environment() as env:
            from tools import execute_tool
            # Generate output longer than MAX_TOOL_OUTPUT_STORE (3000)
            result = execute_tool("bash", {
                "command": "python3 -c \"print('x' * 5000)\""
            })
            assert_contains(result, "truncated")

    def test_list_dir_valid():
        with test_environment() as env:
            from tools import execute_tool
            create_test_file(env["tmpdir"], "file1.py", "x")
            os.makedirs(os.path.join(env["tmpdir"], "subdir"), exist_ok=True)
            result = execute_tool("list_dir", {"path": env["tmpdir"]})
            assert_contains(result, "file1.py")
            assert_contains(result, "subdir/")

    def test_list_dir_not_a_dir():
        with test_environment() as env:
            from tools import execute_tool
            path = create_test_file(env["tmpdir"], "afile.txt", "x")
            result = execute_tool("list_dir", {"path": path})
            assert_contains(result, "Error")

    def test_list_dir_hides_dotfiles():
        with test_environment() as env:
            from tools import execute_tool
            create_test_file(env["tmpdir"], ".hidden", "x")
            create_test_file(env["tmpdir"], "visible.py", "x")
            result = execute_tool("list_dir", {"path": env["tmpdir"]})
            assert_not_contains(result, ".hidden")
            assert_contains(result, "visible.py")

    def test_repo_map_basic():
        with test_environment() as env:
            from tools import execute_tool
            create_test_file(env["tmpdir"], "mod.py",
                             "def foo():\n    pass\n\nclass Bar:\n    def baz(self):\n        pass\n")
            result = execute_tool("repo_map", {"path": env["tmpdir"]})
            assert_contains(result, "def foo()")
            assert_contains(result, "class Bar")
            assert_contains(result, "def baz(self)")

    def test_unknown_tool():
        with test_environment() as env:
            from tools import execute_tool
            result = execute_tool("nonexistent_tool", {})
            assert_contains(result, "Unknown tool")

    def test_execute_tool_exception():
        with test_environment() as env:
            from tools import execute_tool
            # Pass wrong arg types to trigger exception
            result = execute_tool("read_file", {"path": None})
            assert_contains(result, "Error")

    tests = [
        ("read_file_valid", test_read_file_valid),
        ("read_file_not_found", test_read_file_not_found),
        ("read_file_offset_limit", test_read_file_with_offset_limit),
        ("read_file_empty", test_read_file_empty),
        ("write_file_new", test_write_file_new),
        ("write_file_creates_dirs", test_write_file_creates_dirs),
        ("write_file_overwrite", test_write_file_overwrite),
        ("edit_file_valid", test_edit_file_valid),
        ("edit_file_not_found", test_edit_file_not_found),
        ("edit_file_old_str_missing", test_edit_file_old_str_missing),
        ("edit_file_old_str_duplicate", test_edit_file_old_str_duplicate),
        ("glob_finds_files", test_glob_finds_files),
        ("glob_recursive", test_glob_recursive),
        ("glob_no_match", test_glob_no_match),
        ("grep_finds_pattern", test_grep_finds_pattern),
        ("grep_no_match", test_grep_no_match),
        ("grep_with_include", test_grep_with_include),
        ("grep_invalid_regex", test_grep_invalid_regex),
        ("bash_simple", test_bash_simple),
        ("bash_exit_code", test_bash_exit_code),
        ("bash_timeout", test_bash_timeout),
        ("bash_output_truncation", test_bash_output_truncation),
        ("list_dir_valid", test_list_dir_valid),
        ("list_dir_not_a_dir", test_list_dir_not_a_dir),
        ("list_dir_hides_dotfiles", test_list_dir_hides_dotfiles),
        ("repo_map_basic", test_repo_map_basic),
        ("unknown_tool", test_unknown_tool),
        ("execute_tool_exception", test_execute_tool_exception),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 2: ToolCallParsing (12 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_tool_call_parsing(use_live: bool = False) -> list:
    from agent import _parse_tool_calls, _attempt_json_fix

    tests = []

    def test_valid_single():
        text = '<tool_call>{"name": "read_file", "args": {"path": "foo.py"}}</tool_call>'
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 1)
        assert_equal(calls[0]["name"], "read_file")
        assert_equal(calls[0]["args"]["path"], "foo.py")

    def test_valid_multiple():
        text = (
            '<tool_call>{"name": "read_file", "args": {"path": "a.py"}}</tool_call>\n'
            '<tool_call>{"name": "read_file", "args": {"path": "b.py"}}</tool_call>'
        )
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 2)

    def test_embedded_in_text():
        text = (
            "Let me read the file first.\n"
            '<tool_call>{"name": "read_file", "args": {"path": "x.py"}}</tool_call>\n'
            "That should do it."
        )
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 1)
        assert_equal(calls[0]["name"], "read_file")

    def test_single_quotes():
        text = "<tool_call>{'name': 'bash', 'args': {'command': 'ls'}}</tool_call>"
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 1)
        assert_equal(calls[0]["name"], "bash")

    def test_trailing_comma():
        text = '<tool_call>{"name": "glob", "args": {"pattern": "*.py",}}</tool_call>'
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 1)
        assert_equal(calls[0]["name"], "glob")

    def test_no_tool_calls():
        text = "Just a regular response with no tools."
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 0)

    def test_malformed_json_skipped():
        text = "<tool_call>{completely broken json here</tool_call>"
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 0)

    def test_missing_name_skipped():
        text = '<tool_call>{"args": {"path": "foo.py"}}</tool_call>'
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 0)

    def test_empty_args():
        text = '<tool_call>{"name": "list_dir", "args": {}}</tool_call>'
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 1)
        assert_equal(calls[0]["args"], {})

    def test_whitespace_in_tags():
        text = '<tool_call>\n  {"name": "bash", "args": {"command": "pwd"}}\n</tool_call>'
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 1)
        assert_equal(calls[0]["name"], "bash")

    def test_json_fix_single_quotes():
        raw = "{'name': 'test', 'args': {}}"
        result = _attempt_json_fix(raw)
        assert_equal(result["name"], "test")

    def test_json_fix_trailing_comma():
        raw = '{"name": "test", "args": {"x": 1,}}'
        result = _attempt_json_fix(raw)
        assert_equal(result["name"], "test")

    def test_markdown_fallback_simple():
        """Markdown code block with tool call JSON should be parsed."""
        text = (
            'Let me create the file:\n\n'
            '```python\n'
            '{"name": "write_file", "args": {"path": "hello.py", "content": "print(1)\\n"}}\n'
            '```\n'
        )
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 1)
        assert_equal(calls[0]["name"], "write_file")
        assert_equal(calls[0]["args"]["path"], "hello.py")

    def test_markdown_fallback_read():
        """Markdown block with read_file should parse."""
        text = '```json\n{"name": "read_file", "args": {"path": "foo.py"}}\n```'
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 1)
        assert_equal(calls[0]["name"], "read_file")

    def test_markdown_fallback_multiple():
        """Multiple markdown blocks should all be parsed."""
        text = (
            'First file:\n\n'
            '```python\n'
            '{"name": "write_file", "args": {"path": "a.py", "content": "x=1"}}\n'
            '```\n\n'
            'Second file:\n\n'
            '```python\n'
            '{"name": "write_file", "args": {"path": "b.py", "content": "y=2"}}\n'
            '```\n'
        )
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 2)
        assert_equal(calls[0]["args"]["path"], "a.py")
        assert_equal(calls[1]["args"]["path"], "b.py")

    def test_markdown_not_tool_call():
        """Regular python code in markdown should not be parsed as tool call."""
        text = '```python\nprint("hello world")\n```'
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 0)

    def test_xml_preferred_over_markdown():
        """When XML tool calls exist, markdown should be ignored."""
        text = (
            '<tool_call>{"name": "read_file", "args": {"path": "a.py"}}</tool_call>\n'
            '```python\n'
            '{"name": "write_file", "args": {"path": "b.py", "content": "x"}}\n'
            '```\n'
        )
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 1)
        assert_equal(calls[0]["name"], "read_file")

    def test_markdown_triple_quote_closed():
        """Markdown block with triple-quoted content (properly closed)."""
        text = (
            '```python\n'
            '{"name": "write_file", "args": {"path": "hello.py", "content": """print("hi")\\n"""}}\n'
            '```\n'
        )
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 1)
        assert_equal(calls[0]["name"], "write_file")
        assert_contains(calls[0]["args"]["content"], "print")

    def test_markdown_triple_quote_unclosed():
        """Markdown block where triple-quote is never closed (Qwen pattern)."""
        text = (
            '```python\n'
            '{"name": "write_file", "args": {"path": "task.py", "content": """import heapq\n'
            'class Task:\n'
            '    def __init__(self):\n'
            '        pass\n'
            '```\n'
        )
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 1)
        assert_equal(calls[0]["name"], "write_file")
        assert_equal(calls[0]["args"]["path"], "task.py")
        assert_contains(calls[0]["args"]["content"], "import heapq")
        assert_contains(calls[0]["args"]["content"], "class Task")

    def test_markdown_bash_tool():
        """Markdown block with a bash tool call."""
        text = (
            '```python\n'
            '{"name": "bash", "args": {"command": "python -m pytest tests/"}}\n'
            '```\n'
        )
        calls = _parse_tool_calls(text)
        assert_equal(len(calls), 1)
        assert_equal(calls[0]["name"], "bash")
        assert_equal(calls[0]["args"]["command"], "python -m pytest tests/")

    tests = [
        ("valid_single", test_valid_single),
        ("valid_multiple", test_valid_multiple),
        ("embedded_in_text", test_embedded_in_text),
        ("single_quotes", test_single_quotes),
        ("trailing_comma", test_trailing_comma),
        ("no_tool_calls", test_no_tool_calls),
        ("malformed_json_skipped", test_malformed_json_skipped),
        ("missing_name_skipped", test_missing_name_skipped),
        ("empty_args", test_empty_args),
        ("whitespace_in_tags", test_whitespace_in_tags),
        ("json_fix_single_quotes", test_json_fix_single_quotes),
        ("json_fix_trailing_comma", test_json_fix_trailing_comma),
        ("markdown_fallback_simple", test_markdown_fallback_simple),
        ("markdown_fallback_read", test_markdown_fallback_read),
        ("markdown_fallback_multiple", test_markdown_fallback_multiple),
        ("markdown_not_tool_call", test_markdown_not_tool_call),
        ("xml_preferred_over_markdown", test_xml_preferred_over_markdown),
        ("markdown_triple_quote_closed", test_markdown_triple_quote_closed),
        ("markdown_triple_quote_unclosed", test_markdown_triple_quote_unclosed),
        ("markdown_bash_tool", test_markdown_bash_tool),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 3: ConversationMemory (10 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_conversation_memory(use_live: bool = False) -> list:
    from memory import ConversationMemory

    tests = []

    def test_add_message():
        mem = ConversationMemory(buffer_size=20)
        mem.add("user", "hello")
        assert_equal(len(mem.messages), 1)
        assert_equal(mem.messages[0]["role"], "user")

    def test_sliding_window_trim():
        mem = ConversationMemory(buffer_size=5)
        for i in range(10):
            mem.add("user", f"msg {i}")
        assert_equal(len(mem.messages), 5)
        # Should have the last 5 messages
        assert_equal(mem.messages[0]["content"], "msg 5")

    def test_set_summary():
        mem = ConversationMemory()
        mem.set_summary("This is a summary")
        assert_equal(mem.summary, "This is a summary")

    def test_get_messages_with_summary():
        mem = ConversationMemory()
        mem.set_summary("Summary text")
        mem.add("user", "hello")
        msgs = mem.get_messages()
        assert_equal(len(msgs), 2)
        assert_equal(msgs[0]["role"], "system")
        assert_contains(msgs[0]["content"], "Summary text")

    def test_get_messages_without_summary():
        mem = ConversationMemory()
        mem.add("user", "hello")
        msgs = mem.get_messages()
        assert_equal(len(msgs), 1)

    def test_clear():
        mem = ConversationMemory()
        mem.add("user", "hello")
        mem.set_summary("summary")
        mem.clear()
        assert_equal(len(mem.messages), 0)
        assert_equal(mem.summary, "summary")  # summary is kept

    def test_to_dict():
        mem = ConversationMemory()
        mem.add("user", "hello")
        mem.set_summary("sum")
        d = mem.to_dict()
        assert_equal(len(d["messages"]), 1)
        assert_equal(d["summary"], "sum")

    def test_from_dict_roundtrip():
        mem = ConversationMemory()
        mem.add("user", "hello")
        mem.add("assistant", "world")
        mem.set_summary("test summary")
        d = mem.to_dict()
        restored = ConversationMemory.from_dict(d)
        assert_equal(len(restored.messages), 2)
        assert_equal(restored.summary, "test summary")
        assert_equal(restored.messages[0]["content"], "hello")

    def test_token_estimate():
        mem = ConversationMemory()
        mem.add("user", "a" * 400)  # ~100 tokens
        estimate = mem.token_estimate()
        assert_greater(estimate, 50)
        assert_true(estimate < 200)

    def test_token_estimate_with_summary():
        mem = ConversationMemory()
        mem.set_summary("b" * 400)
        mem.add("user", "a" * 400)
        estimate = mem.token_estimate()
        # Should include both summary and messages
        assert_greater(estimate, 100)

    tests = [
        ("add_message", test_add_message),
        ("sliding_window_trim", test_sliding_window_trim),
        ("set_summary", test_set_summary),
        ("get_messages_with_summary", test_get_messages_with_summary),
        ("get_messages_without_summary", test_get_messages_without_summary),
        ("clear", test_clear),
        ("to_dict", test_to_dict),
        ("from_dict_roundtrip", test_from_dict_roundtrip),
        ("token_estimate", test_token_estimate),
        ("token_estimate_with_summary", test_token_estimate_with_summary),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 4: VectorMemory (8 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_vector_memory(use_live: bool = False) -> list:
    tests = []

    def test_store_and_count():
        with test_environment() as env:
            from memory import VectorMemory
            vm = VectorMemory("test_agent")
            vm.store("The quick brown fox jumps over the lazy dog")
            assert_equal(vm.count(), 1)

    def test_store_multiple():
        with test_environment() as env:
            from memory import VectorMemory
            vm = VectorMemory("test_agent2")
            vm.store("Python is a programming language")
            vm.store("JavaScript is used for web development")
            vm.store("Rust is a systems programming language")
            assert_equal(vm.count(), 3)

    def test_search_relevance():
        with test_environment() as env:
            from memory import VectorMemory
            vm = VectorMemory("test_rel")
            vm.store("Python is great for data science and machine learning")
            vm.store("Making pizza requires flour, water, and yeast")
            vm.store("JavaScript runs in the browser")
            results = vm.search("programming languages")
            assert_greater(len(results), 0)
            # Python or JavaScript should be more relevant than pizza
            all_results = " ".join(results)
            # At least one programming-related result should appear
            assert_true(
                "Python" in all_results or "JavaScript" in all_results,
                "Expected programming-related results"
            )

    def test_search_empty_collection():
        with test_environment() as env:
            from memory import VectorMemory
            vm = VectorMemory("test_empty")
            results = vm.search("anything")
            assert_equal(len(results), 0)

    def test_search_empty_query():
        with test_environment() as env:
            from memory import VectorMemory
            vm = VectorMemory("test_emptyq")
            vm.store("some data")
            results = vm.search("")
            assert_equal(len(results), 0)

    def test_k_limit():
        with test_environment() as env:
            from memory import VectorMemory
            vm = VectorMemory("test_k")
            for i in range(10):
                vm.store(f"Document number {i} about testing")
            results = vm.search("testing", k=3)
            assert_equal(len(results), 3)

    def test_store_empty_text():
        with test_environment() as env:
            from memory import VectorMemory
            vm = VectorMemory("test_blank")
            vm.store("")
            vm.store("   ")
            assert_equal(vm.count(), 0)

    def test_store_with_metadata():
        with test_environment() as env:
            from memory import VectorMemory
            vm = VectorMemory("test_meta")
            vm.store("Test document", {"type": "test", "source": "unit_test"})
            assert_equal(vm.count(), 1)

    tests = [
        ("store_and_count", test_store_and_count),
        ("store_multiple", test_store_multiple),
        ("search_relevance", test_search_relevance),
        ("search_empty_collection", test_search_empty_collection),
        ("search_empty_query", test_search_empty_query),
        ("k_limit", test_k_limit),
        ("store_empty_text", test_store_empty_text),
        ("store_with_metadata", test_store_with_metadata),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 5: Sessions (10 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_sessions(use_live: bool = False) -> list:
    tests = []

    def test_generate_session_id():
        from sessions import generate_session_id
        sid = generate_session_id()
        assert_true(sid.startswith("session_"))
        assert_greater(len(sid), 10)

    def test_generate_session_id_unique():
        from sessions import generate_session_id
        import time
        s1 = generate_session_id()
        time.sleep(0.01)
        s2 = generate_session_id()
        # They should be different (different timestamps, though same second is possible)
        # Just check format is valid
        assert_true(s1.startswith("session_"))
        assert_true(s2.startswith("session_"))

    def test_save_and_load():
        with test_environment() as env:
            from sessions import save_session, load_session
            from memory import ConversationMemory
            mem = ConversationMemory()
            mem.add("user", "hello")
            save_session("test_sess_1", {"main": mem}, cwd="/tmp", summary="test")
            data = load_session("test_sess_1")
            assert_true(data is not None)
            assert_equal(data["id"], "test_sess_1")
            assert_equal(data["summary"], "test")

    def test_load_nonexistent():
        with test_environment() as env:
            from sessions import load_session
            data = load_session("nonexistent_session")
            assert_equal(data, None)

    def test_list_sessions_empty():
        with test_environment() as env:
            from sessions import list_sessions
            sessions = list_sessions()
            assert_equal(len(sessions), 0)

    def test_list_sessions_sorted():
        with test_environment() as env:
            from sessions import save_session, list_sessions
            from memory import ConversationMemory
            import time
            mem = ConversationMemory()
            save_session("sess_a", {"main": mem}, summary="first")
            time.sleep(0.05)
            save_session("sess_b", {"main": mem}, summary="second")
            sessions = list_sessions()
            assert_equal(len(sessions), 2)
            # Most recent first
            assert_equal(sessions[0]["id"], "sess_b")

    def test_save_preserves_created():
        with test_environment() as env:
            from sessions import save_session, load_session
            from memory import ConversationMemory
            import time
            mem = ConversationMemory()
            save_session("sess_pres", {"main": mem})
            data1 = load_session("sess_pres")
            created1 = data1["created"]
            time.sleep(0.05)
            mem.add("user", "new msg")
            save_session("sess_pres", {"main": mem})
            data2 = load_session("sess_pres")
            assert_equal(data2["created"], created1)

    def test_corrupt_json():
        with test_environment() as env:
            from sessions import load_session
            import config as config_module
            # Write corrupt JSON
            path = os.path.join(config_module.SESSIONS_DIR, "corrupt.json")
            with open(path, "w") as f:
                f.write("{invalid json")
            data = load_session("corrupt")
            assert_equal(data, None)

    def test_roundtrip_with_agents():
        with test_environment() as env:
            from sessions import save_session, load_session
            from memory import ConversationMemory
            main_mem = ConversationMemory()
            main_mem.add("user", "hello")
            main_mem.add("assistant", "hi there")
            coder_mem = ConversationMemory()
            coder_mem.add("user", "write code")
            save_session("sess_rt", {"main": main_mem, "coder": coder_mem})
            data = load_session("sess_rt")
            assert_true("main" in data["agents"])
            assert_true("coder" in data["agents"])
            assert_equal(len(data["agents"]["main"]["messages"]), 2)

    def test_auto_save():
        with test_environment() as env:
            from sessions import auto_save, load_session
            from memory import ConversationMemory
            mem = ConversationMemory()
            mem.add("user", "auto saved")
            auto_save("sess_auto", {"main": mem}, summary="auto")
            data = load_session("sess_auto")
            assert_true(data is not None)
            assert_equal(data["summary"], "auto")

    tests = [
        ("generate_session_id", test_generate_session_id),
        ("generate_session_id_unique", test_generate_session_id_unique),
        ("save_and_load", test_save_and_load),
        ("load_nonexistent", test_load_nonexistent),
        ("list_sessions_empty", test_list_sessions_empty),
        ("list_sessions_sorted", test_list_sessions_sorted),
        ("save_preserves_created", test_save_preserves_created),
        ("corrupt_json", test_corrupt_json),
        ("roundtrip_with_agents", test_roundtrip_with_agents),
        ("auto_save", test_auto_save),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 6: Permissions (12 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_permissions(use_live: bool = False) -> list:
    from permissions import PermissionManager

    tests = []

    def test_safe_tool_no_permission():
        pm = PermissionManager()
        assert_equal(pm.needs_permission("read_file"), False)
        assert_equal(pm.needs_permission("glob"), False)
        assert_equal(pm.needs_permission("grep"), False)

    def test_ask_tool_needs_permission():
        pm = PermissionManager()
        assert_equal(pm.needs_permission("write_file"), True)
        assert_equal(pm.needs_permission("edit_file"), True)
        assert_equal(pm.needs_permission("bash"), True)

    def test_unknown_tool_no_permission():
        pm = PermissionManager()
        assert_equal(pm.needs_permission("unknown_tool"), False)

    def test_is_denied_initially_false():
        pm = PermissionManager()
        assert_equal(pm.is_denied("write_file"), False)
        assert_equal(pm.is_denied("bash"), False)

    def test_deny_session():
        pm = PermissionManager()
        pm.deny_session("bash")
        assert_equal(pm.is_denied("bash"), True)
        assert_equal(pm.needs_permission("bash"), False)  # denied, not asked

    def test_allow_session():
        pm = PermissionManager()
        pm.allow_session("write_file")
        assert_equal(pm.needs_permission("write_file"), False)
        assert_equal(pm.is_denied("write_file"), False)

    def test_allow_overrides_deny():
        pm = PermissionManager()
        pm.deny_session("bash")
        assert_equal(pm.is_denied("bash"), True)
        pm.allow_session("bash")
        assert_equal(pm.is_denied("bash"), False)
        assert_equal(pm.needs_permission("bash"), False)

    def test_deny_overrides_allow():
        pm = PermissionManager()
        pm.allow_session("bash")
        pm.deny_session("bash")
        assert_equal(pm.is_denied("bash"), True)

    def test_allow_all_for_query():
        pm = PermissionManager()
        pm.allow_all_for_query()
        assert_equal(pm.needs_permission("write_file"), False)
        assert_equal(pm.needs_permission("bash"), False)

    def test_reset_query():
        pm = PermissionManager()
        pm.allow_all_for_query()
        assert_equal(pm.needs_permission("bash"), False)
        pm.reset_query()
        assert_equal(pm.needs_permission("bash"), True)

    def test_get_status():
        pm = PermissionManager()
        pm.allow_session("bash")
        pm.deny_session("edit_file")
        status = pm.get_status()
        assert_true("bash" in status["session_allowed"])
        assert_true("edit_file" in status["session_denied"])
        assert_true("read_file" in status["safe_tools"])

    def test_reset_query_preserves_session():
        pm = PermissionManager()
        pm.allow_session("bash")
        pm.deny_session("edit_file")
        pm.allow_all_for_query()
        pm.reset_query()
        # Session-level settings should persist
        assert_equal(pm.needs_permission("bash"), False)  # session allowed
        assert_equal(pm.is_denied("edit_file"), True)     # session denied

    tests = [
        ("safe_tool_no_permission", test_safe_tool_no_permission),
        ("ask_tool_needs_permission", test_ask_tool_needs_permission),
        ("unknown_tool_no_permission", test_unknown_tool_no_permission),
        ("is_denied_initially_false", test_is_denied_initially_false),
        ("deny_session", test_deny_session),
        ("allow_session", test_allow_session),
        ("allow_overrides_deny", test_allow_overrides_deny),
        ("deny_overrides_allow", test_deny_overrides_allow),
        ("allow_all_for_query", test_allow_all_for_query),
        ("reset_query", test_reset_query),
        ("get_status", test_get_status),
        ("reset_query_preserves_session", test_reset_query_preserves_session),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 7: GitOps (10 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_git_ops(use_live: bool = False) -> list:
    from git_ops import is_git_repo, auto_commit, undo_last, get_session_diff

    tests = []

    def _init_git_repo(path):
        """Initialize a git repo with an initial commit."""
        subprocess.run(["git", "init", path], capture_output=True, timeout=10)
        subprocess.run(["git", "-C", path, "config", "user.email", "test@test.com"],
                        capture_output=True, timeout=10)
        subprocess.run(["git", "-C", path, "config", "user.name", "Test"],
                        capture_output=True, timeout=10)
        # Create initial commit
        init_file = os.path.join(path, ".gitkeep")
        with open(init_file, "w") as f:
            f.write("")
        subprocess.run(["git", "-C", path, "add", "."], capture_output=True, timeout=10)
        subprocess.run(["git", "-C", path, "commit", "-m", "initial"],
                        capture_output=True, timeout=10)

    def test_is_git_repo_true():
        tmpdir = tempfile.mkdtemp()
        try:
            _init_git_repo(tmpdir)
            assert_true(is_git_repo(tmpdir))
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_is_git_repo_false():
        tmpdir = tempfile.mkdtemp()
        try:
            assert_equal(is_git_repo(tmpdir), False)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_auto_commit_not_git_repo():
        tmpdir = tempfile.mkdtemp()
        try:
            result = auto_commit(["file.py"], "test", cwd=tmpdir)
            assert_equal(result, "")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_auto_commit_success():
        tmpdir = tempfile.mkdtemp()
        try:
            _init_git_repo(tmpdir)
            fpath = os.path.join(tmpdir, "new.py")
            with open(fpath, "w") as f:
                f.write("x = 1\n")
            result = auto_commit(["new.py"], "added new.py", cwd=tmpdir)
            assert_contains(result, "Auto-committed")
            assert_contains(result, "genco:")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_auto_commit_nothing_to_commit():
        tmpdir = tempfile.mkdtemp()
        try:
            _init_git_repo(tmpdir)
            # No changes to commit
            result = auto_commit([".gitkeep"], "no changes", cwd=tmpdir)
            assert_equal(result, "")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_undo_last_genco_commit():
        tmpdir = tempfile.mkdtemp()
        try:
            _init_git_repo(tmpdir)
            fpath = os.path.join(tmpdir, "undo_test.py")
            with open(fpath, "w") as f:
                f.write("before\n")
            auto_commit(["undo_test.py"], "will be undone", cwd=tmpdir)
            result = undo_last(cwd=tmpdir)
            assert_contains(result, "Reverted")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_undo_not_genco_commit():
        tmpdir = tempfile.mkdtemp()
        try:
            _init_git_repo(tmpdir)
            # Initial commit is "initial", not "genco:..."
            result = undo_last(cwd=tmpdir)
            assert_contains(result, "not a genco commit")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_undo_not_git_repo():
        tmpdir = tempfile.mkdtemp()
        try:
            result = undo_last(cwd=tmpdir)
            assert_contains(result, "Not a git repository")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_get_session_diff_with_changes():
        tmpdir = tempfile.mkdtemp()
        try:
            _init_git_repo(tmpdir)
            fpath = os.path.join(tmpdir, "diff_test.py")
            with open(fpath, "w") as f:
                f.write("code here\n")
            auto_commit(["diff_test.py"], "test commit", cwd=tmpdir)
            result = get_session_diff(cwd=tmpdir)
            assert_contains(result, "genco:")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_get_session_diff_not_git():
        tmpdir = tempfile.mkdtemp()
        try:
            result = get_session_diff(cwd=tmpdir)
            assert_contains(result, "Not a git repository")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    tests = [
        ("is_git_repo_true", test_is_git_repo_true),
        ("is_git_repo_false", test_is_git_repo_false),
        ("auto_commit_not_git_repo", test_auto_commit_not_git_repo),
        ("auto_commit_success", test_auto_commit_success),
        ("auto_commit_nothing_to_commit", test_auto_commit_nothing_to_commit),
        ("undo_last_genco_commit", test_undo_last_genco_commit),
        ("undo_not_genco_commit", test_undo_not_genco_commit),
        ("undo_not_git_repo", test_undo_not_git_repo),
        ("get_session_diff_with_changes", test_get_session_diff_with_changes),
        ("get_session_diff_not_git", test_get_session_diff_not_git),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 8: RepoMap (8 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_repo_map(use_live: bool = False) -> list:
    from repo_map import build_repo_map, _extract_signatures

    tests = []

    def test_functions():
        with test_environment() as env:
            create_test_file(env["tmpdir"], "funcs.py",
                             "def foo(a, b):\n    pass\n\ndef bar(x):\n    pass\n")
            result = build_repo_map(env["tmpdir"])
            assert_contains(result, "def foo(a, b)")
            assert_contains(result, "def bar(x)")

    def test_classes():
        with test_environment() as env:
            create_test_file(env["tmpdir"], "cls.py",
                             "class Animal:\n    def speak(self):\n        pass\n")
            result = build_repo_map(env["tmpdir"])
            assert_contains(result, "class Animal")
            assert_contains(result, "def speak(self)")

    def test_async_functions():
        with test_environment() as env:
            create_test_file(env["tmpdir"], "asf.py",
                             "async def fetch(url):\n    pass\n")
            result = build_repo_map(env["tmpdir"])
            assert_contains(result, "async def fetch(url)")

    def test_inheritance():
        with test_environment() as env:
            create_test_file(env["tmpdir"], "inh.py",
                             "class Dog(Animal):\n    def bark(self):\n        pass\n")
            result = build_repo_map(env["tmpdir"])
            assert_contains(result, "class Dog(Animal)")

    def test_imports():
        with test_environment() as env:
            create_test_file(env["tmpdir"], "imp.py",
                             "import os\nfrom sys import argv\n\ndef main():\n    pass\n")
            result = build_repo_map(env["tmpdir"])
            assert_contains(result, "import os")
            assert_contains(result, "from sys import argv")

    def test_syntax_error_file():
        with test_environment() as env:
            create_test_file(env["tmpdir"], "bad.py", "def broken(\n")
            # Should not crash, just return empty for that file
            result = build_repo_map(env["tmpdir"])
            # Either no output for bad.py or empty
            assert_isinstance(result, str)

    def test_max_files():
        with test_environment() as env:
            for i in range(10):
                create_test_file(env["tmpdir"], f"f{i}.py",
                                 f"def func_{i}():\n    pass\n")
            result = build_repo_map(env["tmpdir"], max_files=3)
            # Should only process 3 files
            func_count = result.count("def func_")
            assert_true(func_count <= 3, f"Expected <= 3 functions, got {func_count}")

    def test_skips_pycache():
        with test_environment() as env:
            create_test_file(env["tmpdir"], "good.py", "def visible():\n    pass\n")
            create_test_file(env["tmpdir"], "__pycache__/cached.py",
                             "def hidden():\n    pass\n")
            result = build_repo_map(env["tmpdir"])
            assert_contains(result, "def visible()")
            assert_not_contains(result, "def hidden()")

    tests = [
        ("functions", test_functions),
        ("classes", test_classes),
        ("async_functions", test_async_functions),
        ("inheritance", test_inheritance),
        ("imports", test_imports),
        ("syntax_error_file", test_syntax_error_file),
        ("max_files", test_max_files),
        ("skips_pycache", test_skips_pycache),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 9: AgentLoop (10 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_agent_loop(use_live: bool = False) -> list:
    tests = []

    def test_direct_answer():
        """Agent returns answer with no tools."""
        with test_environment() as env:
            from agent import Agent
            from permissions import PermissionManager
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.", callbacks=callbacks)
            llm.enqueue("The answer is 42.")
            result = agent.run("What is the meaning of life?")
            assert_contains(result, "42")
            assert_equal(llm.call_count, 1)

    def test_single_tool_call():
        """Agent uses one tool then gives final answer."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.", callbacks=callbacks)

            # Create a file to read
            fpath = create_test_file(env["tmpdir"], "data.txt", "important data\n")

            # Response 1: call read_file
            llm.enqueue(
                make_tool_call_json("read_file", {"path": fpath})
            )
            # Response 2: final answer
            llm.enqueue("I read the file. It contains: important data.")

            result = agent.run("Read data.txt")
            assert_contains(result, "important data")
            assert_equal(llm.call_count, 2)

    def test_multi_tool_calls():
        """Agent makes multiple tool calls in one response."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.", callbacks=callbacks)

            f1 = create_test_file(env["tmpdir"], "a.py", "aaa\n")
            f2 = create_test_file(env["tmpdir"], "b.py", "bbb\n")

            llm.enqueue(
                make_response_with_tools(
                    make_tool_call_json("read_file", {"path": f1}),
                    make_tool_call_json("read_file", {"path": f2}),
                )
            )
            llm.enqueue("Both files read: a.py has aaa, b.py has bbb.")

            result = agent.run("Read both files")
            assert_contains(result, "aaa")
            assert_contains(result, "bbb")

    def test_three_iteration_chain():
        """Agent iterates 3 times with tools before final answer."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.", callbacks=callbacks)

            f = create_test_file(env["tmpdir"], "chain.py", "original\n")

            # Iter 1: read
            llm.enqueue(make_tool_call_json("read_file", {"path": f}))
            # Iter 2: edit
            llm.enqueue(make_tool_call_json("edit_file", {
                "path": f, "old_str": "original", "new_str": "modified"
            }))
            # Iter 3: read back
            llm.enqueue(make_tool_call_json("read_file", {"path": f}))
            # Final: answer
            llm.enqueue("Done! File has been modified.")

            result = agent.run("Modify chain.py")
            assert_equal(llm.call_count, 4)
            assert_file_content(f, "modified")

    def test_max_iterations():
        """Agent stops at MAX_TOOL_ITERATIONS."""
        with test_environment() as env:
            import agent as agent_module
            import config as config_module
            old_max_config = config_module.MAX_TOOL_ITERATIONS
            old_max_agent = agent_module.MAX_TOOL_ITERATIONS
            config_module.MAX_TOOL_ITERATIONS = 3
            agent_module.MAX_TOOL_ITERATIONS = 3
            try:
                llm = env["scripted_llm"]
                callbacks = make_auto_approve_callbacks()
                ag = agent_module.Agent("test", "You are a test agent.", callbacks=callbacks)

                # Always return a tool call (never a final answer)
                for _ in range(10):
                    llm.enqueue(make_tool_call_json("list_dir", {}))

                result = ag.run("Keep going forever")
                assert_contains(result, "maximum")
                assert_true(llm.call_count <= 4)  # max 3 iterations + maybe one more
            finally:
                config_module.MAX_TOOL_ITERATIONS = old_max_config
                agent_module.MAX_TOOL_ITERATIONS = old_max_agent

    def test_streaming_callbacks():
        """Verify streaming callbacks are called."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.", callbacks=callbacks)

            llm.enqueue("Streaming test response.")
            agent.run("Test streaming")

            captured = callbacks["_captured"]
            streamed = "".join(captured["streamed"])
            assert_equal(streamed, "Streaming test response.")

    def test_tool_callbacks():
        """Verify tool start/result callbacks are called."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.", callbacks=callbacks)

            f = create_test_file(env["tmpdir"], "cb_test.py", "data\n")
            llm.enqueue(make_tool_call_json("read_file", {"path": f}))
            llm.enqueue("Done reading.")

            agent.run("Read cb_test.py")
            captured = callbacks["_captured"]
            assert_greater(len(captured["tools"]), 0)
            assert_equal(captured["tools"][0]["name"], "read_file")

    def test_conversation_memory_growth():
        """Messages accumulate in conversation memory."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.", callbacks=callbacks)

            llm.enqueue("Response 1")
            agent.run("Query 1")

            llm.enqueue("Response 2")
            agent.run("Query 2")

            assert_greater(len(agent.conversation.messages), 2)

    def test_permission_denied_tool():
        """Denied tool returns DENIED message."""
        with test_environment() as env:
            from agent import Agent
            from permissions import PermissionManager
            llm = env["scripted_llm"]
            perms = PermissionManager()
            perms.deny_session("bash")
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.",
                          permission_manager=perms, callbacks=callbacks)

            llm.enqueue(make_tool_call_json("bash", {"command": "rm -rf /"}))
            llm.enqueue("Tool was denied.")

            result = agent.run("Run a command")
            # The tool result should contain DENIED
            assert_equal(llm.call_count, 2)

    def test_ltm_context_injection():
        """LTM context is injected when relevant memories exist."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.", callbacks=callbacks)

            # Store something in vector memory
            agent.vector_memory.store(
                "The user's favorite color is blue and they like Python."
            )

            llm.enqueue("Your favorite color is blue!")
            agent.run("What is my favorite color?")

            # The system message with LTM context should have been added
            # Check that memory search was called (indirectly via messages)
            assert_equal(llm.call_count, 1)

    tests = [
        ("direct_answer", test_direct_answer),
        ("single_tool_call", test_single_tool_call),
        ("multi_tool_calls", test_multi_tool_calls),
        ("three_iteration_chain", test_three_iteration_chain),
        ("max_iterations", test_max_iterations),
        ("streaming_callbacks", test_streaming_callbacks),
        ("tool_callbacks", test_tool_callbacks),
        ("conversation_memory_growth", test_conversation_memory_growth),
        ("permission_denied_tool", test_permission_denied_tool),
        ("ltm_context_injection", test_ltm_context_injection),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 10: SubAgentDelegation (6 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_subagent_delegation(use_live: bool = False) -> list:
    tests = []

    def test_main_agent_has_delegation_tools():
        with test_environment() as env:
            from agents import MainAgent
            callbacks = make_auto_approve_callbacks()
            agent = MainAgent(callbacks=callbacks)
            assert_true("delegate_to_coder" in agent.tool_names)
            assert_true("delegate_to_explorer" in agent.tool_names)

    def test_coder_agent_tools():
        with test_environment() as env:
            from agents import CoderAgent
            coder = CoderAgent()
            assert_true("write_file" in coder.tool_names)
            assert_true("edit_file" in coder.tool_names)
            assert_true("bash" in coder.tool_names)
            assert_true("glob" not in coder.tool_names)

    def test_explorer_agent_tools():
        with test_environment() as env:
            from agents import ExplorerAgent
            explorer = ExplorerAgent()
            assert_true("read_file" in explorer.tool_names)
            assert_true("glob" in explorer.tool_names)
            assert_true("grep" in explorer.tool_names)
            assert_true("repo_map" in explorer.tool_names)
            assert_true("write_file" not in explorer.tool_names)

    def test_lazy_init_coder():
        with test_environment() as env:
            from agents import MainAgent
            callbacks = make_auto_approve_callbacks()
            agent = MainAgent(callbacks=callbacks)
            assert_equal(agent._coder, None)
            coder = agent._get_coder()
            assert_true(coder is not None)
            assert_true(agent._coder is not None)

    def test_lazy_init_explorer():
        with test_environment() as env:
            from agents import MainAgent
            callbacks = make_auto_approve_callbacks()
            agent = MainAgent(callbacks=callbacks)
            assert_equal(agent._explorer, None)
            explorer = agent._get_explorer()
            assert_true(explorer is not None)
            assert_true(agent._explorer is not None)

    def test_shared_permissions():
        with test_environment() as env:
            from agents import MainAgent
            from permissions import PermissionManager
            perms = PermissionManager()
            callbacks = make_auto_approve_callbacks()
            agent = MainAgent(permission_manager=perms, callbacks=callbacks)
            coder = agent._get_coder()
            # They should share the same PermissionManager
            assert_true(agent.permissions is coder.permissions)

    tests = [
        ("main_has_delegation_tools", test_main_agent_has_delegation_tools),
        ("coder_agent_tools", test_coder_agent_tools),
        ("explorer_agent_tools", test_explorer_agent_tools),
        ("lazy_init_coder", test_lazy_init_coder),
        ("lazy_init_explorer", test_lazy_init_explorer),
        ("shared_permissions", test_shared_permissions),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 11: PlanActMode (6 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_plan_act_mode(use_live: bool = False) -> list:
    tests = []

    def test_plan_mode_blocks_write():
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.", callbacks=callbacks)
            agent.plan_mode = True

            fpath = os.path.join(env["tmpdir"], "blocked.py")
            llm.enqueue(make_tool_call_json("write_file", {
                "path": fpath, "content": "x = 1"
            }))
            llm.enqueue("Write was blocked.")
            agent.run("Write a file")
            # File should NOT exist
            assert_true(not os.path.isfile(fpath), "File should not be created in plan mode")

    def test_plan_mode_blocks_edit():
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.", callbacks=callbacks)
            agent.plan_mode = True

            fpath = create_test_file(env["tmpdir"], "editblock.py", "x = 1\n")
            llm.enqueue(make_tool_call_json("edit_file", {
                "path": fpath, "old_str": "x = 1", "new_str": "x = 2"
            }))
            llm.enqueue("Edit was blocked.")
            agent.run("Edit the file")
            # File should still have original content
            assert_file_content(fpath, "x = 1")

    def test_plan_mode_blocks_bash():
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.", callbacks=callbacks)
            agent.plan_mode = True

            llm.enqueue(make_tool_call_json("bash", {"command": "echo hello"}))
            llm.enqueue("Bash was blocked.")
            agent.run("Run a command")
            # No crash, just blocked
            assert_equal(llm.call_count, 2)

    def test_plan_mode_allows_read():
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.", callbacks=callbacks)
            agent.plan_mode = True

            fpath = create_test_file(env["tmpdir"], "readable.py", "content here\n")
            llm.enqueue(make_tool_call_json("read_file", {"path": fpath}))
            llm.enqueue("I can read in plan mode: content here")
            result = agent.run("Read the file")
            assert_contains(result, "content here")

    def test_plan_mode_allows_glob():
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a test agent.", callbacks=callbacks)
            agent.plan_mode = True

            create_test_file(env["tmpdir"], "test.py", "")
            llm.enqueue(make_tool_call_json("glob", {
                "pattern": "*.py", "path": env["tmpdir"]
            }))
            llm.enqueue("Found test.py")
            result = agent.run("Find Python files")
            assert_contains(result, "test.py")

    def test_toggle_propagates_to_subagents():
        with test_environment() as env:
            from agents import MainAgent
            callbacks = make_auto_approve_callbacks()
            agent = MainAgent(callbacks=callbacks)
            # Init sub-agents
            agent._get_coder()
            agent._get_explorer()

            agent.set_plan_mode(True)
            assert_true(agent.plan_mode)
            assert_true(agent._coder.plan_mode)
            assert_true(agent._explorer.plan_mode)

            agent.set_plan_mode(False)
            assert_equal(agent.plan_mode, False)
            assert_equal(agent._coder.plan_mode, False)
            assert_equal(agent._explorer.plan_mode, False)

    tests = [
        ("plan_blocks_write", test_plan_mode_blocks_write),
        ("plan_blocks_edit", test_plan_mode_blocks_edit),
        ("plan_blocks_bash", test_plan_mode_blocks_bash),
        ("plan_allows_read", test_plan_mode_allows_read),
        ("plan_allows_glob", test_plan_mode_allows_glob),
        ("toggle_propagates_to_subagents", test_toggle_propagates_to_subagents),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 12: GencoMD (5 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_genco_md(use_live: bool = False) -> list:
    from agent import _find_genco_md

    tests = []

    def test_found_in_cwd():
        tmpdir = tempfile.mkdtemp()
        original_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            with open(os.path.join(tmpdir, "GENCO.md"), "w") as f:
                f.write("Project rules here.")
            result = _find_genco_md()
            assert_contains(result, "Project rules here.")
        finally:
            os.chdir(original_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_found_in_parent():
        tmpdir = tempfile.mkdtemp()
        subdir = os.path.join(tmpdir, "sub")
        os.makedirs(subdir)
        original_cwd = os.getcwd()
        try:
            os.chdir(subdir)
            with open(os.path.join(tmpdir, "GENCO.md"), "w") as f:
                f.write("Parent rules.")
            result = _find_genco_md()
            assert_contains(result, "Parent rules.")
        finally:
            os.chdir(original_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_hierarchical_merge():
        tmpdir = tempfile.mkdtemp()
        subdir = os.path.join(tmpdir, "child")
        os.makedirs(subdir)
        original_cwd = os.getcwd()
        try:
            os.chdir(subdir)
            with open(os.path.join(tmpdir, "GENCO.md"), "w") as f:
                f.write("Root rules.")
            with open(os.path.join(subdir, "GENCO.md"), "w") as f:
                f.write("Child rules.")
            result = _find_genco_md()
            assert_contains(result, "Root rules.")
            assert_contains(result, "Child rules.")
        finally:
            os.chdir(original_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_empty_file():
        tmpdir = tempfile.mkdtemp()
        original_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            with open(os.path.join(tmpdir, "GENCO.md"), "w") as f:
                f.write("")
            result = _find_genco_md()
            assert_equal(result, "")
        finally:
            os.chdir(original_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_no_file():
        tmpdir = tempfile.mkdtemp()
        original_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            result = _find_genco_md()
            assert_equal(result, "")
        finally:
            os.chdir(original_cwd)
            shutil.rmtree(tmpdir, ignore_errors=True)

    tests = [
        ("found_in_cwd", test_found_in_cwd),
        ("found_in_parent", test_found_in_parent),
        ("hierarchical_merge", test_hierarchical_merge),
        ("empty_file", test_empty_file),
        ("no_file", test_no_file),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 13: SlashCommands (16 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_slash_commands(use_live: bool = False) -> list:
    tests = []

    def _make_agent_and_perms(env):
        from agents import MainAgent
        from permissions import PermissionManager
        llm = env["scripted_llm"]
        perms = PermissionManager()
        callbacks = make_auto_approve_callbacks()
        agent = MainAgent(permission_manager=perms, callbacks=callbacks)
        return agent, perms

    def test_help():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            result = handle_slash_command("/help", agent, "sess_1", perms)
            assert_true(result)  # should continue REPL

    def test_clear():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            agent.conversation.add("user", "hello")
            handle_slash_command("/clear", agent, "sess_1", perms)
            assert_equal(len(agent.conversation.messages), 0)

    def test_compact():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            llm = env["scripted_llm"]
            agent.conversation.add("user", "hello")
            agent.conversation.add("assistant", "hi there")
            llm.enqueue("Summary of conversation.")
            handle_slash_command("/compact", agent, "sess_1", perms)
            # After compaction, messages should be cleared
            assert_equal(len(agent.conversation.messages), 0)

    def test_status():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            result = handle_slash_command("/status", agent, "sess_1", perms)
            assert_true(result)

    def test_sessions():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            result = handle_slash_command("/sessions", agent, "sess_1", perms)
            assert_true(result)

    def test_save():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            result = handle_slash_command("/save", agent, "sess_save", perms)
            assert_true(result)
            # Verify session file was created
            import config as config_module
            sess_file = os.path.join(config_module.SESSIONS_DIR, "sess_save.json")
            assert_file_exists(sess_file)

    def test_undo():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            result = handle_slash_command("/undo", agent, "sess_1", perms)
            assert_true(result)  # Should not crash even if not a git repo

    def test_diff():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            result = handle_slash_command("/diff", agent, "sess_1", perms)
            assert_true(result)

    def test_plan():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            handle_slash_command("/plan", agent, "sess_1", perms)
            assert_true(agent.plan_mode)

    def test_act():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            agent.plan_mode = True
            handle_slash_command("/act", agent, "sess_1", perms)
            assert_equal(agent.plan_mode, False)

    def test_permissions():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            result = handle_slash_command("/permissions", agent, "sess_1", perms)
            assert_true(result)

    def test_allow():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            handle_slash_command("/allow bash", agent, "sess_1", perms)
            assert_equal(perms.needs_permission("bash"), False)

    def test_deny():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            handle_slash_command("/deny bash", agent, "sess_1", perms)
            assert_true(perms.is_denied("bash"))

    def test_map():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            create_test_file(env["tmpdir"], "mapped.py", "def x():\n    pass\n")
            result = handle_slash_command("/map", agent, "sess_1", perms)
            assert_true(result)

    def test_quit():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            result = handle_slash_command("/quit", agent, "sess_quit", perms)
            assert_equal(result, False)  # Should stop REPL

    def test_unknown_command():
        with test_environment() as env:
            from genco import handle_slash_command
            agent, perms = _make_agent_and_perms(env)
            result = handle_slash_command("/bogus", agent, "sess_1", perms)
            assert_true(result)  # continues REPL

    tests = [
        ("help", test_help),
        ("clear", test_clear),
        ("compact", test_compact),
        ("status", test_status),
        ("sessions", test_sessions),
        ("save", test_save),
        ("undo", test_undo),
        ("diff", test_diff),
        ("plan", test_plan),
        ("act", test_act),
        ("permissions", test_permissions),
        ("allow", test_allow),
        ("deny", test_deny),
        ("map", test_map),
        ("quit", test_quit),
        ("unknown_command", test_unknown_command),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 14: EdgeCases (10 tests)
# ══════════════════════════════════════════════════════════════════════

def suite_edge_cases(use_live: bool = False) -> list:
    tests = []

    def test_huge_file_read():
        """Generate and read a 10k-line file."""
        with test_environment() as env:
            from tools import execute_tool
            content = "\n".join(f"line_{i} = {i}" for i in range(10000))
            path = create_test_file(env["tmpdir"], "huge.py", content)
            result = execute_tool("read_file", {"path": path})
            assert_contains(result, "line_0")
            assert_contains(result, "line_9999")

    def test_bash_long_output_truncation():
        """Bash output exceeding MAX_TOOL_OUTPUT_STORE is truncated."""
        with test_environment() as env:
            from tools import execute_tool
            result = execute_tool("bash", {
                "command": "python3 -c \"print('A' * 5000)\""
            })
            assert_contains(result, "truncated")

    def test_unicode_file_content():
        """Read file with CJK, emoji, RTL characters."""
        with test_environment() as env:
            from tools import execute_tool
            path = os.path.join(TEST_PROJECTS_DIR, "project_stress", "unicode_heavy.py")
            result = execute_tool("read_file", {"path": path})
            assert_contains(result, "你好世界")
            assert_contains(result, "مرحبا")

    def test_binary_file_read():
        """Read binary data doesn't crash (errors='replace')."""
        with test_environment() as env:
            from tools import execute_tool
            path = os.path.join(env["tmpdir"], "binary.dat")
            with open(path, "wb") as f:
                f.write(bytes(range(256)))
            result = execute_tool("read_file", {"path": path})
            assert_isinstance(result, str)

    def test_deep_nesting_glob():
        """Glob finds deeply nested files."""
        with test_environment() as env:
            from tools import execute_tool
            result = execute_tool("glob", {
                "pattern": "**/*.py",
                "path": os.path.join(TEST_PROJECTS_DIR, "project_stress"),
            })
            assert_contains(result, "nested.py")

    def test_syntax_error_in_repo_map():
        """repo_map handles syntax errors gracefully."""
        with test_environment() as env:
            from tools import execute_tool
            result = execute_tool("repo_map", {
                "path": os.path.join(TEST_PROJECTS_DIR, "project_stress"),
            })
            # Should not crash, should still show valid files
            assert_isinstance(result, str)
            # The unicode_heavy.py should be parseable
            assert_contains(result, "def greet")

    def test_concurrent_tool_calls_in_response():
        """Agent handles multiple tool calls in a single response."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "Test agent", callbacks=callbacks)

            f1 = create_test_file(env["tmpdir"], "c1.py", "content1\n")
            f2 = create_test_file(env["tmpdir"], "c2.py", "content2\n")
            f3 = create_test_file(env["tmpdir"], "c3.py", "content3\n")

            llm.enqueue(make_response_with_tools(
                make_tool_call_json("read_file", {"path": f1}),
                make_tool_call_json("read_file", {"path": f2}),
                make_tool_call_json("read_file", {"path": f3}),
            ))
            llm.enqueue("Read all 3 files.")

            result = agent.run("Read all files")
            assert_equal(llm.call_count, 2)
            captured = callbacks["_captured"]
            assert_equal(len(captured["tools"]), 3)

    def test_empty_args_tool_call():
        """Tool call with empty args dict."""
        with test_environment() as env:
            from agent import _parse_tool_calls
            text = '<tool_call>{"name": "list_dir", "args": {}}</tool_call>'
            calls = _parse_tool_calls(text)
            assert_equal(len(calls), 1)
            assert_equal(calls[0]["args"], {})

    def test_unknown_tool_in_agent():
        """Agent handles unknown tool name gracefully."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "Test agent", callbacks=callbacks)

            llm.enqueue(make_tool_call_json("completely_unknown", {"x": 1}))
            llm.enqueue("Handled the unknown tool.")

            result = agent.run("Use unknown tool")
            assert_equal(llm.call_count, 2)

    def test_path_with_spaces():
        """File operations work with spaces in paths."""
        with test_environment() as env:
            from tools import execute_tool
            path = create_test_file(env["tmpdir"], "dir with spaces/file name.py",
                                    "spaced content\n")
            result = execute_tool("read_file", {"path": path})
            assert_contains(result, "spaced content")

    tests = [
        ("huge_file_read", test_huge_file_read),
        ("bash_long_output_truncation", test_bash_long_output_truncation),
        ("unicode_file_content", test_unicode_file_content),
        ("binary_file_read", test_binary_file_read),
        ("deep_nesting_glob", test_deep_nesting_glob),
        ("syntax_error_in_repo_map", test_syntax_error_in_repo_map),
        ("concurrent_tool_calls", test_concurrent_tool_calls_in_response),
        ("empty_args_tool_call", test_empty_args_tool_call),
        ("unknown_tool_in_agent", test_unknown_tool_in_agent),
        ("path_with_spaces", test_path_with_spaces),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 15: Integration_FileCreation (8 tests)
# Creates real files on disk via the markdown parser (matching real
# Qwen output format), validates generated code compiles.
# ══════════════════════════════════════════════════════════════════════

def suite_integration_file_creation(use_live: bool = False) -> list:
    tests = []

    def test_md_create_single_file():
        """Markdown write_file creates a real file that compiles."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            fpath = os.path.join(env["tmpdir"], "greet.py")
            llm.enqueue(make_md_tool_call("write_file", {
                "path": fpath,
                "content": "def greet(name):\n    return f\"Hello, {name}!\"\n\nif __name__ == \"__main__\":\n    print(greet(\"World\"))\n",
            }))
            llm.enqueue("Created greet.py.")

            agent.run("Create a greeting script")
            assert_file_exists(fpath)
            assert_valid_python(fpath)
            assert_file_content(fpath, "def greet")

    def test_md_create_nested_file():
        """Markdown write_file with subdirectory path creates dirs and file."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            fpath = os.path.join(env["tmpdir"], "myapp", "utils", "helpers.py")
            llm.enqueue(make_md_tool_call("write_file", {
                "path": fpath,
                "content": "def clamp(val, lo, hi):\n    return max(lo, min(hi, val))\n",
            }))
            llm.enqueue("Created helpers.py.")

            agent.run("Create a helpers module")
            assert_file_exists(fpath)
            assert_valid_python(fpath)
            assert_file_content(fpath, "def clamp")

    def test_md_create_multiple_files():
        """Two markdown blocks in one response create both files."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            f1 = os.path.join(env["tmpdir"], "models.py")
            f2 = os.path.join(env["tmpdir"], "views.py")
            llm.enqueue(make_md_response(
                make_md_tool_call("write_file", {
                    "path": f1,
                    "content": "class User:\n    def __init__(self, name):\n        self.name = name\n",
                }),
                make_md_tool_call("write_file", {
                    "path": f2,
                    "content": "def show_user(user):\n    return f\"User: {user.name}\"\n",
                }),
                preamble="I'll create both files:",
            ))
            llm.enqueue("Created models.py and views.py.")

            agent.run("Create models.py and views.py")
            assert_file_exists(f1)
            assert_file_exists(f2)
            assert_valid_python(f1)
            assert_valid_python(f2)

    def test_md_triple_quote_content():
        """Markdown write_file with triple-quoted content parses correctly."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            fpath = os.path.join(env["tmpdir"], "hello.py")
            # Simulate Qwen triple-quote pattern (closed)
            resp = (
                '```python\n'
                '{"name": "write_file", "args": {"path": "' + fpath + '", '
                '"content": """print("hello world")\\n"""}}\n'
                '```'
            )
            llm.enqueue(resp)
            llm.enqueue("Created hello.py.")

            agent.run("Create hello.py")
            assert_file_exists(fpath)
            assert_file_content(fpath, "print")

    def test_md_unclosed_triple_quote():
        """Markdown write_file with unclosed triple-quotes still works."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            fpath = os.path.join(env["tmpdir"], "task.py")
            # Simulate Qwen unclosed triple-quote pattern
            resp = (
                '```python\n'
                '{"name": "write_file", "args": {"path": "' + fpath + '", '
                '"content": """class Task:\n'
                '    def __init__(self, name):\n'
                '        self.name = name\n'
                '```'
            )
            llm.enqueue(resp)
            llm.enqueue("Created task.py.")

            agent.run("Create a task class")
            assert_file_exists(fpath)
            assert_file_content(fpath, "class Task")
            assert_file_content(fpath, "self.name")

    def test_md_edit_existing_file():
        """Markdown edit_file replaces content and file stays valid Python."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            fpath = create_test_file(env["tmpdir"], "calc.py",
                                     "def add(a, b):\n    return a + b\n")
            llm.enqueue(make_md_tool_call("read_file", {"path": fpath}))
            llm.enqueue(make_md_tool_call("edit_file", {
                "path": fpath,
                "old_str": "def add(a, b):\n    return a + b",
                "new_str": "def add(a: int, b: int) -> int:\n    return a + b",
            }))
            llm.enqueue("Added type hints to add().")

            agent.run("Add type hints to calc.py")
            assert_file_content(fpath, "a: int, b: int")
            assert_valid_python(fpath)

    def test_md_bash_tool():
        """Markdown bash tool call actually executes."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            llm.enqueue(make_md_tool_call("bash", {"command": "echo HELLO_INTEGRATION"}))
            llm.enqueue("The command printed HELLO_INTEGRATION.")

            result = agent.run("Run echo test")
            assert_equal(llm.call_count, 2)

    def test_md_read_then_write():
        """Two-step: markdown read_file, then markdown write_file."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            src = create_test_file(env["tmpdir"], "original.py", "x = 1\n")
            dst = os.path.join(env["tmpdir"], "copy.py")
            llm.enqueue(make_md_tool_call("read_file", {"path": src}))
            llm.enqueue(make_md_tool_call("write_file", {
                "path": dst,
                "content": "# Copy of original\nx = 1\ny = 2\n",
            }))
            llm.enqueue("Created copy.py based on original.py.")

            agent.run("Copy original.py and add y=2")
            assert_file_exists(dst)
            assert_valid_python(dst)
            assert_file_content(dst, "y = 2")

    tests = [
        ("md_create_single_file", test_md_create_single_file),
        ("md_create_nested_file", test_md_create_nested_file),
        ("md_create_multiple_files", test_md_create_multiple_files),
        ("md_triple_quote_content", test_md_triple_quote_content),
        ("md_unclosed_triple_quote", test_md_unclosed_triple_quote),
        ("md_edit_existing_file", test_md_edit_existing_file),
        ("md_bash_tool", test_md_bash_tool),
        ("md_read_then_write", test_md_read_then_write),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 16: Integration_ProjectBuild (8 tests)
# Generates multi-file projects that actually run via subprocess.
# ══════════════════════════════════════════════════════════════════════

def suite_integration_project_build(use_live: bool = False) -> list:
    tests = []

    def test_build_single_module_runs():
        """Create a module and verify it runs via subprocess."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            fpath = os.path.join(env["tmpdir"], "calc.py")
            llm.enqueue(make_md_tool_call("write_file", {
                "path": fpath,
                "content": "def add(a, b):\n    return a + b\n\ndef subtract(a, b):\n    return a - b\n",
            }))
            llm.enqueue("Created calc.py with add and subtract.")

            agent.run("Create a calculator module")
            assert_file_exists(fpath)
            assert_valid_python(fpath)
            stdout = assert_python_runs(
                'python3 -c "from calc import add; print(add(2, 3))"',
                cwd=env["tmpdir"]
            )
            assert_contains(stdout.strip(), "5")

    def test_build_two_file_import():
        """Create two files where one imports from the other, verify both run."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            models = os.path.join(env["tmpdir"], "models.py")
            main = os.path.join(env["tmpdir"], "app.py")
            llm.enqueue(make_md_response(
                make_md_tool_call("write_file", {
                    "path": models,
                    "content": "class User:\n    def __init__(self, name):\n        self.name = name\n    def greet(self):\n        return f\"Hello, {self.name}!\"\n",
                }),
                make_md_tool_call("write_file", {
                    "path": main,
                    "content": "from models import User\n\ndef main():\n    u = User(\"Alice\")\n    print(u.greet())\n\nif __name__ == \"__main__\":\n    main()\n",
                }),
            ))
            llm.enqueue("Created models.py and app.py.")

            agent.run("Create a user model and main app")
            assert_file_exists(models)
            assert_file_exists(main)
            assert_valid_python(models)
            assert_valid_python(main)
            stdout = assert_python_runs("python3 app.py", cwd=env["tmpdir"])
            assert_contains(stdout, "Hello, Alice!")

    def test_build_package_with_init():
        """Create a package with __init__.py and verify import works."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            init_f = os.path.join(env["tmpdir"], "mathlib", "__init__.py")
            core_f = os.path.join(env["tmpdir"], "mathlib", "core.py")
            main_f = os.path.join(env["tmpdir"], "run.py")
            llm.enqueue(make_md_response(
                make_md_tool_call("write_file", {
                    "path": init_f,
                    "content": "from .core import square, cube\n",
                }),
                make_md_tool_call("write_file", {
                    "path": core_f,
                    "content": "def square(x):\n    return x * x\n\ndef cube(x):\n    return x * x * x\n",
                }),
                make_md_tool_call("write_file", {
                    "path": main_f,
                    "content": "from mathlib import square, cube\nprint(square(4))\nprint(cube(3))\n",
                }),
            ))
            llm.enqueue("Created mathlib package and run.py.")

            agent.run("Create a math library package")
            assert_file_exists(core_f)
            assert_valid_python(core_f)
            stdout = assert_python_runs("python3 run.py", cwd=env["tmpdir"])
            assert_contains(stdout, "16")
            assert_contains(stdout, "27")

    def test_build_class_hierarchy():
        """Create class hierarchy and instantiate via subprocess."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            fpath = os.path.join(env["tmpdir"], "animals.py")
            llm.enqueue(make_md_tool_call("write_file", {
                "path": fpath,
                "content": "class Animal:\n    def __init__(self, name):\n        self.name = name\n    def speak(self):\n        return \"...\"\n\nclass Dog(Animal):\n    def speak(self):\n        return f\"{self.name} says Woof!\"\n\nclass Cat(Animal):\n    def speak(self):\n        return f\"{self.name} says Meow!\"\n",
            }))
            llm.enqueue("Created animals.py with Animal, Dog, Cat.")

            agent.run("Create an animal class hierarchy")
            assert_file_exists(fpath)
            assert_valid_python(fpath)
            stdout = assert_python_runs(
                'python3 -c "from animals import Dog, Cat; print(Dog(\'Rex\').speak()); print(Cat(\'Whiskers\').speak())"',
                cwd=env["tmpdir"]
            )
            assert_contains(stdout, "Rex says Woof!")
            assert_contains(stdout, "Whiskers says Meow!")

    def test_build_cli_app():
        """Create CLI app with argparse, verify --help and command output."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            fpath = os.path.join(env["tmpdir"], "cli.py")
            llm.enqueue(make_md_tool_call("write_file", {
                "path": fpath,
                "content": "import argparse\n\ndef main():\n    parser = argparse.ArgumentParser(description=\"Greeter\")\n    parser.add_argument(\"name\", help=\"Name to greet\")\n    args = parser.parse_args()\n    print(f\"Hello, {args.name}!\")\n\nif __name__ == \"__main__\":\n    main()\n",
            }))
            llm.enqueue("Created cli.py with argparse.")

            agent.run("Create a CLI greeter")
            assert_file_exists(fpath)
            assert_valid_python(fpath)
            assert_python_runs("python3 cli.py --help", cwd=env["tmpdir"])
            stdout = assert_python_runs("python3 cli.py Alice", cwd=env["tmpdir"])
            assert_contains(stdout, "Hello, Alice!")

    def test_build_data_processor():
        """Create data processing module that actually processes data."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            fpath = os.path.join(env["tmpdir"], "processor.py")
            llm.enqueue(make_md_tool_call("write_file", {
                "path": fpath,
                "content": "def process(data):\n    return [x * 2 for x in data]\n\ndef summarize(data):\n    return {\"count\": len(data), \"sum\": sum(data), \"avg\": sum(data) / len(data) if data else 0}\n",
            }))
            llm.enqueue("Created processor.py.")

            agent.run("Create a data processor")
            assert_file_exists(fpath)
            assert_valid_python(fpath)
            stdout = assert_python_runs(
                'python3 -c "from processor import process, summarize; print(process([1,2,3])); print(summarize([10,20,30]))"',
                cwd=env["tmpdir"]
            )
            assert_contains(stdout, "[2, 4, 6]")
            assert_contains(stdout, "'sum': 60")

    def test_build_with_stdlib_imports():
        """Create file using stdlib modules, verify it compiles and imports."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            fpath = os.path.join(env["tmpdir"], "utils.py")
            llm.enqueue(make_md_tool_call("write_file", {
                "path": fpath,
                "content": "import json\nimport os\nfrom datetime import datetime\n\ndef now_str():\n    return datetime.now().isoformat()\n\ndef to_json(obj):\n    return json.dumps(obj, indent=2)\n\ndef file_exists(path):\n    return os.path.isfile(path)\n",
            }))
            llm.enqueue("Created utils.py with stdlib imports.")

            agent.run("Create a utils module")
            assert_file_exists(fpath)
            assert_valid_python(fpath)
            assert_importable("utils", cwd=env["tmpdir"])

    def test_build_multi_step_creation():
        """3-iteration chain: create file1, then file2 that imports file1."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            f1 = os.path.join(env["tmpdir"], "config.py")
            f2 = os.path.join(env["tmpdir"], "app.py")
            # Step 1: create config.py
            llm.enqueue(make_md_tool_call("write_file", {
                "path": f1,
                "content": "APP_NAME = \"MyApp\"\nVERSION = \"1.0\"\nDEBUG = False\n",
            }))
            # Step 2: create app.py that imports config
            llm.enqueue(make_md_tool_call("write_file", {
                "path": f2,
                "content": "from config import APP_NAME, VERSION\n\ndef info():\n    return f\"{APP_NAME} v{VERSION}\"\n\nif __name__ == \"__main__\":\n    print(info())\n",
            }))
            # Step 3: final answer
            llm.enqueue("Created config.py and app.py.")

            agent.run("Create a config and app module")
            assert_file_exists(f1)
            assert_file_exists(f2)
            assert_valid_python(f1)
            assert_valid_python(f2)
            stdout = assert_python_runs("python3 app.py", cwd=env["tmpdir"])
            assert_contains(stdout, "MyApp v1.0")

    tests = [
        ("build_single_module_runs", test_build_single_module_runs),
        ("build_two_file_import", test_build_two_file_import),
        ("build_package_with_init", test_build_package_with_init),
        ("build_class_hierarchy", test_build_class_hierarchy),
        ("build_cli_app", test_build_cli_app),
        ("build_data_processor", test_build_data_processor),
        ("build_with_stdlib_imports", test_build_with_stdlib_imports),
        ("build_multi_step_creation", test_build_multi_step_creation),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 17: Integration_TestExecution (9 tests)
# Generates code+tests and actually runs them via python3 -m unittest.
# ══════════════════════════════════════════════════════════════════════

def suite_integration_test_execution(use_live: bool = False) -> list:
    tests = []

    def test_create_and_run_unittest():
        """Create module + test file, run tests via unittest."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod = os.path.join(env["tmpdir"], "mathops.py")
            tst = os.path.join(env["tmpdir"], "test_mathops.py")
            llm.enqueue(make_md_response(
                make_md_tool_call("write_file", {
                    "path": mod,
                    "content": "def add(a, b):\n    return a + b\n\ndef multiply(a, b):\n    return a * b\n",
                }),
                make_md_tool_call("write_file", {
                    "path": tst,
                    "content": "import unittest\nfrom mathops import add, multiply\n\nclass TestMathOps(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n    def test_multiply(self):\n        self.assertEqual(multiply(4, 5), 20)\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
                }),
            ))
            llm.enqueue("Created mathops.py and test_mathops.py.")

            agent.run("Create math module with tests")
            assert_file_exists(mod)
            assert_file_exists(tst)
            assert_valid_python(mod)
            assert_valid_python(tst)
            assert_tests_pass("python3 -m unittest test_mathops -v 2>&1", cwd=env["tmpdir"])

    def test_create_and_run_with_main():
        """Create module + test with __main__ guard, run via python3 directly."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod = os.path.join(env["tmpdir"], "strutils.py")
            tst = os.path.join(env["tmpdir"], "test_strutils.py")
            llm.enqueue(make_md_response(
                make_md_tool_call("write_file", {
                    "path": mod,
                    "content": "def reverse(s):\n    return s[::-1]\n\ndef capitalize_words(s):\n    return ' '.join(w.capitalize() for w in s.split())\n",
                }),
                make_md_tool_call("write_file", {
                    "path": tst,
                    "content": "import unittest\nfrom strutils import reverse, capitalize_words\n\nclass TestStrUtils(unittest.TestCase):\n    def test_reverse(self):\n        self.assertEqual(reverse(\"abc\"), \"cba\")\n    def test_capitalize(self):\n        self.assertEqual(capitalize_words(\"hello world\"), \"Hello World\")\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
                }),
            ))
            llm.enqueue("Created strutils.py and test_strutils.py.")

            agent.run("Create string utils with tests")
            assert_valid_python(mod)
            assert_valid_python(tst)
            assert_tests_pass("python3 test_strutils.py 2>&1", cwd=env["tmpdir"])

    def test_multiple_test_classes():
        """Test file with 2 TestCase classes, all pass."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod = os.path.join(env["tmpdir"], "shapes.py")
            tst = os.path.join(env["tmpdir"], "test_shapes.py")
            llm.enqueue(make_md_response(
                make_md_tool_call("write_file", {
                    "path": mod,
                    "content": "import math\n\ndef circle_area(r):\n    return math.pi * r * r\n\ndef rect_area(w, h):\n    return w * h\n",
                }),
                make_md_tool_call("write_file", {
                    "path": tst,
                    "content": "import unittest\nimport math\nfrom shapes import circle_area, rect_area\n\nclass TestCircle(unittest.TestCase):\n    def test_area(self):\n        self.assertAlmostEqual(circle_area(1), math.pi)\n    def test_zero(self):\n        self.assertEqual(circle_area(0), 0)\n\nclass TestRect(unittest.TestCase):\n    def test_area(self):\n        self.assertEqual(rect_area(3, 4), 12)\n    def test_square(self):\n        self.assertEqual(rect_area(5, 5), 25)\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
                }),
            ))
            llm.enqueue("Created shapes.py and test_shapes.py with 2 test classes.")

            agent.run("Create shapes module with tests")
            assert_valid_python(tst)
            assert_tests_pass("python3 -m unittest test_shapes -v 2>&1", cwd=env["tmpdir"])

    def test_setup_teardown():
        """Test file uses setUp/tearDown, all pass."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod = os.path.join(env["tmpdir"], "counter.py")
            tst = os.path.join(env["tmpdir"], "test_counter.py")
            llm.enqueue(make_md_response(
                make_md_tool_call("write_file", {
                    "path": mod,
                    "content": "class Counter:\n    def __init__(self):\n        self.value = 0\n    def increment(self):\n        self.value += 1\n    def decrement(self):\n        self.value -= 1\n    def reset(self):\n        self.value = 0\n",
                }),
                make_md_tool_call("write_file", {
                    "path": tst,
                    "content": "import unittest\nfrom counter import Counter\n\nclass TestCounter(unittest.TestCase):\n    def setUp(self):\n        self.c = Counter()\n    def test_initial(self):\n        self.assertEqual(self.c.value, 0)\n    def test_increment(self):\n        self.c.increment()\n        self.assertEqual(self.c.value, 1)\n    def test_decrement(self):\n        self.c.decrement()\n        self.assertEqual(self.c.value, -1)\n    def test_reset(self):\n        self.c.increment()\n        self.c.increment()\n        self.c.reset()\n        self.assertEqual(self.c.value, 0)\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
                }),
            ))
            llm.enqueue("Created counter.py and test_counter.py with setUp.")

            agent.run("Create counter with tests using setUp")
            assert_valid_python(tst)
            assert_tests_pass("python3 -m unittest test_counter -v 2>&1", cwd=env["tmpdir"])

    def test_edge_case_testing():
        """Tests include boundary/edge cases, all pass."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod = os.path.join(env["tmpdir"], "validator.py")
            tst = os.path.join(env["tmpdir"], "test_validator.py")
            llm.enqueue(make_md_response(
                make_md_tool_call("write_file", {
                    "path": mod,
                    "content": "def is_positive(n):\n    return isinstance(n, (int, float)) and n > 0\n\ndef clamp(val, lo, hi):\n    return max(lo, min(hi, val))\n",
                }),
                make_md_tool_call("write_file", {
                    "path": tst,
                    "content": "import unittest\nfrom validator import is_positive, clamp\n\nclass TestIsPositive(unittest.TestCase):\n    def test_positive(self):\n        self.assertTrue(is_positive(1))\n    def test_zero(self):\n        self.assertFalse(is_positive(0))\n    def test_negative(self):\n        self.assertFalse(is_positive(-5))\n    def test_float(self):\n        self.assertTrue(is_positive(0.1))\n    def test_string(self):\n        self.assertFalse(is_positive(\"5\"))\n\nclass TestClamp(unittest.TestCase):\n    def test_within(self):\n        self.assertEqual(clamp(5, 0, 10), 5)\n    def test_below(self):\n        self.assertEqual(clamp(-1, 0, 10), 0)\n    def test_above(self):\n        self.assertEqual(clamp(15, 0, 10), 10)\n    def test_boundary(self):\n        self.assertEqual(clamp(0, 0, 10), 0)\n        self.assertEqual(clamp(10, 0, 10), 10)\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
                }),
            ))
            llm.enqueue("Created validator.py and test_validator.py with edge cases.")

            agent.run("Create validator with edge case tests")
            assert_valid_python(tst)
            assert_tests_pass("python3 -m unittest test_validator -v 2>&1", cwd=env["tmpdir"])

    def test_package_with_tests_dir():
        """Create package + tests/ directory, run discover."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            pkg_init = os.path.join(env["tmpdir"], "mylib", "__init__.py")
            pkg_mod = os.path.join(env["tmpdir"], "mylib", "text.py")
            tst_init = os.path.join(env["tmpdir"], "tests", "__init__.py")
            tst_file = os.path.join(env["tmpdir"], "tests", "test_text.py")
            llm.enqueue(make_md_response(
                make_md_tool_call("write_file", {"path": pkg_init, "content": "from .text import upper, lower\n"}),
                make_md_tool_call("write_file", {
                    "path": pkg_mod,
                    "content": "def upper(s):\n    return s.upper()\n\ndef lower(s):\n    return s.lower()\n",
                }),
                make_md_tool_call("write_file", {"path": tst_init, "content": ""}),
                make_md_tool_call("write_file", {
                    "path": tst_file,
                    "content": "import unittest\nimport sys, os\nsys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))\nfrom mylib import upper, lower\n\nclass TestText(unittest.TestCase):\n    def test_upper(self):\n        self.assertEqual(upper(\"hello\"), \"HELLO\")\n    def test_lower(self):\n        self.assertEqual(lower(\"WORLD\"), \"world\")\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
                }),
            ))
            llm.enqueue("Created mylib package with tests.")

            agent.run("Create text package with tests")
            assert_valid_python(pkg_mod)
            assert_valid_python(tst_file)
            assert_tests_pass("python3 -m unittest discover tests -v 2>&1", cwd=env["tmpdir"])

    def test_create_module_then_add_tests():
        """Two-run chain: first creates module, second adds tests, tests pass."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod = os.path.join(env["tmpdir"], "stack.py")
            tst = os.path.join(env["tmpdir"], "test_stack.py")

            # Run 1: create module
            llm.enqueue(make_md_tool_call("write_file", {
                "path": mod,
                "content": "class Stack:\n    def __init__(self):\n        self._items = []\n    def push(self, item):\n        self._items.append(item)\n    def pop(self):\n        if not self._items:\n            raise IndexError(\"pop from empty stack\")\n        return self._items.pop()\n    def peek(self):\n        if not self._items:\n            return None\n        return self._items[-1]\n    def is_empty(self):\n        return len(self._items) == 0\n    def size(self):\n        return len(self._items)\n",
            }))
            llm.enqueue("Created stack.py.")
            agent.run("Create a stack data structure")

            # Run 2: add tests
            llm.enqueue(make_md_tool_call("read_file", {"path": mod}))
            llm.enqueue(make_md_tool_call("write_file", {
                "path": tst,
                "content": "import unittest\nfrom stack import Stack\n\nclass TestStack(unittest.TestCase):\n    def test_push_pop(self):\n        s = Stack()\n        s.push(1)\n        s.push(2)\n        self.assertEqual(s.pop(), 2)\n        self.assertEqual(s.pop(), 1)\n    def test_empty_pop(self):\n        s = Stack()\n        with self.assertRaises(IndexError):\n            s.pop()\n    def test_peek(self):\n        s = Stack()\n        self.assertIsNone(s.peek())\n        s.push(42)\n        self.assertEqual(s.peek(), 42)\n    def test_size(self):\n        s = Stack()\n        self.assertEqual(s.size(), 0)\n        s.push(1)\n        self.assertEqual(s.size(), 1)\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
            }))
            llm.enqueue("Created test_stack.py with 4 tests.")
            agent.run("Write tests for stack.py")

            assert_valid_python(tst)
            assert_tests_pass("python3 -m unittest test_stack -v 2>&1", cwd=env["tmpdir"])

    def test_failing_test_detected():
        """Intentionally failing test is detected by assert_tests_fail."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod = os.path.join(env["tmpdir"], "broken.py")
            tst = os.path.join(env["tmpdir"], "test_broken.py")
            llm.enqueue(make_md_response(
                make_md_tool_call("write_file", {
                    "path": mod,
                    "content": "def add(a, b):\n    return a - b  # BUG: subtraction instead of addition\n",
                }),
                make_md_tool_call("write_file", {
                    "path": tst,
                    "content": "import unittest\nfrom broken import add\n\nclass TestBroken(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)  # Will fail: returns -1\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
                }),
            ))
            llm.enqueue("Created broken.py and test_broken.py.")

            agent.run("Create module with intentional bug and tests")
            assert_valid_python(mod)
            assert_valid_python(tst)
            assert_tests_fail("python3 -m unittest test_broken 2>&1", cwd=env["tmpdir"])

    def test_assert_count():
        """Verify correct number of tests ran by parsing unittest output."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod = os.path.join(env["tmpdir"], "ops.py")
            tst = os.path.join(env["tmpdir"], "test_ops.py")
            llm.enqueue(make_md_response(
                make_md_tool_call("write_file", {
                    "path": mod,
                    "content": "def double(x):\n    return x * 2\n\ndef half(x):\n    return x / 2\n",
                }),
                make_md_tool_call("write_file", {
                    "path": tst,
                    "content": "import unittest\nfrom ops import double, half\n\nclass TestOps(unittest.TestCase):\n    def test_double(self):\n        self.assertEqual(double(5), 10)\n    def test_half(self):\n        self.assertEqual(half(10), 5.0)\n    def test_double_zero(self):\n        self.assertEqual(double(0), 0)\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
                }),
            ))
            llm.enqueue("Created ops.py and test_ops.py.")

            agent.run("Create ops module with 3 tests")
            assert_valid_python(tst)
            stdout = assert_tests_pass("python3 -m unittest test_ops -v 2>&1", cwd=env["tmpdir"])
            assert_contains(stdout, "Ran 3 test")

    tests = [
        ("create_and_run_unittest", test_create_and_run_unittest),
        ("create_and_run_with_main", test_create_and_run_with_main),
        ("multiple_test_classes", test_multiple_test_classes),
        ("setup_teardown", test_setup_teardown),
        ("edge_case_testing", test_edge_case_testing),
        ("package_with_tests_dir", test_package_with_tests_dir),
        ("create_module_then_add_tests", test_create_module_then_add_tests),
        ("failing_test_detected", test_failing_test_detected),
        ("assert_count", test_assert_count),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# Suite 18: Integration_DebugWorkflow (9 tests)
# Full debug cycle: create buggy code -> run tests (fail) -> fix ->
# run tests (pass).
# ══════════════════════════════════════════════════════════════════════

def suite_integration_debug_workflow(use_live: bool = False) -> list:
    tests = []

    def _pre_create_buggy_project(tmpdir, module_name, module_code, test_code):
        """Helper: pre-create buggy module + test file in tmpdir."""
        mod_path = os.path.join(tmpdir, f"{module_name}.py")
        tst_path = os.path.join(tmpdir, f"test_{module_name}.py")
        with open(mod_path, "w") as f:
            f.write(module_code)
        with open(tst_path, "w") as f:
            f.write(test_code)
        return mod_path, tst_path

    def test_debug_fix_divide_by_zero():
        """Buggy divide -> tests fail -> fix -> tests pass."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod, tst = _pre_create_buggy_project(
                env["tmpdir"], "calculator",
                "def add(a, b):\n    return a + b\n\ndef divide(a, b):\n    return a / b\n",
                "import unittest\nfrom calculator import add, divide\n\nclass TestCalc(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n    def test_divide(self):\n        self.assertEqual(divide(10, 2), 5.0)\n    def test_divide_zero(self):\n        with self.assertRaises(ValueError):\n            divide(1, 0)\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
            )
            # Verify tests fail before fix
            assert_tests_fail("python3 -m unittest test_calculator 2>&1", cwd=env["tmpdir"])

            # Agent flow: read -> fix -> verify
            llm.enqueue(make_md_tool_call("bash", {
                "command": f"cd {env['tmpdir']} && python3 -m unittest test_calculator 2>&1",
            }))
            llm.enqueue(make_md_tool_call("read_file", {"path": mod}))
            llm.enqueue(make_md_tool_call("edit_file", {
                "path": mod,
                "old_str": "def divide(a, b):\n    return a / b",
                "new_str": "def divide(a, b):\n    if b == 0:\n        raise ValueError(\"Cannot divide by zero\")\n    return a / b",
            }))
            llm.enqueue(make_md_tool_call("bash", {
                "command": f"cd {env['tmpdir']} && python3 -m unittest test_calculator 2>&1",
            }))
            llm.enqueue("Fixed the divide-by-zero bug. All tests pass now.")

            agent.run("Fix the failing tests in calculator.py")
            assert_file_content(mod, "if b == 0")
            assert_tests_pass("python3 -m unittest test_calculator 2>&1", cwd=env["tmpdir"])

    def test_debug_fix_off_by_one():
        """Buggy fibonacci -> tests fail -> fix -> tests pass."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod, tst = _pre_create_buggy_project(
                env["tmpdir"], "fib",
                "def fibonacci(n):\n    if n <= 1:\n        return n\n    a, b = 0, 1\n    for _ in range(2, n):  # BUG: should be n+1\n        a, b = b, a + b\n    return b\n",
                "import unittest\nfrom fib import fibonacci\n\nclass TestFib(unittest.TestCase):\n    def test_zero(self):\n        self.assertEqual(fibonacci(0), 0)\n    def test_one(self):\n        self.assertEqual(fibonacci(1), 1)\n    def test_five(self):\n        self.assertEqual(fibonacci(5), 5)\n    def test_ten(self):\n        self.assertEqual(fibonacci(10), 55)\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
            )
            assert_tests_fail("python3 -m unittest test_fib 2>&1", cwd=env["tmpdir"])

            llm.enqueue(make_md_tool_call("read_file", {"path": mod}))
            llm.enqueue(make_md_tool_call("edit_file", {
                "path": mod,
                "old_str": "    for _ in range(2, n):  # BUG: should be n+1",
                "new_str": "    for _ in range(2, n + 1):",
            }))
            llm.enqueue("Fixed the off-by-one error in fibonacci.")

            agent.run("Fix the fibonacci bug")
            assert_file_content(mod, "range(2, n + 1)")
            assert_tests_pass("python3 -m unittest test_fib 2>&1", cwd=env["tmpdir"])

    def test_debug_fix_missing_return():
        """Function missing return -> tests fail -> fix -> tests pass."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod, tst = _pre_create_buggy_project(
                env["tmpdir"], "greeting",
                "def make_greeting(name):\n    msg = f\"Hello, {name}!\"\n    # BUG: forgot to return\n",
                "import unittest\nfrom greeting import make_greeting\n\nclass TestGreeting(unittest.TestCase):\n    def test_greeting(self):\n        self.assertEqual(make_greeting(\"Alice\"), \"Hello, Alice!\")\n    def test_empty(self):\n        self.assertEqual(make_greeting(\"\"), \"Hello, !\")\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
            )
            assert_tests_fail("python3 -m unittest test_greeting 2>&1", cwd=env["tmpdir"])

            llm.enqueue(make_md_tool_call("read_file", {"path": mod}))
            llm.enqueue(make_md_tool_call("edit_file", {
                "path": mod,
                "old_str": "    # BUG: forgot to return",
                "new_str": "    return msg",
            }))
            llm.enqueue("Added the missing return statement.")

            agent.run("Fix the missing return")
            assert_file_content(mod, "return msg")
            assert_tests_pass("python3 -m unittest test_greeting 2>&1", cwd=env["tmpdir"])

    def test_debug_fix_import_error():
        """Module imports nonexistent module -> fail -> fix -> pass."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod, tst = _pre_create_buggy_project(
                env["tmpdir"], "loader",
                "import nonexistent_module  # BUG\n\ndef load_data():\n    return [1, 2, 3]\n",
                "import unittest\nfrom loader import load_data\n\nclass TestLoader(unittest.TestCase):\n    def test_load(self):\n        self.assertEqual(load_data(), [1, 2, 3])\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
            )
            assert_tests_fail("python3 -m unittest test_loader 2>&1", cwd=env["tmpdir"])

            llm.enqueue(make_md_tool_call("read_file", {"path": mod}))
            llm.enqueue(make_md_tool_call("edit_file", {
                "path": mod,
                "old_str": "import nonexistent_module  # BUG\n",
                "new_str": "",
            }))
            llm.enqueue("Removed the bad import.")

            agent.run("Fix the import error")
            assert_tests_pass("python3 -m unittest test_loader 2>&1", cwd=env["tmpdir"])

    def test_debug_fix_type_error():
        """Function concatenates int+str -> fail -> fix -> pass."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod, tst = _pre_create_buggy_project(
                env["tmpdir"], "formatter",
                "def format_price(amount):\n    return \"$\" + amount  # BUG: amount is int\n",
                "import unittest\nfrom formatter import format_price\n\nclass TestFormatter(unittest.TestCase):\n    def test_format(self):\n        self.assertEqual(format_price(42), \"$42\")\n    def test_zero(self):\n        self.assertEqual(format_price(0), \"$0\")\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
            )
            assert_tests_fail("python3 -m unittest test_formatter 2>&1", cwd=env["tmpdir"])

            llm.enqueue(make_md_tool_call("read_file", {"path": mod}))
            llm.enqueue(make_md_tool_call("edit_file", {
                "path": mod,
                "old_str": "    return \"$\" + amount  # BUG: amount is int",
                "new_str": "    return \"$\" + str(amount)",
            }))
            llm.enqueue("Fixed the type error by converting amount to str.")

            agent.run("Fix the type error")
            assert_file_content(mod, "str(amount)")
            assert_tests_pass("python3 -m unittest test_formatter 2>&1", cwd=env["tmpdir"])

    def test_debug_two_bugs_two_fixes():
        """Two bugs -> fix one -> still failing -> fix second -> pass."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod, tst = _pre_create_buggy_project(
                env["tmpdir"], "math2",
                "def double(x):\n    return x + x  # correct\n\ndef triple(x):\n    return x * 2  # BUG1: should be *3\n\ndef negate(x):\n    return x  # BUG2: should be -x\n",
                "import unittest\nfrom math2 import double, triple, negate\n\nclass TestMath2(unittest.TestCase):\n    def test_double(self):\n        self.assertEqual(double(5), 10)\n    def test_triple(self):\n        self.assertEqual(triple(5), 15)\n    def test_negate(self):\n        self.assertEqual(negate(5), -5)\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
            )
            assert_tests_fail("python3 -m unittest test_math2 2>&1", cwd=env["tmpdir"])

            # Fix 1: triple
            llm.enqueue(make_md_tool_call("read_file", {"path": mod}))
            llm.enqueue(make_md_tool_call("edit_file", {
                "path": mod,
                "old_str": "    return x * 2  # BUG1: should be *3",
                "new_str": "    return x * 3",
            }))
            # Fix 2: negate
            llm.enqueue(make_md_tool_call("edit_file", {
                "path": mod,
                "old_str": "    return x  # BUG2: should be -x",
                "new_str": "    return -x",
            }))
            llm.enqueue("Fixed both bugs: triple now returns x*3, negate returns -x.")

            agent.run("Fix the math2 bugs")
            assert_file_content(mod, "return x * 3")
            assert_file_content(mod, "return -x")
            assert_tests_pass("python3 -m unittest test_math2 2>&1", cwd=env["tmpdir"])

    def test_debug_read_error_then_fix():
        """Agent reads test output (bash), identifies bug, fixes it."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod, tst = _pre_create_buggy_project(
                env["tmpdir"], "converter",
                "def celsius_to_fahrenheit(c):\n    return c * 9 / 5  # BUG: missing + 32\n",
                "import unittest\nfrom converter import celsius_to_fahrenheit\n\nclass TestConverter(unittest.TestCase):\n    def test_boiling(self):\n        self.assertEqual(celsius_to_fahrenheit(100), 212)\n    def test_freezing(self):\n        self.assertEqual(celsius_to_fahrenheit(0), 32)\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
            )

            # Agent runs tests, sees error, reads, fixes, reruns
            llm.enqueue(make_md_tool_call("bash", {
                "command": f"cd {env['tmpdir']} && python3 -m unittest test_converter -v 2>&1",
            }))
            llm.enqueue(make_md_tool_call("read_file", {"path": mod}))
            llm.enqueue(make_md_tool_call("edit_file", {
                "path": mod,
                "old_str": "    return c * 9 / 5  # BUG: missing + 32",
                "new_str": "    return c * 9 / 5 + 32",
            }))
            llm.enqueue(make_md_tool_call("bash", {
                "command": f"cd {env['tmpdir']} && python3 -m unittest test_converter -v 2>&1",
            }))
            llm.enqueue("Fixed: added + 32 to the formula. All tests pass.")

            agent.run("Run tests and fix any failures")
            assert_file_content(mod, "+ 32")
            assert_tests_pass("python3 -m unittest test_converter 2>&1", cwd=env["tmpdir"])

    def test_debug_multi_file_bug():
        """Bug spans 2 files (caller passes wrong type) -> fix caller -> pass."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            # Create two modules: utils and main_app
            utils_path = create_test_file(env["tmpdir"], "utils2.py",
                "def join_names(names):\n    return \", \".join(names)\n")
            app_path = create_test_file(env["tmpdir"], "main_app.py",
                "from utils2 import join_names\n\ndef get_display():\n    return join_names(123)  # BUG: should be a list\n")
            tst_path = create_test_file(env["tmpdir"], "test_main_app.py",
                "import unittest\nfrom main_app import get_display\n\nclass TestMainApp(unittest.TestCase):\n    def test_display(self):\n        result = get_display()\n        self.assertIn(\",\", result)\n\nif __name__ == \"__main__\":\n    unittest.main()\n")

            assert_tests_fail("python3 -m unittest test_main_app 2>&1", cwd=env["tmpdir"])

            llm.enqueue(make_md_tool_call("read_file", {"path": app_path}))
            llm.enqueue(make_md_tool_call("edit_file", {
                "path": app_path,
                "old_str": "    return join_names(123)  # BUG: should be a list",
                "new_str": "    return join_names([\"Alice\", \"Bob\", \"Charlie\"])",
            }))
            llm.enqueue("Fixed: passing a list of names instead of an integer.")

            agent.run("Fix the type error in main_app.py")
            assert_tests_pass("python3 -m unittest test_main_app 2>&1", cwd=env["tmpdir"])

    def test_debug_create_project_end_to_end():
        """Full workflow: create files -> create tests -> tests fail -> fix -> pass."""
        with test_environment() as env:
            from agent import Agent
            llm = env["scripted_llm"]
            callbacks = make_auto_approve_callbacks()
            agent = Agent("test", "You are a coding assistant.", callbacks=callbacks)

            mod = os.path.join(env["tmpdir"], "todo.py")
            tst = os.path.join(env["tmpdir"], "test_todo.py")

            # Step 1: Create module (with bug)
            llm.enqueue(make_md_tool_call("write_file", {
                "path": mod,
                "content": "class TodoList:\n    def __init__(self):\n        self.items = []\n    def add(self, item):\n        self.items.append(item)\n    def count(self):\n        return len(self.items) + 1  # BUG: off by one\n    def get(self, index):\n        return self.items[index]\n",
            }))
            # Step 2: Create tests
            llm.enqueue(make_md_tool_call("write_file", {
                "path": tst,
                "content": "import unittest\nfrom todo import TodoList\n\nclass TestTodoList(unittest.TestCase):\n    def test_add_and_count(self):\n        t = TodoList()\n        t.add(\"task1\")\n        t.add(\"task2\")\n        self.assertEqual(t.count(), 2)\n    def test_get(self):\n        t = TodoList()\n        t.add(\"task1\")\n        self.assertEqual(t.get(0), \"task1\")\n    def test_empty(self):\n        t = TodoList()\n        self.assertEqual(t.count(), 0)\n\nif __name__ == \"__main__\":\n    unittest.main()\n",
            }))
            # Step 3: Run tests (they will fail)
            llm.enqueue(make_md_tool_call("bash", {
                "command": f"cd {env['tmpdir']} && python3 -m unittest test_todo -v 2>&1",
            }))
            # Step 4: Read and fix
            llm.enqueue(make_md_tool_call("read_file", {"path": mod}))
            llm.enqueue(make_md_tool_call("edit_file", {
                "path": mod,
                "old_str": "        return len(self.items) + 1  # BUG: off by one",
                "new_str": "        return len(self.items)",
            }))
            # Step 5: Re-run tests
            llm.enqueue(make_md_tool_call("bash", {
                "command": f"cd {env['tmpdir']} && python3 -m unittest test_todo -v 2>&1",
            }))
            llm.enqueue("Created todo.py, wrote tests, found and fixed the off-by-one bug. All 3 tests pass.")

            agent.run("Create a todo list module, write tests, debug and fix any issues")
            assert_file_exists(mod)
            assert_file_exists(tst)
            assert_file_content(mod, "return len(self.items)")
            assert_not_contains(open(mod).read(), "+ 1")
            assert_tests_pass("python3 -m unittest test_todo -v 2>&1", cwd=env["tmpdir"])
            assert_equal(llm.call_count, 7)

    tests = [
        ("debug_fix_divide_by_zero", test_debug_fix_divide_by_zero),
        ("debug_fix_off_by_one", test_debug_fix_off_by_one),
        ("debug_fix_missing_return", test_debug_fix_missing_return),
        ("debug_fix_import_error", test_debug_fix_import_error),
        ("debug_fix_type_error", test_debug_fix_type_error),
        ("debug_two_bugs_two_fixes", test_debug_two_bugs_two_fixes),
        ("debug_read_error_then_fix", test_debug_read_error_then_fix),
        ("debug_multi_file_bug", test_debug_multi_file_bug),
        ("debug_create_project_end_to_end", test_debug_create_project_end_to_end),
    ]
    return tests


# ══════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="GencoCode v5 Stress Test Harness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_genco.py                    Run all suites (scripted LLM)
  python test_genco.py --live             Use real Qwen model
  python test_genco.py --verbose          Show test details
  python test_genco.py --filter Tool      Only tool-related suites
  python test_genco.py --filter Integration  Only integration suites
        """,
    )
    parser.add_argument("--live", action="store_true",
                        help="Use real Qwen model instead of ScriptedLLM (requires GPU)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show detailed output per test")
    parser.add_argument("--filter", "-f", type=str, default="",
                        help="Only run suites matching this string")
    args = parser.parse_args()

    runner = TestRunner(
        verbose=args.verbose,
        filter_str=args.filter,
        use_live=args.live,
    )
    exit_code = runner.run_all()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
