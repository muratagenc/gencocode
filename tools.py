"""GencoCode v5 - Core tools and registry."""

import os
import re
import glob as glob_module
import subprocess
from dataclasses import dataclass, field
from typing import Callable

from config import SAFE_TOOLS, MAX_TOOL_OUTPUT_STORE


@dataclass
class ToolParam:
    name: str
    type: str
    description: str
    required: bool = True


@dataclass
class ToolDef:
    name: str
    description: str
    params: list[ToolParam]
    handler: Callable
    safe: bool = False


# ── Tool Handlers ──────────────────────────────────────────────────────

def _read_file(path: str, offset: int = None, limit: int = None) -> str:
    """Read file with line numbers."""
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        return f"Error: File not found: {path}"
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except Exception as e:
        return f"Error reading file: {e}"

    start = (offset or 1) - 1  # 1-indexed to 0-indexed
    start = max(0, start)
    if limit:
        end = start + limit
    else:
        end = len(lines)

    numbered = []
    for i, line in enumerate(lines[start:end], start=start + 1):
        numbered.append(f"{i:>4} | {line.rstrip()}")

    result = "\n".join(numbered)
    if not result:
        return "(empty file)"
    return result


def _write_file(path: str, content: str) -> str:
    """Write content to file, creating directories as needed."""
    path = os.path.expanduser(path)
    try:
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Successfully wrote {len(content)} chars to {path}"
    except Exception as e:
        return f"Error writing file: {e}"


def _edit_file(path: str, old_str: str, new_str: str) -> str:
    """Exact string replacement. Fails if old_str not found or not unique."""
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        return f"Error: File not found: {path}"
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        return f"Error reading file: {e}"

    count = content.count(old_str)
    if count == 0:
        return f"Error: old_str not found in {path}. Make sure it matches exactly (including whitespace)."
    if count > 1:
        return f"Error: old_str found {count} times in {path}. Must be unique. Add more context."

    new_content = content.replace(old_str, new_str, 1)
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(new_content)
        return f"Successfully edited {path}"
    except Exception as e:
        return f"Error writing file: {e}"


def _glob(pattern: str, path: str = None) -> str:
    """File pattern search."""
    search_path = path or os.getcwd()
    search_path = os.path.expanduser(search_path)
    full_pattern = os.path.join(search_path, pattern)

    matches = sorted(glob_module.glob(full_pattern, recursive=True))
    if not matches:
        return f"No files matching '{pattern}' in {search_path}"

    # Make paths relative to search_path for readability
    results = []
    for m in matches[:100]:  # cap at 100
        try:
            rel = os.path.relpath(m, search_path)
        except ValueError:
            rel = m
        results.append(rel)

    output = "\n".join(results)
    if len(matches) > 100:
        output += f"\n... and {len(matches) - 100} more"
    return output


def _grep(pattern: str, path: str = None, include: str = None) -> str:
    """Regex content search across files."""
    search_path = path or os.getcwd()
    search_path = os.path.expanduser(search_path)

    try:
        compiled = re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        return f"Invalid regex: {e}"

    results = []
    max_results = 50

    for root, dirs, files in os.walk(search_path):
        # Skip hidden dirs and common non-code dirs
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in
                   {"node_modules", "__pycache__", ".git", "venv", ".venv"}]
        for fname in files:
            if include and not glob_module.fnmatch.fnmatch(fname, include):
                continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                    for lineno, line in enumerate(f, 1):
                        if compiled.search(line):
                            rel = os.path.relpath(fpath, search_path)
                            results.append(f"{rel}:{lineno}: {line.rstrip()}")
                            if len(results) >= max_results:
                                break
            except (OSError, PermissionError):
                continue
            if len(results) >= max_results:
                break
        if len(results) >= max_results:
            break

    if not results:
        return f"No matches for '{pattern}' in {search_path}"

    output = "\n".join(results)
    if len(results) >= max_results:
        output += f"\n... (truncated at {max_results} matches)"
    return output


def _bash(command: str, timeout: int = None) -> str:
    """Execute shell command with timeout."""
    timeout = timeout or 30
    timeout = min(timeout, 120)  # cap at 2 min
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=os.getcwd(),
        )
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            if output:
                output += "\n"
            output += result.stderr
        if result.returncode != 0:
            output += f"\n(exit code: {result.returncode})"
        if not output.strip():
            output = "(no output)"
        # Truncate
        if len(output) > MAX_TOOL_OUTPUT_STORE:
            output = output[:MAX_TOOL_OUTPUT_STORE] + "\n... (truncated)"
        return output
    except subprocess.TimeoutExpired:
        return f"Command timed out after {timeout}s"
    except Exception as e:
        return f"Error executing command: {e}"


def _list_dir(path: str = None) -> str:
    """Directory listing with types and sizes."""
    target = path or os.getcwd()
    target = os.path.expanduser(target)

    if not os.path.isdir(target):
        return f"Error: Not a directory: {target}"

    try:
        entries = sorted(os.listdir(target))
    except PermissionError:
        return f"Error: Permission denied: {target}"

    results = []
    for entry in entries:
        if entry.startswith("."):
            continue
        full = os.path.join(target, entry)
        if os.path.isdir(full):
            results.append(f"  {entry}/")
        else:
            size = os.path.getsize(full)
            if size < 1024:
                size_str = f"{size}B"
            elif size < 1024 * 1024:
                size_str = f"{size / 1024:.1f}KB"
            else:
                size_str = f"{size / (1024 * 1024):.1f}MB"
            results.append(f"  {entry}  ({size_str})")

    if not results:
        return f"(empty directory: {target})"
    return "\n".join(results)


# ── Tool Registry ─────────────────────────────────────────────────────

TOOL_REGISTRY: dict[str, ToolDef] = {}


def _register(tool_def: ToolDef):
    TOOL_REGISTRY[tool_def.name] = tool_def


_register(ToolDef(
    name="read_file",
    description="Read a file and return its contents with line numbers.",
    params=[
        ToolParam("path", "string", "Absolute or relative file path"),
        ToolParam("offset", "integer", "Start line (1-indexed)", required=False),
        ToolParam("limit", "integer", "Number of lines to read", required=False),
    ],
    handler=_read_file,
    safe=True,
))

_register(ToolDef(
    name="write_file",
    description="Write content to a file. Creates parent directories if needed.",
    params=[
        ToolParam("path", "string", "File path to write"),
        ToolParam("content", "string", "Content to write"),
    ],
    handler=_write_file,
    safe=False,
))

_register(ToolDef(
    name="edit_file",
    description="Replace an exact string in a file. The old_str must appear exactly once.",
    params=[
        ToolParam("path", "string", "File path to edit"),
        ToolParam("old_str", "string", "Exact string to find (must be unique)"),
        ToolParam("new_str", "string", "Replacement string"),
    ],
    handler=_edit_file,
    safe=False,
))

_register(ToolDef(
    name="glob",
    description="Search for files matching a glob pattern (e.g. '**/*.py').",
    params=[
        ToolParam("pattern", "string", "Glob pattern"),
        ToolParam("path", "string", "Directory to search in", required=False),
    ],
    handler=_glob,
    safe=True,
))

_register(ToolDef(
    name="grep",
    description="Search file contents using regex pattern.",
    params=[
        ToolParam("pattern", "string", "Regex pattern to search for"),
        ToolParam("path", "string", "Directory to search in", required=False),
        ToolParam("include", "string", "File name filter (e.g. '*.py')", required=False),
    ],
    handler=_grep,
    safe=True,
))

_register(ToolDef(
    name="bash",
    description="Execute a shell command and return its output.",
    params=[
        ToolParam("command", "string", "Shell command to execute"),
        ToolParam("timeout", "integer", "Timeout in seconds (default 30, max 120)", required=False),
    ],
    handler=_bash,
    safe=False,
))

_register(ToolDef(
    name="list_dir",
    description="List directory contents with file types and sizes.",
    params=[
        ToolParam("path", "string", "Directory path (default: current directory)", required=False),
    ],
    handler=_list_dir,
    safe=True,
))


def _repo_map(path: str = None) -> str:
    """Build AST-based repo map."""
    from repo_map import build_repo_map
    return build_repo_map(path)


_register(ToolDef(
    name="repo_map",
    description="Generate an AST-based map of Python files showing classes, functions, and imports.",
    params=[
        ToolParam("path", "string", "Directory to map (default: current directory)", required=False),
    ],
    handler=_repo_map,
    safe=True,
))


def execute_tool(name: str, args: dict) -> str:
    """Execute a tool by name. Never raises, always returns a string."""
    tool = TOOL_REGISTRY.get(name)
    if not tool:
        return f"Error: Unknown tool '{name}'"
    try:
        # Map args to handler parameters
        import inspect
        sig = inspect.signature(tool.handler)
        filtered = {}
        for param_name in sig.parameters:
            if param_name in args:
                filtered[param_name] = args[param_name]
        return tool.handler(**filtered)
    except Exception as e:
        return f"Error executing {name}: {e}"


def get_tools_description() -> str:
    """Generate tool descriptions for system prompts."""
    lines = ["You have access to the following tools:\n"]
    for tool in TOOL_REGISTRY.values():
        lines.append(f"## {tool.name}")
        lines.append(f"{tool.description}")
        lines.append("Parameters:")
        for p in tool.params:
            req = "(required)" if p.required else "(optional)"
            lines.append(f"  - {p.name} ({p.type}): {p.description} {req}")
        lines.append("")

    lines.append("IMPORTANT — To use a tool you MUST write EXACTLY this format:")
    lines.append("")
    lines.append("<tool_call>")
    lines.append('{"name": "tool_name", "args": {"param": "value"}}')
    lines.append("</tool_call>")
    lines.append("")
    lines.append("NEVER put tool calls inside markdown ``` code blocks.")
    lines.append("You can make multiple <tool_call> blocks in one response.")
    lines.append("Wait for tool results before continuing your analysis.")
    return "\n".join(lines)
