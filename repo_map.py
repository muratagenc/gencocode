"""GencoCode v5 - AST-based repository map (Python ast module)."""

import os
import ast


def _extract_signatures(filepath: str) -> list[str]:
    """Extract class/function signatures from a Python file."""
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            source = f.read()
    except (OSError, PermissionError):
        return []

    try:
        tree = ast.parse(source, filename=filepath)
    except SyntaxError:
        return []

    entries = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Import):
            names = ", ".join(alias.name for alias in node.names)
            entries.append(f"  import {names}")
        elif isinstance(node, ast.ImportFrom):
            names = ", ".join(alias.name for alias in node.names)
            entries.append(f"  from {node.module} import {names}")
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(_node_name(b) for b in node.bases) if node.bases else ""
            base_str = f"({bases})" if bases else ""
            entries.append(f"  class {node.name}{base_str}:")
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    args = _format_args(item.args)
                    prefix = "async " if isinstance(item, ast.AsyncFunctionDef) else ""
                    entries.append(f"    {prefix}def {item.name}({args})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = _format_args(node.args)
            prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
            entries.append(f"  {prefix}def {node.name}({args})")

    return entries


def _format_args(args: ast.arguments) -> str:
    """Format function arguments into a concise string."""
    parts = []
    # Regular args
    num_defaults = len(args.defaults)
    num_args = len(args.args)
    for i, arg in enumerate(args.args):
        name = arg.arg
        # Check if has default
        default_idx = i - (num_args - num_defaults)
        if default_idx >= 0:
            name += "=..."
        parts.append(name)
    if args.vararg:
        parts.append(f"*{args.vararg.arg}")
    for arg in args.kwonlyargs:
        parts.append(f"{arg.arg}=...")
    if args.kwarg:
        parts.append(f"**{args.kwarg.arg}")
    return ", ".join(parts)


def _node_name(node) -> str:
    """Get name from an AST node."""
    if isinstance(node, ast.Name):
        return node.id
    elif isinstance(node, ast.Attribute):
        return f"{_node_name(node.value)}.{node.attr}"
    return "?"


def build_repo_map(path: str = None, max_files: int = 50) -> str:
    """Build an AST-based map of Python files in a directory."""
    target = path or os.getcwd()
    target = os.path.expanduser(target)

    if not os.path.isdir(target):
        return f"Error: Not a directory: {target}"

    py_files = []
    for root, dirs, files in os.walk(target):
        # Skip hidden and common non-code dirs
        dirs[:] = [d for d in dirs if not d.startswith(".")
                   and d not in {"node_modules", "__pycache__", "venv", ".venv",
                                 "env", ".env", "dist", "build", ".git"}]
        for fname in sorted(files):
            if fname.endswith(".py"):
                py_files.append(os.path.join(root, fname))
                if len(py_files) >= max_files:
                    break
        if len(py_files) >= max_files:
            break

    if not py_files:
        return f"No Python files found in {target}"

    sections = []
    for fpath in py_files:
        rel = os.path.relpath(fpath, target)
        sigs = _extract_signatures(fpath)
        if sigs:
            sections.append(f"{rel}:")
            sections.extend(sigs)
            sections.append("")

    if not sections:
        return "No classes or functions found."

    return "\n".join(sections)
