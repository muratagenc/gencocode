"""GencoCode v5 - Git integration (auto-commit, undo, diff)."""

import os
import subprocess

try:
    from credentials import GITHUB_USERNAME, GITHUB_EMAIL
except ImportError:
    GITHUB_USERNAME = "gencocode"
    GITHUB_EMAIL = "gencocode@users.noreply.github.com"


def _run_git(*args, cwd: str = None) -> tuple[bool, str]:
    """Run a git command, return (success, output)."""
    try:
        result = subprocess.run(
            ["git"] + list(args),
            capture_output=True,
            text=True,
            cwd=cwd or os.getcwd(),
            timeout=15,
        )
        output = (result.stdout + result.stderr).strip()
        return result.returncode == 0, output
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        return False, str(e)


def is_git_repo(path: str = None) -> bool:
    """Check if path is inside a git repo."""
    ok, _ = _run_git("rev-parse", "--is-inside-work-tree", cwd=path)
    return ok


def auto_commit(files: list[str], message: str, cwd: str = None) -> str:
    """Stage files and commit with genco prefix."""
    if not is_git_repo(cwd):
        return ""  # Silently skip if not a git repo

    work_dir = cwd or os.getcwd()

    # Stage specific files
    for f in files:
        ok, out = _run_git("add", f, cwd=work_dir)
        if not ok:
            return f"Git add failed for {f}: {out}"

    # Check if there's anything to commit
    ok, status = _run_git("diff", "--cached", "--name-only", cwd=work_dir)
    if not status.strip():
        return ""  # Nothing staged

    # Commit
    commit_msg = f"genco: {message}"
    author = f"{GITHUB_USERNAME} <{GITHUB_EMAIL}>"
    ok, out = _run_git("commit", "-m", commit_msg, "--author", author, cwd=work_dir)
    if ok:
        return f"Auto-committed: {commit_msg}"
    return f"Commit failed: {out}"


def undo_last(cwd: str = None) -> str:
    """Revert the last genco commit."""
    if not is_git_repo(cwd):
        return "Not a git repository."

    work_dir = cwd or os.getcwd()

    # Check last commit message
    ok, msg = _run_git("log", "-1", "--format=%s", cwd=work_dir)
    if not ok:
        return "No commits found."

    if not msg.startswith("genco:"):
        return f"Last commit is not a genco commit: '{msg}'"

    # Revert
    ok, out = _run_git("revert", "HEAD", "--no-edit", cwd=work_dir)
    if ok:
        return f"Reverted: {msg}"
    return f"Revert failed: {out}"


def get_session_diff(cwd: str = None) -> str:
    """Show all genco changes this session (uncommitted + recent genco commits)."""
    if not is_git_repo(cwd):
        return "Not a git repository."

    work_dir = cwd or os.getcwd()
    parts = []

    # Uncommitted changes
    ok, diff = _run_git("diff", cwd=work_dir)
    if ok and diff.strip():
        parts.append("=== Uncommitted Changes ===")
        parts.append(diff[:3000])

    # Recent genco commits
    ok, log = _run_git("log", "--oneline", "-20", cwd=work_dir)
    if ok:
        genco_commits = [l for l in log.split("\n") if "genco:" in l]
        if genco_commits:
            parts.append("\n=== Recent GencoCode Commits ===")
            parts.extend(genco_commits[:10])

    if not parts:
        return "No changes found."
    return "\n".join(parts)
