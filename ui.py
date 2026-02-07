"""GencoCode v5 - Terminal UI (rich + prompt_toolkit)."""

import sys
import os

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.theme import Theme
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import WordCompleter

from config import APP_NAME, VERSION, MAX_TOOL_OUTPUT_DISPLAY, HISTORY_FILE

# ── Theme ──────────────────────────────────────────────────────────────

THEME = Theme({
    "info": "cyan",
    "warning": "yellow",
    "error": "bold red",
    "success": "bold green",
    "tool": "magenta",
    "dim": "dim",
})

console = Console(theme=THEME)

# ── Slash command completion ───────────────────────────────────────────

SLASH_COMMANDS = [
    "/help", "/clear", "/compact", "/status", "/sessions",
    "/save", "/undo", "/diff", "/plan", "/act", "/permissions",
    "/allow", "/deny", "/map", "/quit",
]

_slash_completer = WordCompleter(SLASH_COMMANDS, sentence=True)


# ── Input ──────────────────────────────────────────────────────────────

def create_prompt_session() -> PromptSession:
    """Create prompt_toolkit session with history and completion."""
    return PromptSession(
        history=FileHistory(HISTORY_FILE),
        auto_suggest=AutoSuggestFromHistory(),
        completer=_slash_completer,
        complete_while_typing=False,
    )


def get_user_input(session: PromptSession) -> str:
    """Get user input with prompt."""
    try:
        return session.prompt("\n> ")
    except KeyboardInterrupt:
        return ""
    except EOFError:
        return "/quit"


# ── Output: Banner ────────────────────────────────────────────────────

def show_banner(model_name: str = "Qwen2.5-7B"):
    """Display startup banner."""
    banner = Text()
    banner.append(f"  {APP_NAME} ", style="bold cyan")
    banner.append(f"v{VERSION}", style="dim")
    banner.append(f"  |  {model_name}", style="dim")
    banner.append("  |  /help for commands", style="dim")

    console.print()
    console.print(Panel(banner, border_style="cyan", padding=(0, 1)))
    console.print()


# ── Output: Assistant Response ────────────────────────────────────────

def print_assistant(text: str):
    """Render assistant response as markdown."""
    if text.strip():
        console.print()
        console.print(Markdown(text))


def print_assistant_streaming_end(text: str):
    """Re-render the full streamed response as rich markdown.

    After streaming completes, this outputs the formatted markdown version
    of the response below the raw token stream for readability.
    """
    if text.strip():
        console.print()
        console.print(Markdown(text))


# ── Output: Tool Display ─────────────────────────────────────────────

def print_tool_start(name: str, args: dict):
    """Show compact tool invocation line."""
    args_preview = ""
    if "path" in args:
        args_preview = args["path"]
    elif "command" in args:
        args_preview = args["command"][:60]
    elif "pattern" in args:
        args_preview = args["pattern"]
    elif "task" in args:
        args_preview = args["task"][:60]

    console.print(f"  [tool]> {name}[/tool] {args_preview}", style="dim")


def print_tool_result(name: str, result: str):
    """Show truncated tool result."""
    preview = result[:MAX_TOOL_OUTPUT_DISPLAY]
    if len(result) > MAX_TOOL_OUTPUT_DISPLAY:
        preview += "..."
    # Indent result lines
    lines = preview.split("\n")
    if len(lines) > 10:
        lines = lines[:10] + [f"  ... ({len(result.split(chr(10)))} lines total)"]
    indented = "\n".join(f"    {l}" for l in lines)
    console.print(indented, style="dim")


# ── Output: Notifications ────────────────────────────────────────────

def notify(message: str):
    """Show a system notification."""
    console.print(f"  [info]i[/info] {message}")


def notify_error(message: str):
    """Show an error notification."""
    console.print(f"  [error]![/error] {message}")


def notify_success(message: str):
    """Show a success notification."""
    console.print(f"  [success]>[/success] {message}")


# ── Output: Permission Prompt ────────────────────────────────────────

def permission_prompt(tool_name: str, args: dict) -> str:
    """Prompt user for tool permission. Returns action string."""
    args_preview = ""
    if "path" in args:
        args_preview = f" on {args['path']}"
    elif "command" in args:
        args_preview = f": {args['command'][:80]}"

    console.print()
    console.print(f"  [warning]Permission required:[/warning] {tool_name}{args_preview}")
    console.print("  [dim](y)es once  (n)o  (a)lways this tool  (s)kip all checks[/dim]")

    try:
        choice = input("  > ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        return "deny"

    if choice in ("y", "yes", ""):
        return "allow"
    elif choice in ("n", "no"):
        return "deny"
    elif choice in ("a", "always"):
        return "allow_session"
    elif choice in ("s", "skip"):
        return "allow_all"
    else:
        return "deny"


# ── Streaming ─────────────────────────────────────────────────────────

def start_streaming():
    """Called before streaming begins."""
    console.print()
    sys.stdout.write("  ")
    sys.stdout.flush()


def stream_token(token: str):
    """Write a single token to stdout immediately."""
    sys.stdout.write(token)
    sys.stdout.flush()


def end_streaming(full_text: str):
    """Called after streaming ends."""
    sys.stdout.write("\n")
    sys.stdout.flush()


# ── Help ──────────────────────────────────────────────────────────────

def show_help():
    """Display slash commands help table."""
    table = Table(title="Commands", border_style="cyan", show_header=True)
    table.add_column("Command", style="bold")
    table.add_column("Description")

    commands = [
        ("/help", "Show this help"),
        ("/clear", "Clear conversation history"),
        ("/compact", "Force conversation compaction"),
        ("/status", "Show agent/memory/token stats"),
        ("/sessions", "List saved sessions"),
        ("/save", "Force save current session"),
        ("/undo", "Revert last AI git commit"),
        ("/diff", "Show AI changes this session"),
        ("/plan", "Enter plan mode (read-only)"),
        ("/act", "Exit plan mode"),
        ("/permissions", "Show current permissions"),
        ("/allow <tool>", "Allow tool for this session"),
        ("/deny <tool>", "Deny tool for this session"),
        ("/map", "Show AST repo map of cwd"),
        ("/quit", "Save and exit"),
    ]

    for cmd, desc in commands:
        table.add_row(cmd, desc)

    console.print()
    console.print(table)
    console.print()


# ── Status ────────────────────────────────────────────────────────────

def show_status(info: dict):
    """Display status panel with stats."""
    table = Table(show_header=False, border_style="cyan", padding=(0, 2))
    table.add_column("Key", style="bold")
    table.add_column("Value")

    for key, value in info.items():
        table.add_row(key, str(value))

    console.print()
    console.print(Panel(table, title="Status", border_style="cyan"))
    console.print()


# ── Session Picker ────────────────────────────────────────────────────

def pick_session(sessions: list[dict]) -> str:
    """Display sessions and let user pick one. Returns session_id or None."""
    if not sessions:
        console.print("  No saved sessions found.")
        return None

    table = Table(title="Recent Sessions", border_style="cyan")
    table.add_column("#", style="bold", width=3)
    table.add_column("ID", style="cyan")
    table.add_column("Updated")
    table.add_column("Summary")

    display = sessions[:10]
    for i, s in enumerate(display, 1):
        updated = s.get("updated", "")[:16]
        summary = s.get("summary", "")[:50]
        table.add_row(str(i), s["id"], updated, summary)

    console.print()
    console.print(table)
    console.print()

    try:
        choice = input("  Pick session number (or Enter to cancel): ").strip()
    except (KeyboardInterrupt, EOFError):
        return None

    if not choice:
        return None

    try:
        idx = int(choice) - 1
        if 0 <= idx < len(display):
            return display[idx]["id"]
    except ValueError:
        pass

    console.print("  Invalid choice.")
    return None
