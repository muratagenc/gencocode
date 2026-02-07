#!/usr/bin/env python3
"""GencoCode v5 - Entry point, REPL, CLI args, slash commands."""

import sys
import os
import argparse

# Add v5 dir to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import APP_NAME, VERSION, PROJECTS_DIR
from agents import MainAgent
from permissions import PermissionManager
from sessions import (
    generate_session_id, save_session, load_session, list_sessions, auto_save,
)
from repo_map import build_repo_map
from git_ops import undo_last, get_session_diff
import ui


def build_callbacks() -> dict:
    """Create UI callback dict for agents."""
    return {
        "on_stream_start": ui.start_streaming,
        "on_stream_token": ui.stream_token,
        "on_stream_end": ui.end_streaming,
        "on_tool_start": ui.print_tool_start,
        "on_tool_result": ui.print_tool_result,
        "permission_prompt": ui.permission_prompt,
        "notify": ui.notify,
    }


def get_status_info(agent: MainAgent, session_id: str) -> dict:
    """Gather status info for /status display."""
    from llm import get_llm
    llm = get_llm()
    usage = llm.get_usage()

    info = {
        "Session": session_id,
        "CWD": os.getcwd(),
        "Messages (main)": len(agent.conversation.messages),
        "Summary": "Yes" if agent.conversation.summary else "No",
        "LTM entries (main)": agent.vector_memory.count(),
        "Plan mode": "ON" if agent.plan_mode else "OFF",
        "Prompt tokens": usage["prompt_tokens"],
        "Completion tokens": usage["completion_tokens"],
        "Total tokens": usage["total_tokens"],
    }
    return info


def handle_slash_command(
    cmd: str, agent: MainAgent, session_id: str, perms: PermissionManager
) -> bool:
    """Handle a slash command. Returns True if should continue REPL, False to quit."""
    parts = cmd.strip().split(maxsplit=1)
    command = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""

    if command == "/help":
        ui.show_help()

    elif command == "/clear":
        agent.conversation.clear()
        ui.notify("Conversation cleared.")

    elif command == "/compact":
        agent._compact()
        ui.notify_success("Conversation compacted.")

    elif command == "/status":
        info = get_status_info(agent, session_id)
        ui.show_status(info)

    elif command == "/sessions":
        sessions = list_sessions()
        if sessions:
            table_data = []
            for s in sessions[:10]:
                updated = s.get("updated", "")[:16]
                summary = s.get("summary", "")[:50]
                table_data.append(f"  {s['id']}  {updated}  {summary}")
            ui.console.print("\n".join(table_data))
        else:
            ui.notify("No saved sessions.")

    elif command == "/save":
        memories = agent.get_all_memories()
        save_session(session_id, memories, summary=_generate_summary(agent))
        ui.notify_success(f"Session saved: {session_id}")

    elif command == "/undo":
        result = undo_last()
        ui.notify(result)

    elif command == "/diff":
        result = get_session_diff()
        if result:
            ui.console.print(result)
        else:
            ui.notify("No changes.")

    elif command == "/plan":
        agent.set_plan_mode(True)
        ui.notify("Plan mode ON. Write/edit/bash blocked.")

    elif command == "/act":
        agent.set_plan_mode(False)
        ui.notify("Act mode ON. All tools available.")

    elif command == "/permissions":
        status = perms.get_status()
        ui.show_status(status)

    elif command == "/allow":
        if arg:
            perms.allow_session(arg)
            ui.notify_success(f"Allowed '{arg}' for this session.")
        else:
            ui.notify_error("Usage: /allow <tool_name>")

    elif command == "/deny":
        if arg:
            perms.deny_session(arg)
            ui.notify_success(f"Denied '{arg}' for this session.")
        else:
            ui.notify_error("Usage: /deny <tool_name>")

    elif command == "/map":
        repo_map = build_repo_map()
        if repo_map:
            ui.console.print(repo_map)
        else:
            ui.notify("No Python files found in cwd.")

    elif command == "/quit":
        # Save before exit
        memories = agent.get_all_memories()
        save_session(session_id, memories, summary=_generate_summary(agent))
        ui.notify_success(f"Session saved: {session_id}")
        ui.console.print("  Goodbye!")
        return False

    else:
        ui.notify_error(f"Unknown command: {command}. Type /help for commands.")

    return True


def _generate_summary(agent: MainAgent) -> str:
    """Generate a brief summary from recent conversation."""
    msgs = agent.conversation.messages
    if not msgs:
        return ""
    # Use first user message as summary hint
    for m in msgs:
        if m["role"] == "user" and not m["content"].startswith("<tool_result"):
            return m["content"][:100]
    return ""


def run_repl(agent: MainAgent, session_id: str, perms: PermissionManager):
    """Main REPL loop."""
    prompt_session = ui.create_prompt_session()

    while True:
        try:
            user_input = ui.get_user_input(prompt_session)
        except KeyboardInterrupt:
            continue

        if not user_input.strip():
            continue

        # Slash commands
        if user_input.strip().startswith("/"):
            should_continue = handle_slash_command(user_input, agent, session_id, perms)
            if not should_continue:
                break
            continue

        # Regular query → agent
        try:
            agent.run(user_input)
        except KeyboardInterrupt:
            ui.notify("Interrupted.")
            continue
        except Exception as e:
            ui.notify_error(f"Agent error: {e}")
            continue

        # Auto-save after each turn
        memories = agent.get_all_memories()
        auto_save(session_id, memories, summary=_generate_summary(agent))


def main():
    parser = argparse.ArgumentParser(
        prog="genco",
        description=f"{APP_NAME} v{VERSION} - AI coding assistant",
    )
    parser.add_argument(
        "-r", "--resume",
        nargs="?",
        const="__pick__",
        default=None,
        help="Resume a session (optionally specify session ID)",
    )
    args = parser.parse_args()

    # Check for pipe mode (stdin has data)
    pipe_input = None
    if not sys.stdin.isatty():
        pipe_input = sys.stdin.read().strip()

    # Initialize
    perms = PermissionManager()
    callbacks = build_callbacks()

    agent = MainAgent(permission_manager=perms, callbacks=callbacks)
    session_id = generate_session_id()

    # Handle --resume
    if args.resume is not None:
        if args.resume == "__pick__":
            sessions = list_sessions()
            picked = ui.pick_session(sessions)
            if picked:
                session_id = picked
            else:
                ui.notify("Starting new session.")
        else:
            session_id = args.resume

        # Load session data
        session_data = load_session(session_id)
        if session_data:
            if "agents" in session_data:
                agent.restore_memories(session_data["agents"])
            if "cwd" in session_data and os.path.isdir(session_data["cwd"]):
                os.chdir(session_data["cwd"])
            ui.notify_success(f"Resumed session: {session_id}")
        else:
            ui.notify(f"Session '{session_id}' not found. Starting new.")
            session_id = generate_session_id()

    # Ensure projects directory exists
    os.makedirs(PROJECTS_DIR, exist_ok=True)

    # Show banner
    ui.show_banner()

    # Pipe mode: one-shot (auto-approve permissions since no interactive terminal)
    if pipe_input:
        ui.notify(f"Pipe input: {pipe_input[:80]}...")
        perms.allow_all_for_query()
        try:
            agent.run(pipe_input)
        except Exception as e:
            ui.notify_error(f"Error: {e}")
        return

    # Interactive REPL
    run_repl(agent, session_id, perms)


if __name__ == "__main__":
    main()
