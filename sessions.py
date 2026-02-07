"""GencoCode v5 - Session persistence."""

import os
import json
from datetime import datetime

from config import SESSIONS_DIR


def generate_session_id() -> str:
    """Generate a timestamp-based session ID."""
    return f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def save_session(session_id: str, agents_dict: dict, cwd: str = None, summary: str = ""):
    """Serialize all agent memories to JSON.

    agents_dict: {agent_name: ConversationMemory} mapping
    """
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    path = os.path.join(SESSIONS_DIR, f"{session_id}.json")

    # Load existing to preserve created time
    existing = {}
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                existing = json.load(f)
        except (json.JSONDecodeError, OSError):
            pass

    data = {
        "id": session_id,
        "created": existing.get("created", datetime.now().isoformat()),
        "updated": datetime.now().isoformat(),
        "cwd": cwd or os.getcwd(),
        "summary": summary,
        "agents": {},
    }

    for name, conv_mem in agents_dict.items():
        data["agents"][name] = conv_mem.to_dict()

    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_session(session_id: str) -> dict:
    """Load session data from JSON. Returns the full dict or None."""
    path = os.path.join(SESSIONS_DIR, f"{session_id}.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def list_sessions() -> list[dict]:
    """List all sessions, sorted by most recent first."""
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    sessions = []
    for fname in os.listdir(SESSIONS_DIR):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(SESSIONS_DIR, fname)
        try:
            with open(path, "r") as f:
                data = json.load(f)
            sessions.append({
                "id": data.get("id", fname.replace(".json", "")),
                "created": data.get("created", ""),
                "updated": data.get("updated", ""),
                "cwd": data.get("cwd", ""),
                "summary": data.get("summary", ""),
            })
        except (json.JSONDecodeError, OSError):
            continue

    sessions.sort(key=lambda s: s.get("updated", ""), reverse=True)
    return sessions


def auto_save(session_id: str, agents_dict: dict, cwd: str = None, summary: str = ""):
    """Auto-save after every agent turn."""
    save_session(session_id, agents_dict, cwd=cwd, summary=summary)
