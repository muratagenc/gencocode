"""GencoCode v5 - Tool permission system."""

from config import SAFE_TOOLS, ASK_TOOLS


class PermissionManager:
    """Three-tier permission system: safe (auto) / ask (prompt) / deny."""

    def __init__(self):
        self._session_allowed: set[str] = set()
        self._session_denied: set[str] = set()
        self._query_allow_all: bool = False

    def needs_permission(self, tool_name: str) -> bool:
        """Check if a tool needs user permission."""
        if tool_name in SAFE_TOOLS:
            return False
        if self._query_allow_all:
            return False
        if tool_name in self._session_allowed:
            return False
        if tool_name in self._session_denied:
            return False  # Will be blocked by is_denied
        return tool_name in ASK_TOOLS

    def is_denied(self, tool_name: str) -> bool:
        """Check if a tool is denied for this session."""
        return tool_name in self._session_denied

    def allow_session(self, tool_name: str):
        """Allow a tool for the rest of this session."""
        self._session_allowed.add(tool_name)
        self._session_denied.discard(tool_name)

    def deny_session(self, tool_name: str):
        """Deny a tool for the rest of this session."""
        self._session_denied.add(tool_name)
        self._session_allowed.discard(tool_name)

    def allow_all_for_query(self):
        """Skip all permission checks for the current query."""
        self._query_allow_all = True

    def reset_query(self):
        """Reset per-query overrides (called after each user turn)."""
        self._query_allow_all = False

    def get_status(self) -> dict:
        """Return current permission state for /permissions display."""
        return {
            "safe_tools": sorted(SAFE_TOOLS),
            "ask_tools": sorted(ASK_TOOLS),
            "session_allowed": sorted(self._session_allowed),
            "session_denied": sorted(self._session_denied),
            "query_allow_all": self._query_allow_all,
        }
