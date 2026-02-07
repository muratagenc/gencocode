"""GencoCode v5 - Base Agent class with custom XML tool-call loop."""

import os
import re
import json

from llm import get_llm
from tools import execute_tool, get_tools_description, TOOL_REGISTRY
from memory import ConversationMemory, VectorMemory
from permissions import PermissionManager
from git_ops import auto_commit, is_git_repo
from config import MAX_TOOL_ITERATIONS, COMPACTION_THRESHOLD

# Regex to find tool calls in XML format (primary)
TOOL_CALL_RE = re.compile(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', re.DOTALL)

# Fallback: extract content from markdown fenced code blocks
MARKDOWN_BLOCK_RE = re.compile(r'```(?:python|json)?\s*\n(.*?)\n```', re.DOTALL)


def _attempt_json_fix(raw: str) -> dict:
    """Try to fix common JSON issues from LLM output."""
    # Replace single quotes with double quotes
    fixed = raw.replace("'", '"')
    # Remove trailing commas before } or ]
    fixed = re.sub(r',\s*([}\]])', r'\1', fixed)
    return json.loads(fixed)


def _parse_markdown_tool_call(block: str) -> dict:
    """Try to parse a markdown code block as a tool call.

    Handles the common Qwen pattern where tool calls appear as:
    ```python
    {"name": "write_file", "args": {"path": "...", "content": \"\"\"...\"\"\"}}
    ```

    The content may use Python triple-quoted strings which aren't valid JSON.
    Sometimes the triple-quote is never closed before the markdown block ends.
    This function handles all these variants robustly.
    """
    block = block.strip()

    # Quick check: must look like a JSON object with "name" key
    if not re.match(r'\s*\{\s*"name"', block):
        return None

    # Extract the tool name (always available in valid blocks)
    name_match = re.search(r'"name"\s*:\s*"([^"]+)"', block)
    if not name_match:
        return None
    name = name_match.group(1)

    # ── Attempt 1: Direct JSON parse (simple tool calls) ──
    try:
        parsed = json.loads(block)
        if parsed.get("name") and "args" in parsed:
            return parsed
    except json.JSONDecodeError:
        pass

    # ── Attempt 2: Fix triple-quoted strings """...""" → JSON strings ──
    def replace_triple(m):
        return json.dumps(m.group(1))
    triple_fixed = re.sub(r'"""(.*?)"""', replace_triple, block, flags=re.DOTALL)
    try:
        parsed = json.loads(triple_fixed)
        if parsed.get("name") and "args" in parsed:
            return parsed
    except json.JSONDecodeError:
        pass

    # ── Attempt 3: write_file with unclosed triple-quotes ──
    # Qwen often outputs: "content": """code...\n  (block ends without closing """)
    if name == "write_file":
        path_match = re.search(r'"path"\s*:\s*"([^"]+)"', block)
        if path_match:
            path = path_match.group(1)
            content = ""
            # Try closed triple-quotes
            cm = re.search(r'"""(.*?)"""', block, re.DOTALL)
            if cm:
                content = cm.group(1)
            else:
                # Unclosed triple-quotes: take everything after """
                cm = re.search(r'"""(.*)', block, re.DOTALL)
                if cm:
                    content = cm.group(1).rstrip()
                else:
                    # Regular JSON string for content
                    cm = re.search(r'"content"\s*:\s*"((?:[^"\\]|\\.)*)"', block)
                    if cm:
                        content = cm.group(1)
            if path:
                return {"name": "write_file", "args": {"path": path, "content": content}}

    # ── Attempt 4: Other tool calls, try JSON fix ──
    # Extract args portion and try to parse
    args_match = re.search(r'"args"\s*:\s*(\{[^}]*\})', block)
    if args_match:
        try:
            args = json.loads(args_match.group(1))
            return {"name": name, "args": args}
        except json.JSONDecodeError:
            try:
                args = _attempt_json_fix(args_match.group(1))
                return {"name": name, "args": args}
            except (json.JSONDecodeError, ValueError):
                pass

    # ── Attempt 5: Basic JSON fix on whole block ──
    try:
        parsed = _attempt_json_fix(block)
        if parsed.get("name") and "args" in parsed:
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass

    return None


def _parse_tool_calls(text: str) -> list[dict]:
    """Extract tool calls from response text.

    Tries XML <tool_call> format first. Falls back to detecting tool-call
    JSON inside markdown fenced code blocks — a common pattern from smaller
    models like Qwen 7B that default to markdown formatting.
    """
    # Primary: XML <tool_call> tags
    calls = []
    for match in TOOL_CALL_RE.finditer(text):
        raw = match.group(1)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            try:
                parsed = _attempt_json_fix(raw)
            except (json.JSONDecodeError, ValueError):
                continue
        name = parsed.get("name", "")
        args = parsed.get("args", {})
        if name:
            calls.append({"name": name, "args": args})

    if calls:
        return calls

    # Fallback: markdown code blocks containing tool-call JSON
    for match in MARKDOWN_BLOCK_RE.finditer(text):
        block = match.group(1)
        parsed = _parse_markdown_tool_call(block)
        if parsed:
            calls.append({"name": parsed["name"], "args": parsed.get("args", {})})

    return calls


def _find_genco_md() -> str:
    """Search cwd upward for GENCO.md files, concatenate all found."""
    parts = []
    current = os.getcwd()
    visited = set()

    while current and current not in visited:
        visited.add(current)
        genco_path = os.path.join(current, "GENCO.md")
        if os.path.isfile(genco_path):
            try:
                with open(genco_path, "r") as f:
                    content = f.read().strip()
                if content:
                    parts.append(f"# GENCO.md from {current}\n{content}")
            except OSError:
                pass
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent

    if parts:
        # Reverse so root-level comes first
        parts.reverse()
        return "\n\n".join(parts)
    return ""


class Agent:
    """Base agent with custom tool-call loop, memory, and streaming."""

    def __init__(
        self,
        name: str,
        system_prompt: str,
        tool_names: list[str] = None,
        permission_manager: PermissionManager = None,
        callbacks: dict = None,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.tool_names = tool_names or list(TOOL_REGISTRY.keys())
        self.permissions = permission_manager or PermissionManager()
        self.callbacks = callbacks or {}
        self.conversation = ConversationMemory()
        self.vector_memory = VectorMemory(name)
        self.plan_mode = False

        # Extra tools registered dynamically (e.g., delegation tools)
        self.extra_tools: dict[str, dict] = {}

    def register_tool(self, name: str, description: str, params: list, handler):
        """Register a dynamic tool (e.g., delegation)."""
        self.extra_tools[name] = {
            "name": name,
            "description": description,
            "params": params,
            "handler": handler,
        }
        if name not in self.tool_names:
            self.tool_names.append(name)

    def _build_system_prompt(self) -> str:
        """Assemble full system prompt with tools, GENCO.md, etc."""
        parts = [self.system_prompt]

        # GENCO.md project context
        genco_md = _find_genco_md()
        if genco_md:
            parts.append(f"\n# Project Instructions\n{genco_md}")

        # Tool descriptions (only for tools this agent has access to)
        tool_desc = self._get_available_tools_description()
        parts.append(f"\n{tool_desc}")

        if self.plan_mode:
            parts.append(
                "\n# MODE: PLAN MODE\n"
                "You are in plan-only mode. You may read files and explore, "
                "but write_file, edit_file, and bash are BLOCKED. "
                "Focus on analysis and planning."
            )

        return "\n".join(parts)

    def _get_available_tools_description(self) -> str:
        """Generate tool descriptions for only this agent's tools."""
        lines = ["You have access to the following tools:\n"]

        for name in self.tool_names:
            if name in TOOL_REGISTRY:
                tool = TOOL_REGISTRY[name]
                lines.append(f"## {tool.name}")
                lines.append(f"{tool.description}")
                lines.append("Parameters:")
                for p in tool.params:
                    req = "(required)" if p.required else "(optional)"
                    lines.append(f"  - {p.name} ({p.type}): {p.description} {req}")
                lines.append("")
            elif name in self.extra_tools:
                et = self.extra_tools[name]
                lines.append(f"## {et['name']}")
                lines.append(f"{et['description']}")
                if et.get("params"):
                    lines.append("Parameters:")
                    for p in et["params"]:
                        lines.append(f"  - {p['name']} ({p['type']}): {p['description']}")
                lines.append("")

        lines.append("IMPORTANT — To use a tool you MUST write EXACTLY this format:")
        lines.append("")
        lines.append("<tool_call>")
        lines.append('{"name": "tool_name", "args": {"param": "value"}}')
        lines.append("</tool_call>")
        lines.append("")
        lines.append("NEVER put tool calls inside markdown ``` code blocks.")
        lines.append("You can make multiple <tool_call> blocks in one response.")
        lines.append("Wait for tool results before continuing.")
        return "\n".join(lines)

    def _build_messages(self) -> list[dict]:
        """Build the message list for LLM."""
        messages = [{"role": "system", "content": self._build_system_prompt()}]
        messages.extend(self.conversation.get_messages())
        return messages

    def _execute_tool_call(self, name: str, args: dict) -> str:
        """Execute a single tool call with permission checks."""
        # Plan mode blocks
        if self.plan_mode and name in ("write_file", "edit_file", "bash"):
            return f"BLOCKED: {name} is not available in plan mode. Use /act to switch back."

        # Permission check
        if self.permissions.is_denied(name):
            return f"DENIED: {name} has been denied for this session."

        if self.permissions.needs_permission(name):
            # Callback for permission prompt
            prompt_fn = self.callbacks.get("permission_prompt")
            if prompt_fn:
                response = prompt_fn(name, args)
                if response == "deny":
                    return f"DENIED: User denied {name}."
                elif response == "deny_session":
                    self.permissions.deny_session(name)
                    return f"DENIED: {name} denied for this session."
                elif response == "allow_session":
                    self.permissions.allow_session(name)
                elif response == "allow_all":
                    self.permissions.allow_all_for_query()
                # "allow" = one-time, just continue
            else:
                return f"DENIED: {name} requires permission but no prompt handler."

        # Execute
        if name in self.extra_tools:
            handler = self.extra_tools[name]["handler"]
            return handler(**args)
        else:
            return execute_tool(name, args)

    def _check_compaction(self) -> bool:
        """Check if conversation needs compacting."""
        return self.conversation.token_estimate() > COMPACTION_THRESHOLD

    def _compact(self):
        """Compact conversation by summarizing with LLM."""
        llm = get_llm()
        messages = self.conversation.get_messages()
        if not messages:
            return

        # Build summary request
        summary_msgs = [
            {"role": "system", "content": "Summarize the following conversation concisely. "
             "Include key decisions, files modified, problems solved, and current state. "
             "Be specific about file names and changes."},
            {"role": "user", "content": "\n".join(
                f"[{m['role']}]: {m['content'][:500]}" for m in messages
            )},
        ]

        summary = llm.generate(summary_msgs)
        self.conversation.set_summary(summary)
        self.conversation.clear()

        notify = self.callbacks.get("notify")
        if notify:
            notify("Conversation compacted to save context.")

    def run(self, user_message: str) -> str:
        """Full agent loop: process user message through tool iterations."""
        llm = get_llm()

        # Add user message
        self.conversation.add("user", user_message)

        # Retrieve long-term context
        ltm_context = self._get_ltm_context(user_message)
        if ltm_context:
            self.conversation.add("system", f"Relevant context from memory:\n{ltm_context}")

        # Tool loop
        for iteration in range(MAX_TOOL_ITERATIONS):
            messages = self._build_messages()

            # Stream response
            full_response = self._generate_with_streaming(messages)

            # Parse tool calls
            tool_calls = _parse_tool_calls(full_response)

            if not tool_calls:
                # No tools = final answer
                self.conversation.add("assistant", full_response)
                self._save_to_ltm(user_message, full_response)

                # Check compaction
                if self._check_compaction():
                    self._compact()

                self.permissions.reset_query()
                return full_response

            # Process tool calls
            # Strip tool_call XML from the text shown to user
            display_text = TOOL_CALL_RE.sub("", full_response).strip()
            if display_text:
                self.conversation.add("assistant", display_text)

            tool_results = []
            for tc in tool_calls:
                name, args = tc["name"], tc["args"]

                # UI callback: tool start
                on_tool_start = self.callbacks.get("on_tool_start")
                if on_tool_start:
                    on_tool_start(name, args)

                result = self._execute_tool_call(name, args)

                # UI callback: tool result
                on_tool_result = self.callbacks.get("on_tool_result")
                if on_tool_result:
                    on_tool_result(name, result)

                # Git auto-commit for write operations
                if name in ("write_file", "edit_file") and not result.startswith(("Error", "DENIED", "BLOCKED")):
                    filepath = args.get("path", "")
                    if filepath and is_git_repo():
                        commit_msg = f"{name}: {os.path.basename(filepath)}"
                        commit_result = auto_commit([filepath], commit_msg)
                        if commit_result:
                            notify = self.callbacks.get("notify")
                            if notify:
                                notify(commit_result)

                tool_results.append(f"<tool_result name=\"{name}\">\n{result}\n</tool_result>")

            # Feed results back
            results_msg = "\n".join(tool_results)
            self.conversation.add("user", results_msg)

            # Check compaction mid-loop
            if self._check_compaction():
                self._compact()

        # Hit max iterations
        final = "I've reached the maximum number of tool iterations. Here's where I stopped."
        self.conversation.add("assistant", final)
        self.permissions.reset_query()
        return final

    def _generate_with_streaming(self, messages: list[dict]) -> str:
        """Stream LLM response, calling UI callbacks for each token."""
        llm = get_llm()
        on_stream_start = self.callbacks.get("on_stream_start")
        on_stream_token = self.callbacks.get("on_stream_token")
        on_stream_end = self.callbacks.get("on_stream_end")

        if on_stream_start:
            on_stream_start()

        full_response = ""
        for token in llm.stream(messages):
            full_response += token
            if on_stream_token:
                on_stream_token(token)

        if on_stream_end:
            on_stream_end(full_response)

        return full_response

    def _get_ltm_context(self, query: str) -> str:
        """Retrieve relevant context from vector memory."""
        results = self.vector_memory.search(query)
        if not results:
            return ""
        return "\n---\n".join(results)

    def _save_to_ltm(self, user_msg: str, assistant_msg: str):
        """Save interaction to long-term vector memory."""
        # Only save substantive interactions
        if len(assistant_msg) < 50:
            return
        text = f"User: {user_msg[:200]}\nAssistant: {assistant_msg[:500]}"
        self.vector_memory.store(text, {"type": "interaction"})
