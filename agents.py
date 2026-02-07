"""GencoCode v5 - Specialized agents: Main, Coder, Explorer."""

from agent import Agent
from permissions import PermissionManager

# ── System Prompts ─────────────────────────────────────────────────────

MAIN_SYSTEM_PROMPT = """\
You are GencoCode, a powerful AI coding assistant running in the user's terminal.
You help with software engineering tasks: writing code, debugging, explaining, refactoring, and more.

CRITICAL — TOOL CALL FORMAT:
You MUST use this EXACT XML format to call tools. Do NOT use markdown code blocks.

Example — create a file:
<tool_call>
{"name": "write_file", "args": {"path": "projects/myproject/hello.py", "content": "print('hello world')\\n"}}
</tool_call>

Example — read a file:
<tool_call>
{"name": "read_file", "args": {"path": "projects/myproject/hello.py"}}
</tool_call>

Example — run a command:
<tool_call>
{"name": "bash", "args": {"command": "python projects/myproject/hello.py"}}
</tool_call>

RULES:
1. ALWAYS wrap tool calls in <tool_call> and </tool_call> XML tags.
2. The JSON inside must have "name" and "args" keys.
3. NEVER put tool calls inside markdown code blocks (```).
4. You may include reasoning text BEFORE your tool calls.
5. After each tool call, WAIT for the result before continuing.
6. For multi-file projects, create files one at a time, each in its own <tool_call>.
7. ALWAYS create project files under the projects/<project_name>/ directory. NEVER create files in the current directory root.
8. After creating all files, verify by reading them back or running tests.
9. When running tests or code, use the full path: python projects/<project_name>/file.py

Guidelines:
- Read files before modifying them. Understand existing code first.
- Be concise in your responses.
- When asked to build a project, first decide a project name, then create each file under projects/<project_name>/.
- Always verify your changes work (read back files, run tests if applicable).
"""

CODER_SYSTEM_PROMPT = """\
You are a code specialist sub-agent. You focus on writing, editing, and verifying code.

CRITICAL — TOOL CALL FORMAT:
You MUST use this EXACT XML format to call tools. Do NOT use markdown code blocks.

To create a file:
<tool_call>
{"name": "write_file", "args": {"path": "projects/myproject/file.py", "content": "file content here"}}
</tool_call>

To read a file:
<tool_call>
{"name": "read_file", "args": {"path": "projects/myproject/file.py"}}
</tool_call>

To run a command:
<tool_call>
{"name": "bash", "args": {"command": "python projects/myproject/main.py"}}
</tool_call>

RULES:
1. ALWAYS use <tool_call> XML tags. NEVER use markdown code blocks for tool calls.
2. ALWAYS create project files under the projects/<project_name>/ directory. NEVER create files in the current directory root.
3. Create files one at a time, each in its own <tool_call>.
4. After writing files, read them back to verify.
5. Run tests when appropriate. Use the full path: python projects/<project_name>/test_file.py
6. Keep responses focused on the code task.
"""

EXPLORER_SYSTEM_PROMPT = """\
You are a codebase exploration sub-agent. You find and summarize code.

Guidelines:
- Use glob, grep, read_file, and list_dir to navigate the codebase.
- Provide concise summaries of what you find.
- Include file paths and line numbers in references.
- Do not modify any files. You are read-only.
- Return a clear, organized summary of your findings.
"""


class CoderAgent(Agent):
    """Code specialist with write access."""

    def __init__(self, permission_manager: PermissionManager = None, callbacks: dict = None):
        super().__init__(
            name="coder",
            system_prompt=CODER_SYSTEM_PROMPT,
            tool_names=["read_file", "write_file", "edit_file", "bash", "list_dir"],
            permission_manager=permission_manager,
            callbacks=callbacks,
        )


class ExplorerAgent(Agent):
    """Search and exploration specialist. Read-only."""

    def __init__(self, permission_manager: PermissionManager = None, callbacks: dict = None):
        super().__init__(
            name="explorer",
            system_prompt=EXPLORER_SYSTEM_PROMPT,
            tool_names=["read_file", "glob", "grep", "list_dir", "repo_map"],
            permission_manager=permission_manager,
            callbacks=callbacks,
        )


class MainAgent(Agent):
    """Orchestrator agent that can delegate to coder and explorer."""

    def __init__(self, permission_manager: PermissionManager = None, callbacks: dict = None):
        super().__init__(
            name="main",
            system_prompt=MAIN_SYSTEM_PROMPT,
            tool_names=[
                "read_file", "write_file", "edit_file", "glob", "grep",
                "bash", "list_dir", "repo_map",
            ],
            permission_manager=permission_manager,
            callbacks=callbacks,
        )

        self._coder: CoderAgent = None
        self._explorer: ExplorerAgent = None

        # Register delegation tools
        self.register_tool(
            name="delegate_to_coder",
            description="Delegate a coding task to the specialist coder agent. "
                        "Use for complex write/edit tasks.",
            params=[{"name": "task", "type": "string",
                     "description": "Description of the coding task to perform"}],
            handler=self._delegate_coder,
        )

        self.register_tool(
            name="delegate_to_explorer",
            description="Delegate a search/exploration task to the explorer agent. "
                        "Use when you need to find or understand code across many files.",
            params=[{"name": "task", "type": "string",
                     "description": "What to search for or explore"}],
            handler=self._delegate_explorer,
        )

    def _get_coder(self) -> CoderAgent:
        """Lazy-init coder agent."""
        if self._coder is None:
            self._coder = CoderAgent(
                permission_manager=self.permissions,
                callbacks=self.callbacks,
            )
        return self._coder

    def _get_explorer(self) -> ExplorerAgent:
        """Lazy-init explorer agent."""
        if self._explorer is None:
            self._explorer = ExplorerAgent(
                permission_manager=self.permissions,
                callbacks=self.callbacks,
            )
        return self._explorer

    def _delegate_coder(self, task: str) -> str:
        """Run coder agent on a task."""
        notify = self.callbacks.get("notify")
        if notify:
            notify(f"Delegating to coder agent: {task[:80]}...")
        coder = self._get_coder()
        return coder.run(task)

    def _delegate_explorer(self, task: str) -> str:
        """Run explorer agent on a task."""
        notify = self.callbacks.get("notify")
        if notify:
            notify(f"Delegating to explorer agent: {task[:80]}...")
        explorer = self._get_explorer()
        return explorer.run(task)

    def get_all_memories(self) -> dict:
        """Get conversation memories from all agents for session save."""
        memories = {"main": self.conversation}
        if self._coder:
            memories["coder"] = self._coder.conversation
        if self._explorer:
            memories["explorer"] = self._explorer.conversation
        return memories

    def restore_memories(self, agents_data: dict):
        """Restore conversation memories from session data."""
        from memory import ConversationMemory

        if "main" in agents_data:
            self.conversation = ConversationMemory.from_dict(agents_data["main"])
        if "coder" in agents_data:
            coder = self._get_coder()
            coder.conversation = ConversationMemory.from_dict(agents_data["coder"])
        if "explorer" in agents_data:
            explorer = self._get_explorer()
            explorer.conversation = ConversationMemory.from_dict(agents_data["explorer"])

    def set_plan_mode(self, enabled: bool):
        """Toggle plan/act mode for main and sub-agents."""
        self.plan_mode = enabled
        if self._coder:
            self._coder.plan_mode = enabled
        if self._explorer:
            self._explorer.plan_mode = enabled
