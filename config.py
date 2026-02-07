"""GencoCode v5 - Configuration constants."""

import os

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.expanduser("~/models/Qwen2.5-7B-Instruct-Q5_K_M.gguf")
DB_PATH = os.path.join(BASE_DIR, "agent_memory_db")
SESSIONS_DIR = os.path.join(BASE_DIR, "sessions")
WORKSPACE_DIR = os.path.join(BASE_DIR, "workspace")
PROJECTS_DIR = os.path.join(BASE_DIR, "projects")
LOG_FILE = os.path.join(BASE_DIR, "genco.log")
HISTORY_FILE = os.path.join(BASE_DIR, ".genco_history")

# ── LLM ────────────────────────────────────────────────────────────────
N_CTX = 8192
N_GPU_LAYERS = 35
N_THREADS = 8
TEMPERATURE = 0.1
MAX_TOKENS = 2048
TOP_P = 0.95
REPEAT_PENALTY = 1.1

# ── Agent ──────────────────────────────────────────────────────────────
MAX_TOOL_ITERATIONS = 15
COMPACTION_THRESHOLD = 6000  # tokens before auto-compaction
CONVERSATION_BUFFER = 20     # max messages in sliding window

# ── Memory ─────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
VECTOR_SEARCH_K = 3
COLLECTION_PREFIX = "genco"

# ── Permissions ────────────────────────────────────────────────────────
SAFE_TOOLS = {"read_file", "glob", "grep", "list_dir", "repo_map"}
ASK_TOOLS = {"write_file", "edit_file", "bash"}

# ── UI ─────────────────────────────────────────────────────────────────
APP_NAME = "GencoCode"
VERSION = "0.1.0"
MAX_TOOL_OUTPUT_DISPLAY = 500   # chars shown in UI for tool results
MAX_TOOL_OUTPUT_STORE = 3000    # chars stored in messages
