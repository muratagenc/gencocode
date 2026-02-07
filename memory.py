"""GencoCode v5 - Dual memory system (conversation + vector)."""

import os
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from datetime import datetime

from config import DB_PATH, EMBEDDING_MODEL, VECTOR_SEARCH_K, COLLECTION_PREFIX, CONVERSATION_BUFFER


class ConversationMemory:
    """Short-term sliding window memory, serializable to JSON."""

    def __init__(self, buffer_size: int = CONVERSATION_BUFFER):
        self.messages: list[dict] = []
        self.summary: str = ""
        self.buffer_size = buffer_size

    def add(self, role: str, content: str):
        """Add a message, auto-trim if over buffer size."""
        self.messages.append({"role": role, "content": content})
        if len(self.messages) > self.buffer_size:
            # Keep system messages and trim oldest non-system
            self.messages = self.messages[-self.buffer_size:]

    def set_summary(self, text: str):
        """Set compaction summary (injected after system prompt)."""
        self.summary = text

    def get_messages(self) -> list[dict]:
        """Return messages with summary prepended if present."""
        msgs = []
        if self.summary:
            msgs.append({
                "role": "system",
                "content": f"Summary of earlier conversation:\n{self.summary}"
            })
        msgs.extend(self.messages)
        return msgs

    def clear(self):
        """Wipe messages but keep summary."""
        self.messages.clear()

    def to_dict(self) -> dict:
        """Serialize for session save."""
        return {
            "messages": list(self.messages),
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ConversationMemory":
        """Restore from session data."""
        mem = cls()
        mem.messages = data.get("messages", [])
        mem.summary = data.get("summary", "")
        return mem

    def token_estimate(self) -> int:
        """Rough token estimate (4 chars per token heuristic)."""
        total = sum(len(m.get("content", "")) for m in self.messages)
        total += len(self.summary)
        return total // 4


class VectorMemory:
    """Long-term persistent memory using ChromaDB, per-agent."""

    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.collection_name = f"{COLLECTION_PREFIX}_{agent_name}"
        os.makedirs(DB_PATH, exist_ok=True)
        self._client = chromadb.PersistentClient(path=DB_PATH)
        self._embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self._embedding_fn,
        )

    def store(self, text: str, metadata: dict = None):
        """Embed and store a text chunk."""
        if not text.strip():
            return
        doc_id = f"{self.agent_name}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        meta = metadata or {}
        meta["timestamp"] = datetime.now().isoformat()
        meta["agent"] = self.agent_name
        self._collection.add(
            documents=[text],
            metadatas=[meta],
            ids=[doc_id],
        )

    def search(self, query: str, k: int = VECTOR_SEARCH_K) -> list[str]:
        """Similarity search, return top-k results."""
        if not query.strip():
            return []
        try:
            count = self._collection.count()
            if count == 0:
                return []
            actual_k = min(k, count)
            results = self._collection.query(
                query_texts=[query],
                n_results=actual_k,
            )
            return results["documents"][0] if results["documents"] else []
        except Exception:
            return []

    def count(self) -> int:
        """Number of stored memories."""
        return self._collection.count()
