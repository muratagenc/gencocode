"""GencoCode v5 - LLM interface using llama-cpp-python directly."""

from config import MODEL_PATH, N_CTX, N_GPU_LAYERS, N_THREADS, TEMPERATURE, MAX_TOKENS, TOP_P, REPEAT_PENALTY

_instance = None


class LLMInterface:
    """Wrapper around llama-cpp-python for chat completion.

    Loads the Llama model on first instantiation. The llama_cpp dependency
    is imported lazily so that modules depending on this file can be loaded
    in environments where llama-cpp-python is not installed (e.g. test
    environments that inject a ScriptedLLM via the _instance singleton).
    """

    def __init__(self):
        from llama_cpp import Llama

        self.model = Llama(
            model_path=MODEL_PATH,
            n_ctx=N_CTX,
            n_gpu_layers=N_GPU_LAYERS,
            n_threads=N_THREADS,
            verbose=False,
        )
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def generate(self, messages: list[dict]) -> str:
        """Blocking chat completion. Returns full response string."""
        response = self.model.create_chat_completion(
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            top_p=TOP_P,
            repeat_penalty=REPEAT_PENALTY,
        )
        usage = response.get("usage", {})
        self.total_prompt_tokens += usage.get("prompt_tokens", 0)
        self.total_completion_tokens += usage.get("completion_tokens", 0)
        return response["choices"][0]["message"]["content"]

    def stream(self, messages: list[dict]):
        """Streaming chat completion. Yields tokens one by one."""
        response = self.model.create_chat_completion(
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            top_p=TOP_P,
            repeat_penalty=REPEAT_PENALTY,
            stream=True,
        )
        for chunk in response:
            delta = chunk["choices"][0].get("delta", {})
            token = delta.get("content", "")
            if token:
                yield token
            usage = chunk.get("usage")
            if usage:
                self.total_prompt_tokens += usage.get("prompt_tokens", 0)
                self.total_completion_tokens += usage.get("completion_tokens", 0)

    def count_tokens(self, text: str) -> int:
        """Count tokens using the model's tokenizer."""
        return len(self.model.tokenize(text.encode("utf-8")))

    def get_usage(self) -> dict:
        """Return cumulative token usage."""
        return {
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
        }


def get_llm() -> LLMInterface:
    """Module-level singleton.

    Returns whatever object is stored in _instance. In production this is
    an LLMInterface backed by llama-cpp-python. In test environments it is
    a ScriptedLLM that replays deterministic responses.
    """
    global _instance
    if _instance is None:
        _instance = LLMInterface()
    return _instance
