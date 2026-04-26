import os

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5:397b-cloud")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_TIMEOUT_SECONDS = float(os.getenv("CHAT_TIMEOUT_SECONDS", "120"))
EMBED_TIMEOUT_SECONDS = float(os.getenv("EMBED_TIMEOUT_SECONDS", "60"))

FAISS_DIMENSION = 768  # nomic-embed-text output dimension
DEFAULT_TOP_K = 5

CHAT_ENDPOINT = f"{OLLAMA_BASE_URL}/api/chat"
EMBED_ENDPOINT = f"{OLLAMA_BASE_URL}/api/embeddings"

# Safety limits for tools
SAFE_DIRECTORY = "/tmp/lab7_safe"
WEB_FETCH_TIMEOUT = 10.0
WEB_FETCH_MAX_SIZE = 1_000_000  # 1 MB
SHELL_WHITELIST = {"echo", "date", "whoami", "ls"}

# Memory heuristic keywords that suggest a turn is worth remembering
MEMORY_KEYWORDS = [
    "prefer", "like", "dislike", "always", "never", "favorite",
    "my name", "i am", "i'm", "remember", "don't forget",
    "i work", "i live", "i use", "i want", "i need",
]
