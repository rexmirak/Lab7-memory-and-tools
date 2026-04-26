from __future__ import annotations

import httpx
import numpy as np

from config import (
    CHAT_ENDPOINT,
    CHAT_MODEL,
    CHAT_TIMEOUT_SECONDS,
    EMBED_ENDPOINT,
    EMBED_MODEL,
    EMBED_TIMEOUT_SECONDS,
)


def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    model: str = CHAT_MODEL,
) -> dict:
    """Send a chat completion request to Ollama and return the assistant message."""
    payload: dict = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools

    try:
        with httpx.Client(timeout=CHAT_TIMEOUT_SECONDS) as client:
            resp = client.post(CHAT_ENDPOINT, json=payload)
            resp.raise_for_status()
            return resp.json()["message"]
    except httpx.ConnectError:
        raise ConnectionError(
            "Cannot reach Ollama. Is it running? Start with: ollama serve"
        )
    except httpx.TimeoutException:
        raise TimeoutError(f"Ollama request timed out after {CHAT_TIMEOUT_SECONDS:.0f} s.")


def embed(text: str, model: str = EMBED_MODEL) -> np.ndarray:
    """Return the embedding vector for *text* as a 1-D float32 numpy array."""
    payload = {"model": model, "prompt": text}

    try:
        with httpx.Client(timeout=EMBED_TIMEOUT_SECONDS) as client:
            resp = client.post(EMBED_ENDPOINT, json=payload)
            resp.raise_for_status()
            return np.array(resp.json()["embedding"], dtype=np.float32)
    except httpx.ConnectError:
        raise ConnectionError(
            "Cannot reach Ollama. Is it running? Start with: ollama serve"
        )
    except httpx.TimeoutException:
        raise TimeoutError(
            f"Ollama embedding request timed out after {EMBED_TIMEOUT_SECONDS:.0f} s."
        )
