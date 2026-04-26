from __future__ import annotations

import uuid
from datetime import datetime, timezone

import faiss
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

import ollama_client
from config import FAISS_DIMENSION, DEFAULT_TOP_K


class MemoryEntry(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    text: str
    embedding: list[float] = Field(default_factory=list, repr=False)
    metadata: dict = Field(default_factory=dict)


class VectorMemoryStore:
    """FAISS-backed vector memory with L2-normalized embeddings for cosine similarity."""

    def __init__(self, dimension: int = FAISS_DIMENSION) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.entries: list[MemoryEntry] = []

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def add(self, text: str, metadata: dict | None = None) -> str:
        vec = ollama_client.embed(text)
        vec = self._l2_normalize(vec)

        meta = metadata or {}
        meta.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        meta.setdefault("topic", "")
        meta.setdefault("confidence", 1.0)
        meta.setdefault("source_turn_id", 0)

        entry = MemoryEntry(
            text=text,
            embedding=vec.tolist(),
            metadata=meta,
        )

        self.index.add(vec.reshape(1, -1))
        self.entries.append(entry)
        return entry.id

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[tuple[MemoryEntry, float]]:
        if len(self.entries) == 0:
            return []

        vec = ollama_client.embed(query)
        vec = self._l2_normalize(vec).reshape(1, -1)

        k = min(top_k, len(self.entries))
        scores, indices = self.index.search(vec, k)

        results: list[tuple[MemoryEntry, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append((self.entries[idx], float(score)))
        return results

    def search_with_recency(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        recency_weight: float = 0.3,
    ) -> list[tuple[MemoryEntry, float]]:
        """Combine cosine similarity with a recency bonus.

        Recency is linearly scaled so the newest entry gets 1.0 and the
        oldest gets 0.0.  The final score is:
            (1 - recency_weight) * similarity + recency_weight * recency
        """
        if len(self.entries) == 0:
            return []

        vec = ollama_client.embed(query)
        vec = self._l2_normalize(vec).reshape(1, -1)

        n = len(self.entries)
        scores, indices = self.index.search(vec, n)

        combined: list[tuple[MemoryEntry, float]] = []
        for rank, (sim, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0:
                continue
            # recency: position in entries list (later = more recent)
            recency = idx / max(n - 1, 1)
            final = (1 - recency_weight) * float(sim) + recency_weight * recency
            combined.append((self.entries[idx], final))

        combined.sort(key=lambda x: x[1], reverse=True)
        return combined[:top_k]

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    @staticmethod
    def format_memory_block(entries: list[tuple[MemoryEntry, float]]) -> str:
        if not entries:
            return ""

        lines = ["[Retrieved Memories]"]
        for i, (entry, score) in enumerate(entries, 1):
            ts = entry.metadata.get("timestamp", "unknown")
            lines.append(f"  {i}. (score={score:.3f}, time={ts})")
            lines.append(f"     {entry.text}")
        lines.append("[End of Memories]")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        if norm == 0:
            return vec
        return (vec / norm).astype(np.float32)

    def __len__(self) -> int:
        return len(self.entries)
