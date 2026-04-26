"""Compare raw FAISS VDB memory vs Mem0 on the same set of conversation turns.

Run:  python memory_comparison.py

This script stores several user preferences, then queries both systems
and prints side-by-side results so students can see the trade-offs.
"""

from __future__ import annotations

from mem0 import Memory as Mem0Memory

from memory import VectorMemoryStore

# ======================================================================
# Test data: sample conversation turns containing preferences
# ======================================================================

TURNS = [
    "My name is Karim and I study at GUC.",
    "I prefer dark-mode themes in every application I use.",
    "My favorite programming language is Python, especially for data work.",
    "I always drink green tea while studying, never coffee.",
    "I'm working on a generative AI course project about multi-agent systems.",
    "I dislike overly verbose documentation; keep things concise.",
]

QUERIES = [
    "What is the user's name?",
    "What theme does the user prefer?",
    "What does the user like to drink?",
    "What programming language does the user prefer?",
    "What is the user working on?",
]


def run_faiss_memory() -> dict[str, list[str]]:
    print("=" * 60)
    print("FAISS VectorMemoryStore")
    print("=" * 60)

    store = VectorMemoryStore()

    for i, turn in enumerate(TURNS):
        store.add(turn, metadata={"source_turn_id": i})
        print(f"  [stored] {turn[:60]}...")

    results: dict[str, list[str]] = {}
    for query in QUERIES:
        hits = store.search(query, top_k=2)
        print(f"\n  Q: {query}")
        texts: list[str] = []
        for entry, score in hits:
            print(f"    -> ({score:.3f}) {entry.text}")
            texts.append(entry.text)
        results[query] = texts

    return results


def run_mem0_memory() -> dict[str, list[str]]:
    """Use Mem0 with its default (in-process) configuration."""
    print("\n" + "=" * 60)
    print("Mem0 Memory")
    print("=" * 60)

    # Mem0 can be configured to use different LLMs / vector stores.
    # Here we use the simplest in-process config so students can compare
    # without extra infrastructure. In production you would point Mem0
    # at Ollama or an external provider.
    # NOTE: Mem0 by default requires an OpenAI key for its internal
    # extraction LLM. If that is unavailable we fall back gracefully.

    try:
        mem = Mem0Memory()
    except Exception as exc:
        print(f"  [skip] Mem0 init failed ({exc}). This is expected if no")
        print("         OPENAI_API_KEY is set.  Mem0 uses an LLM internally")
        print("         to extract facts from raw text.")
        return {}

    user_id = "lab7_student"

    for turn in TURNS:
        mem.add(turn, user_id=user_id)
        print(f"  [stored] {turn[:60]}...")

    results: dict[str, list[str]] = {}
    for query in QUERIES:
        hits = mem.search(query, user_id=user_id, limit=2)
        print(f"\n  Q: {query}")
        texts: list[str] = []
        for hit in hits.get("results", hits) if isinstance(hits, dict) else hits:
            text = hit.get("memory", hit.get("text", str(hit)))
            score = hit.get("score", "n/a")
            print(f"    -> ({score}) {text}")
            texts.append(text)
        results[query] = texts

    return results


def main() -> None:
    print("\n*** Lab 7 -- Memory Comparison: Raw FAISS vs Mem0 ***\n")

    faiss_results = run_faiss_memory()

    # Mem0 comparison (may require OPENAI_API_KEY)
    mem0_results = run_mem0_memory()

    # ------------------------------------------------------------------
    # Side-by-side summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Side-by-Side Summary")
    print("=" * 60)
    for query in QUERIES:
        print(f"\nQuery: {query}")
        faiss_top = faiss_results.get(query, ["(none)"])
        mem0_top = mem0_results.get(query, ["(Mem0 unavailable)"])
        print(f"  FAISS top-1 : {faiss_top[0][:80]}")
        print(f"  Mem0  top-1 : {mem0_top[0][:80] if mem0_top else '(none)'}")

    # ------------------------------------------------------------------
    # When to prefer each approach
    # ------------------------------------------------------------------
    print(
        """
====================================================================
When to prefer each approach
====================================================================
Raw FAISS VDB:
  + Full control over embeddings, scoring, and metadata filtering
  + No external API keys or paid services required
  + Easy to debug and tune (recency weighting, topic filtering)
  - You must handle fact extraction and deduplication yourself
  - Stores raw text chunks, not structured facts

Mem0:
  + Automatically extracts and deduplicates structured facts
  + Handles memory updates and contradictions (e.g., "I moved to Berlin")
  + Production-ready with managed hosting option
  - Requires an LLM for extraction (API key / cost)
  - Less transparent -- harder to debug ranking decisions
  - External dependency adds latency
====================================================================
"""
    )


if __name__ == "__main__":
    main()
