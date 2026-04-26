"""Scripted class demo using real Ollama calls.

Run:
    source .venv/bin/activate
    python demo_class.py

This exercises memory, embeddings, chat completions, and tool calls without
requiring live typing during class.
"""

from __future__ import annotations

from memory import VectorMemoryStore
from orchestrator import Agent


SYSTEM_PROMPT = (
    "You are a concise class-demo assistant with memory and tools. "
    "Use tools for calculations and shell/date requests. "
    "Use retrieved memories when the user asks what you remember."
)


DEMO_TURNS = [
    "My name is Karim. I prefer metric units and concise answers. Please remember that.",
    "Calculate sqrt(144)+2**3 for me.",
    "Run the command: date",
    "What do you remember about me?",
]


def main() -> None:
    print("=" * 60)
    print("Lab 7 Class Demo: Real Ollama + Memory + Tools")
    print("=" * 60)

    store = VectorMemoryStore()
    agent = Agent(memory_store=store, system_prompt=SYSTEM_PROMPT, use_tools=True)

    for turn_number, user_message in enumerate(DEMO_TURNS, start=1):
        print(f"\nTurn {turn_number} | User")
        print(user_message)
        reply = agent.run(user_message)
        print(f"Turn {turn_number} | Agent")
        print(reply)

    print("\nDemo summary")
    print(f"Stored memories: {len(store)}")
    print(f"Conversation turns: {len(agent.chat_history) // 2}")


if __name__ == "__main__":
    main()
