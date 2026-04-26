"""Part B -- Memory demo: FAISS vector memory enabled, no tools."""

from memory import VectorMemoryStore
from orchestrator import Agent

SYSTEM_PROMPT = (
    "You are a helpful assistant with memory capabilities.\n"
    "You can remember things the user tells you across turns.\n"
    "When relevant memories are retrieved they appear in a\n"
    "[Retrieved Memories] block in this system prompt."
)

DEMO_TURNS = [
    "My name is Karim and I prefer dark mode. Please remember that.",
    "What do you remember about me? Answer in bullets.",
]


def main() -> None:
    print("=" * 60)
    print("Part B: Agent with Memory (FAISS VDB)")
    print("=" * 60)
    print("This scripted run stores a preference, embeds it, and retrieves it.\n")

    store = VectorMemoryStore()
    agent = Agent(
        memory_store=store,
        system_prompt=SYSTEM_PROMPT,
        use_tools=False,
    )
    for index, user_message in enumerate(DEMO_TURNS, start=1):
        print(f"Turn {index} | User")
        print(user_message)
        reply = agent.run(user_message)
        print(f"Turn {index} | Agent")
        print(f"{reply}\n")

    print(f"Stored memories: {len(store)}")


if __name__ == "__main__":
    main()
