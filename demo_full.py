"""Part E -- Full integration demo: memory + tools."""

from memory import VectorMemoryStore
from orchestrator import Agent

SYSTEM_PROMPT = (
    "You are a powerful assistant with both memory and tools.\n"
    "You remember user preferences across the conversation and can\n"
    "call tools to compute, fetch, read files, and run safe commands.\n"
    "When relevant memories exist they appear in a [Retrieved Memories]\n"
    "block in this system prompt. Use them to personalize responses."
)

DEMO_TURNS = [
    "My name is Karim and I prefer metric units. Please remember that.",
    "Calculate pi * 5**2 using the calculator tool.",
    "What is my name and what units do I prefer?",
]


def main() -> None:
    print("=" * 60)
    print("Part E: Full Agent (Memory + Tools)")
    print("=" * 60)
    print("This scripted run combines real memory retrieval and tool calls.\n")

    store = VectorMemoryStore()
    agent = Agent(
        memory_store=store,
        system_prompt=SYSTEM_PROMPT,
        use_tools=True,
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
