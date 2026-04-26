"""Part A -- Baseline demo: no memory, no tools."""

from orchestrator import Agent

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer concisely. "
    "You do not have tools, so do not claim to check external state."
)

DEMO_TURNS = [
    "In one sentence, explain what a conversational agent is.",
    "Can you check the current system date? Answer honestly in one sentence.",
]


def main() -> None:
    print("=" * 60)
    print("Part A: Baseline Agent (no memory, no tools)")
    print("=" * 60)
    print("This scripted run uses real Ollama calls with no memory and no tools.\n")

    agent = Agent(
        memory_store=None,
        system_prompt=SYSTEM_PROMPT,
        use_tools=False,
    )
    for index, user_message in enumerate(DEMO_TURNS, start=1):
        print(f"Turn {index} | User")
        print(user_message)
        reply = agent.run(user_message)
        print(f"Turn {index} | Agent")
        print(f"{reply}\n")


if __name__ == "__main__":
    main()
