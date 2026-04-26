"""Parts C + D -- Tools demo: tool-calling enabled, no memory."""

from orchestrator import Agent

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools.\n"
    "When the user asks you to compute, fetch, or execute something,\n"
    "use the appropriate tool instead of guessing."
)

DEMO_TURNS = [
    "Calculate (12.5 * 4 - 3) / 2 using the calculator tool.",
    "Run the command: whoami",
]


def main() -> None:
    print("=" * 60)
    print("Parts C+D: Agent with Tools")
    print("=" * 60)
    print("This scripted run uses real Ollama tool-calling with no memory.\n")

    agent = Agent(
        memory_store=None,
        system_prompt=SYSTEM_PROMPT,
        use_tools=True,
    )
    for index, user_message in enumerate(DEMO_TURNS, start=1):
        print(f"Turn {index} | User")
        print(user_message)
        reply = agent.run(user_message)
        print(f"Turn {index} | Agent")
        print(f"{reply}\n")


if __name__ == "__main__":
    main()
