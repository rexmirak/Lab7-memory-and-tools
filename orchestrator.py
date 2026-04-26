from __future__ import annotations

import json

import ollama_client
from config import DEFAULT_TOP_K, MEMORY_KEYWORDS
from memory import VectorMemoryStore
from tools import execute_tool, get_tool_schemas_for_ollama

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to memory and tools.\n"
    "When the user asks you to recall something, check the [Retrieved Memories] "
    "block injected into this system prompt. If tools are available, use them "
    "when appropriate rather than guessing."
)


class Agent:
    def __init__(
        self,
        memory_store: VectorMemoryStore | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        use_tools: bool = True,
    ) -> None:
        self.memory = memory_store
        self.system_prompt = system_prompt
        self.use_tools = use_tools
        self.chat_history: list[dict] = []
        self.turn_id: int = 0

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _build_prompt(self, user_message: str) -> list[dict]:
        system_text = self.system_prompt

        if self.memory and len(self.memory) > 0:
            hits = self.memory.search_with_recency(user_message, top_k=DEFAULT_TOP_K)
            memory_block = VectorMemoryStore.format_memory_block(hits)
            if memory_block:
                system_text += "\n\n" + memory_block

        messages: list[dict] = [{"role": "system", "content": system_text}]
        messages.extend(self.chat_history)
        messages.append({"role": "user", "content": user_message})
        return messages

    # ------------------------------------------------------------------
    # Tool handling
    # ------------------------------------------------------------------

    @staticmethod
    def _has_tool_calls(response: dict) -> bool:
        return bool(response.get("tool_calls"))

    @staticmethod
    def _handle_tool_calls(tool_calls: list[dict]) -> list[dict]:
        tool_messages: list[dict] = []
        for tc in tool_calls:
            fn = tc.get("function", tc)
            name = fn.get("name", "unknown")
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}

            result = execute_tool(name, args)
            tool_messages.append(
                {
                    "role": "tool",
                    "content": json.dumps(
                        {"name": result.tool_name, "result": result.result, "error": result.error}
                    ),
                }
            )
            status = "OK" if result.success else f"ERR: {result.error}"
            print(f"  [tool] {name}({args}) -> {status}")

        return tool_messages

    # ------------------------------------------------------------------
    # Memory heuristic
    # ------------------------------------------------------------------

    @staticmethod
    def _should_store_memory(user_message: str, assistant_response: str) -> bool:
        text = user_message.lower()
        recall_questions = (
            "what do you remember",
            "what is my name",
            "what did i tell you",
            "do you remember",
            "recall about me",
        )
        if any(phrase in text for phrase in recall_questions):
            return False
        return any(kw in text for kw in MEMORY_KEYWORDS)

    def _store_memory(self, text: str) -> None:
        if self.memory is None:
            return
        self.memory.add(
            text,
            metadata={
                "source_turn_id": self.turn_id,
                "topic": "",
                "confidence": 1.0,
            },
        )

    # ------------------------------------------------------------------
    # Main orchestration loop
    # ------------------------------------------------------------------

    def run(self, user_message: str) -> str:
        self.turn_id += 1

        messages = self._build_prompt(user_message)
        tools = get_tool_schemas_for_ollama() if self.use_tools else None

        response = ollama_client.chat(messages, tools=tools)

        # If the model requested tool calls, execute them and re-query
        if self.use_tools and self._has_tool_calls(response):
            # Add the assistant's tool-call message to the conversation
            messages.append(response)

            tool_messages = self._handle_tool_calls(response["tool_calls"])
            messages.extend(tool_messages)

            # Second call: model incorporates tool results
            response = ollama_client.chat(messages, tools=tools)

        assistant_text: str = response.get("content", "")

        # Persist conversation turn
        self.chat_history.append({"role": "user", "content": user_message})
        self.chat_history.append({"role": "assistant", "content": assistant_text})

        # Possibly store to memory
        if self._should_store_memory(user_message, assistant_text):
            self._store_memory(user_message)
            print("  [memory] stored user message")

        return assistant_text

    # ------------------------------------------------------------------
    # Interactive REPL
    # ------------------------------------------------------------------

    def chat_loop(self) -> None:
        print("Agent ready. Type 'quit' or 'exit' to stop.\n")
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break

            if user_input.lower() in ("quit", "exit", "q"):
                print("Bye!")
                break
            if not user_input:
                continue

            reply = self.run(user_input)
            print(f"Agent: {reply}\n")
