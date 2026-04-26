from __future__ import annotations

import ast
import math
import operator
import os
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
from pydantic import BaseModel, Field

from config import (
    SAFE_DIRECTORY,
    SHELL_WHITELIST,
    WEB_FETCH_MAX_SIZE,
    WEB_FETCH_TIMEOUT,
)

# ======================================================================
# Data models
# ======================================================================


class ToolSchema(BaseModel):
    name: str
    description: str
    parameters: dict = Field(
        default_factory=dict,
        description="JSON-Schema style parameter specification",
    )


class ToolResult(BaseModel):
    tool_name: str
    success: bool
    result: Any = None
    error: str | None = None


# ======================================================================
# Tool registry
# ======================================================================

TOOL_REGISTRY: dict[str, dict] = {}


def register_tool(
    name: str,
    description: str,
    parameters: dict,
    handler: Callable[..., Any],
) -> None:
    TOOL_REGISTRY[name] = {
        "schema": ToolSchema(
            name=name,
            description=description,
            parameters=parameters,
        ),
        "handler": handler,
    }


def execute_tool(name: str, arguments: dict) -> ToolResult:
    if name not in TOOL_REGISTRY:
        return ToolResult(
            tool_name=name,
            success=False,
            error=f"Unknown tool: {name}",
        )
    handler = TOOL_REGISTRY[name]["handler"]
    try:
        result = handler(**arguments)
        return ToolResult(tool_name=name, success=True, result=result)
    except Exception as exc:
        return ToolResult(tool_name=name, success=False, error=str(exc))


def get_tool_schemas_for_ollama() -> list[dict]:
    """Format every registered tool into Ollama's expected tool-calling schema."""
    schemas: list[dict] = []
    for entry in TOOL_REGISTRY.values():
        ts: ToolSchema = entry["schema"]
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": ts.name,
                    "description": ts.description,
                    "parameters": ts.parameters,
                },
            }
        )
    return schemas


# ======================================================================
# Pre-existing tools
# ======================================================================


def _get_current_time() -> str:
    return datetime.now(timezone.utc).isoformat()


register_tool(
    name="get_current_time",
    description="Returns the current UTC date and time in ISO-8601 format.",
    parameters={
        "type": "object",
        "properties": {},
        "required": [],
    },
    handler=_get_current_time,
)


def _read_file(path: str) -> str:
    os.makedirs(SAFE_DIRECTORY, exist_ok=True)
    resolved = Path(path).resolve()
    safe = Path(SAFE_DIRECTORY).resolve()

    if ".." in Path(path).parts:
        raise ValueError("Path traversal (..) is not allowed.")
    if not str(resolved).startswith(str(safe)):
        raise ValueError(
            f"Access denied. Only files under {SAFE_DIRECTORY} may be read."
        )
    if not resolved.is_file():
        raise FileNotFoundError(f"No such file: {path}")

    return resolved.read_text(encoding="utf-8")


register_tool(
    name="read_file",
    description=(
        f"Read the contents of a file. Only files inside {SAFE_DIRECTORY} are allowed."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute path to the file."},
        },
        "required": ["path"],
    },
    handler=_read_file,
)


def _web_fetch(url: str) -> str:
    if not url.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")

    with httpx.Client(timeout=WEB_FETCH_TIMEOUT, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        text = resp.text
        if len(text) > WEB_FETCH_MAX_SIZE:
            text = text[:WEB_FETCH_MAX_SIZE] + "\n... [truncated]"
        return text


register_tool(
    name="web_fetch",
    description="Fetch the text content of a URL (HTTP/HTTPS only).",
    parameters={
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "The URL to fetch."},
        },
        "required": ["url"],
    },
    handler=_web_fetch,
)


def _shell_command(command: str) -> str:
    parts = shlex.split(command)
    if not parts:
        raise ValueError("Empty command.")
    executable = parts[0]
    if executable not in SHELL_WHITELIST:
        raise PermissionError(
            f"Command '{executable}' is not allowed. "
            f"Permitted: {', '.join(sorted(SHELL_WHITELIST))}"
        )
    proc = subprocess.run(
        parts,
        capture_output=True,
        text=True,
        timeout=10,
    )
    output = proc.stdout
    if proc.stderr:
        output += f"\n[stderr] {proc.stderr}"
    return output.strip()


register_tool(
    name="shell_command",
    description=(
        "Run a shell command. Only whitelisted commands are allowed: "
        + ", ".join(sorted(SHELL_WHITELIST))
        + "."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to run.",
            },
        },
        "required": ["command"],
    },
    handler=_shell_command,
)

# ======================================================================
# Calculator tool
# ======================================================================

# Supported binary operators
_SAFE_BINOPS: dict[type, Callable] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

# Supported unary operators
_SAFE_UNARYOPS: dict[type, Callable] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Allowed function names → implementations (radian-based)
_SAFE_FUNCTIONS: dict[str, Callable] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sqrt": math.sqrt,
    "log": math.log,
    "abs": abs,
    "round": round,
}

# Allowed constants
_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _safe_eval_node(node: ast.AST, degree_mode: bool = False) -> float:
    """Recursively evaluate an AST node using only allowed operations."""

    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body, degree_mode)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unknown name: '{node.id}'")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _SAFE_BINOPS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = _safe_eval_node(node.left, degree_mode)
        right = _safe_eval_node(node.right, degree_mode)
        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ZeroDivisionError("division by zero")
        return _SAFE_BINOPS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _SAFE_UNARYOPS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        return _SAFE_UNARYOPS[op_type](_safe_eval_node(node.operand, degree_mode))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls are allowed.")
        fname = node.func.id
        if fname not in _SAFE_FUNCTIONS:
            raise ValueError(f"Unknown function: '{fname}'")
        args = [_safe_eval_node(a, degree_mode) for a in node.args]

        # Convert degrees to radians for trig functions when requested
        if degree_mode and fname in ("sin", "cos", "tan"):
            args = [math.radians(a) for a in args]

        return float(_SAFE_FUNCTIONS[fname](*args))

    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def _calculate_expression(expression: str, degree_mode: bool = False) -> float:
    expression = expression.strip()
    if not expression:
        raise ValueError("Expression is empty.")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression: {exc}")

    return _safe_eval_node(tree, degree_mode)


register_tool(
    name="calculate_expression",
    description=(
        "Safely evaluate an arithmetic expression. Supports +, -, *, /, //, %, ** "
        "and functions: sin, cos, tan, sqrt, log, abs, round, pi, e. "
        "Set degree_mode=true to interpret trig arguments as degrees."
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "The arithmetic expression to evaluate.",
            },
            "degree_mode": {
                "type": "boolean",
                "description": "If true, trig arguments are in degrees. Default false.",
                "default": False,
            },
        },
        "required": ["expression"],
    },
    handler=_calculate_expression,
)


# ======================================================================
# Student task: implement and register a new tool
# ======================================================================
#
# Task for students:
#   1. Complete the function below.
#   2. Add a register_tool(...) call for it, following the examples above.
#   3. Restart the demo and ask the agent to use the new tool.
#
# Suggested behavior: return simple text statistics for a string, such as
# character count, word count, and sentence count.


def placeholder(text: str) -> dict[str, int]:
    raise NotImplementedError("Student task: implement this tool.")


# Example registration skeleton:
#
# register_tool(
#     name="text_statistics",
#     description="Return character, word, and sentence counts for text.",
#     parameters={
#         "type": "object",
#         "properties": {
#             "text": {
#                 "type": "string",
#                 "description": "The text to analyze.",
#             },
#         },
#         "required": ["text"],
#     },
#     handler=placeholder,
# )
