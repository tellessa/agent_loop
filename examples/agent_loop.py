"""A small agent loop: mock by default, or a local Ollama model. Standard library only."""

# Malformed model output is bad data, not a caller's type mistake, so it raises
# ValueError, which main() catches and the tests expect.
# ruff: noqa: TRY004

import argparse
import json
import sys
from collections.abc import Callable
from typing import Any
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

Message = dict[str, Any]
Backend = Callable[[list[Message]], Message]
PROMPT = "What do seven apples cost? Look up the price, then calculate the total."
SYSTEM = (
    "You are a shop assistant. Use tools for prices and arithmetic; never invent prices. "
    "Prices and totals are in USD cents. Report the final answer in dollars. "
    "If a tool reports an error, correct the arguments or explain the limitation."
)
PRICES = {"apple": 80, "banana": 35, "orange": 100}


def lookup_price(item: str) -> dict[str, int]:
    if not isinstance(item, str) or item not in PRICES:
        raise ValueError("Unknown item; choose apple, banana, or orange.")
    return {"unit_price_cents": PRICES[item]}


def calculate_total(unit_price_cents: int, quantity: int) -> dict[str, int]:
    for name, value in (("unit_price_cents", unit_price_cents), ("quantity", quantity)):
        if type(value) is not int or not 0 <= value <= 1_000_000:
            raise ValueError(f"{name} must be an integer from 0 to 1000000.")
    return {"total_cents": unit_price_cents * quantity}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_price",
            "description": "Look up one item's unit price in USD cents.",
            "parameters": {
                "type": "object",
                "properties": {"item": {"type": "string", "enum": list(PRICES)}},
                "required": ["item"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_total",
            "description": "Multiply a unit price in USD cents by a quantity.",
            "parameters": {
                "type": "object",
                "properties": {
                    name: {"type": "integer", "minimum": 0, "maximum": 1_000_000}
                    for name in ("unit_price_cents", "quantity")
                },
                "required": ["unit_price_cents", "quantity"],
                "additionalProperties": False,
            },
        },
    },
]


def mock_chat(messages: list[Message]) -> Message:
    """Scripted model decisions; the tools and their returned values are real."""
    results = [m for m in messages if m["role"] == "tool"]
    if not results:
        name, arguments = "lookup_price", {"item": "apple"}
    elif len(results) == 1:
        price = json.loads(results[-1]["content"])["unit_price_cents"]
        name, arguments = "calculate_total", {"unit_price_cents": price, "quantity": 7}
    else:
        cents = json.loads(results[-1]["content"])["total_cents"]
        return {"role": "assistant", "content": f"Seven apples cost ${cents / 100:.2f}."}
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }


def ollama_chat(messages: list[Message], model: str) -> Message:
    payload = {
        "model": model, "messages": messages, "tools": TOOLS,
        "stream": False, "options": {"temperature": 0},
    }
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    # Bypass environment proxies: this demo only talks to the local Ollama server.
    with build_opener(ProxyHandler({})).open(request, timeout=120) as response:
        body = json.load(response)
    if not isinstance(body, dict):
        raise ValueError("Ollama response must be a JSON object.")
    if body.get("error"):
        raise RuntimeError(f"Ollama: {body['error']}")
    message = body.get("message")
    if not isinstance(message, dict):
        raise ValueError("Ollama response has no message object.")
    return message


def execute_tool(call: Any) -> Message:
    if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
        raise ValueError("Malformed tool call: expected a function object.")
    function = call["function"]
    name, arguments = function.get("name"), function.get("arguments")
    if not isinstance(name, str):
        raise ValueError("Malformed tool call: expected a function name.")
    result: dict[str, Any]
    try:
        if name not in ("lookup_price", "calculate_total"):
            raise ValueError(f"Unknown tool: {name}")
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        # Explicit dispatch is the trust boundary; never eval model-generated code.
        if name == "lookup_price":
            result = lookup_price(**arguments)
        else:
            result = calculate_total(**arguments)
    except (TypeError, ValueError) as exc:
        result = {"error": str(exc)}
    print(f"  tool {name}({arguments!r}) -> {json.dumps(result)}")
    return {"role": "tool", "tool_name": name, "content": json.dumps(result)}


def run_agent(prompt: str, chat: Backend, max_turns: int = 8) -> str:
    if max_turns < 1:
        raise ValueError("max_turns must be positive.")
    messages: list[Message] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
    ]
    for turn in range(1, max_turns + 1):
        print(f"\n[turn {turn}] asking the model")
        assistant = chat(messages)
        if not isinstance(assistant, dict) or assistant.get("role") != "assistant":
            raise ValueError("Expected an assistant message.")
        calls = assistant.get("tool_calls", [])
        content = assistant.get("content", "")
        if not isinstance(calls, list) or not isinstance(content, str):
            raise ValueError("Expected a tool_calls list and string content.")
        # Keep the entire message, including any model-specific thinking fields.
        messages.append(assistant)
        if content:
            print(f"  assistant: {content}")
        if not calls:
            if not content.strip():
                raise ValueError("Model returned neither tool calls nor an answer.")
            return content
        if len(calls) > 8:
            raise ValueError("Model requested more than eight tools in one turn.")
        for call in calls:
            messages.append(execute_tool(call))
        # The next model request includes its earlier calls AND our tool results.
    raise RuntimeError(f"Stopped after {max_turns} model turns without a final answer.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "ollama"), default="mock")
    parser.add_argument("--model", default="qwen3:4b", help="Local Ollama model tag")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--max-turns", type=int, default=8)
    args = parser.parse_args()
    if args.backend == "mock" and args.prompt != PROMPT:
        parser.error("Mock mode only supports the default seven-apples prompt.")
    if args.max_turns < 1:
        parser.error("--max-turns must be positive")
    if args.backend == "ollama" and "cloud" in args.model.lower():
        parser.error("Use a downloaded local model, not a cloud model.")
    chat: Backend = mock_chat
    if args.backend == "ollama":
        chat = lambda messages: ollama_chat(messages, args.model)
    print(f"Backend: {args.backend}\nTask: {args.prompt}")
    try:
        run_agent(args.prompt, chat, args.max_turns)
    except (URLError, OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if args.backend == "ollama":
            print("Check Ollama is running and the model is downloaded.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
