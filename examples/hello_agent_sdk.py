# /// script
# requires-python = ">=3.10"
# dependencies = ["claude-agent-sdk"]
# ///
"""Hello world for the Claude Agent SDK. Unlike agent_loop.py, this calls a hosted model."""

import asyncio
import sys

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    ResultMessage,
    TextBlock,
    query,
)

PROMPT = "Say hello to the world in one short, friendly sentence."

OPTIONS = ClaudeAgentOptions(
    system_prompt="You are a friendly greeter.",
    tools=[],  # No built-in tools: no shell, no file access.
    setting_sources=[],  # Ignore CLAUDE.md and settings files on this machine.
    max_turns=1,
)


async def main() -> int:
    succeeded = False
    # query() runs the loop that run_agent() in agent_loop.py writes by hand,
    # yielding each message as it arrives.
    async for message in query(prompt=PROMPT, options=OPTIONS):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    print(block.text)
        elif isinstance(message, ResultMessage):
            # Check is_error: subtype can be "success" even when the API call failed.
            succeeded = not message.is_error
            print(f"[{'done' if succeeded else 'failed'}, {message.num_turns} turn(s)]")
    return 0 if succeeded else 1


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except ClaudeSDKError as exc:
        sys.exit(f"Error: {exc}")
