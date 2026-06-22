"""The core loop for the Boris Loop starter kit.

The pattern in one screen: build a message list, call the Anthropic API,
inspect the response for `tool_use` blocks, dispatch them, append the
observation, and repeat. The loop exits when the model emits a `finish`
tool call, returns text without a tool call, or hits `max_iters`.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import anthropic

from tools import ALL_TOOLS, TOOL_FUNCTIONS

SYSTEM_PROMPT = (
    "You are a careful assistant with a small toolkit. "
    "You can read files, write files, run shell commands, and fetch web pages. "
    "When you have the final answer, call the `finish` tool with the answer "
    "as its `result` argument. Call finish exactly once at the end."
)


def make_client(api_key: str | None = None) -> anthropic.Anthropic:
    """Build an Anthropic client from an API key or the environment.

    Raises RuntimeError with a clear message if no key is available.
    """
    if api_key is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Export it in your environment "
            "before running boris_loop, or pass api_key= to make_client()."
        )
    return anthropic.Anthropic(api_key=api_key)


def boris_loop(
    task: str,
    *,
    model: str = "claude-sonnet-4-5",
    max_iters: int = 20,
    client: anthropic.Anthropic | None = None,
    verbose: bool = True,
) -> str:
    """Run a tool-use loop until the model finishes or `max_iters` is hit.

    Returns the model's final answer as a string. If the loop runs out of
    iterations, returns "boris_loop: max_iters (N) reached without finish".
    Never raises for normal loop control flow.
    """
    if client is None:
        client = make_client()
    messages: list[dict[str, Any]] = [{"role": "user", "content": task}]

    for i in range(1, max_iters + 1):
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=ALL_TOOLS,
            messages=messages,
        )
        blocks = response.content

        # Check for a `finish` call first; if present, return its result.
        for block in blocks:
            if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == "finish":
                return block.input["result"]

        # Otherwise look for non-finish tool_use blocks to dispatch.
        tool_uses = [
            b for b in blocks
            if getattr(b, "type", None) == "tool_use" and getattr(b, "name", None) != "finish"
        ]
        if not tool_uses:
            # Text-only response: the model gave up its final answer.
            return "".join(b.text for b in blocks if getattr(b, "type", None) == "text")

        # Record the assistant turn (serialized blocks).
        messages.append({
            "role": "assistant",
            "content": [b.model_dump() for b in blocks],
        })
        # Dispatch each tool, collect tool_result blocks.
        tool_results: list[dict[str, Any]] = []
        for block in tool_uses:
            if verbose:
                print(f"iter {i}: tool={block.name}", file=sys.stderr)
            try:
                fn = TOOL_FUNCTIONS[block.name]
                observation = fn(**block.input)
            except KeyError:
                observation = f"error: unknown tool {block.name!r}"
            except Exception as e:  # noqa: BLE001 — surface any tool error to the model
                observation = f"error: {type(e).__name__}: {e}"
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": observation,
            })
        messages.append({"role": "user", "content": tool_results})

    return f"boris_loop: max_iters ({max_iters}) reached without finish"


if __name__ == "__main__":
    print(
        "boris_loop: import this module and call boris_loop(task). "
        "See demo.py for a runnable example.",
        file=sys.stderr,
    )
