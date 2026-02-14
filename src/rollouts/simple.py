"""
Simple rollout function for single-request-per-document inference.

Constructs a chat-style prompt from each document and sends one
generation request to the inference server.
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

from datatrove.data import Document
from datatrove.pipeline.inference.types import InferenceResult

logger = logging.getLogger(__name__)


def make_simple_rollout(
    system_prompt: str | None = None,
    prompt_template: str | None = None,
    model_max_context: int = 8192,
    max_tokens: int = 16384,
    temperature: float = 1.0,
    top_k: int = -1,
    top_p: float = 1.0,
    seed: int | None = None,
) -> Callable:
    """Create a simple rollout function with the given generation parameters.

    This factory produces an async rollout function that captures generation
    parameters in its closure. Each document is sent as a single user message,
    optionally wrapped with a prompt template and system prompt.

    Args:
        system_prompt: Optional system prompt prepended to the conversation.
        prompt_template: Optional template with [[DOCUMENT]] placeholder.
        model_max_context: Model's max context length (used for truncation).
        max_tokens: Maximum tokens to generate per request.
        temperature: Sampling temperature.
        top_k: Top-k sampling parameter (-1 to disable).
        top_p: Top-p (nucleus) sampling parameter.
        seed: Random seed for reproducible generation.

    Returns:
        An async rollout function compatible with InferenceRunner.
    """

    async def rollout(
        document: Document,
        generate: Callable[[dict[str, Any]], Awaitable[InferenceResult]],
    ) -> InferenceResult:
        messages: list[dict[str, str]] = []

        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})

        # Handle pre-formatted message lists
        if isinstance(document.text, list) and all(
            isinstance(msg, dict) for msg in document.text
        ):
            if prompt_template:
                raise ValueError("Prompt template is not supported for message lists")
            messages.extend(document.text)
        else:
            content = document.text
            if prompt_template:
                content = prompt_template.replace("[[DOCUMENT]]", content)

            # Truncate content if it exceeds the context budget
            char_budget = (model_max_context - max_tokens) * 3
            if len(content) > char_budget:
                last_newline = content.rfind("\n", 0, char_budget)
                content = (
                    content[:last_newline] if last_newline != -1 else content[:char_budget]
                )
                logger.warning(
                    "Truncated document %s to %d chars (budget: %d)",
                    document.id,
                    len(content),
                    char_budget,
                )

            messages.append({"role": "user", "content": content})

        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
        }
        if seed is not None:
            payload["seed"] = seed

        return await generate(payload)

    return rollout


async def simple_rollout(
    document: Document,
    generate: Callable[[dict[str, Any]], Awaitable[InferenceResult]],
) -> InferenceResult:
    """Basic rollout that sends a single request per document.

    Uses default generation parameters (max_tokens=2048). For customizable
    parameters, use make_simple_rollout() instead.

    Args:
        document: Input document to process.
        generate: Callback to send requests to the inference server.

    Returns:
        InferenceResult with the generated text.
    """
    return await generate(
        {
            "messages": [{"role": "user", "content": document.text}],
            "max_tokens": 2048,
        }
    )
