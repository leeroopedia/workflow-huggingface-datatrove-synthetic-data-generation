"""
Chunked rollout function for processing long documents.

Splits long input documents into chunks, generates text for each chunk
sequentially, and stitches the results together. Useful for documents
that exceed the model's context window.
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from datatrove.data import Document
from datatrove.pipeline.inference.types import InferenceResult


async def chunked_rollout(
    document: Document,
    generate: Callable[[dict[str, Any]], Awaitable[InferenceResult]],
    instruction: str = "Rewrite this in a more formal style:",
    max_chars_per_chunk: int = 4000,
    max_tokens: int = 2048,
) -> str:
    """Rollout that chunks long inputs and stitches generations together.

    Each chunk is sent with the instruction and the model is asked to continue
    from the previous generation, producing a coherent output across chunks.

    Args:
        document: Input document to process.
        generate: Callback to send requests to the inference server.
        instruction: Instruction prefix for each chunk.
        max_chars_per_chunk: Maximum characters per chunk.
        max_tokens: Maximum tokens to generate per chunk.

    Returns:
        Concatenated generated text from all chunks.
    """
    text = document.text
    chunks = [
        text[i : i + max_chars_per_chunk]
        for i in range(0, len(text), max_chars_per_chunk)
    ] or [text]

    generations: list[str] = []
    prev_chunk: str | None = None

    for chunk in chunks:
        payload: dict[str, Any] = {
            "messages": [
                {
                    "role": "user",
                    "content": f"{instruction}\n\n{prev_chunk if prev_chunk else ''}{chunk}",
                },
                {
                    "role": "assistant",
                    "content": generations[-1] if generations else "",
                },
            ],
            "continue_final_message": True,
            "add_generation_prompt": False,
            "echo": False,
            "max_tokens": max_tokens,
        }

        result: InferenceResult = await generate(payload)
        generations.append(result.text)
        prev_chunk = chunk

    return "\n".join(generations)
