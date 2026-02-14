#!/usr/bin/env python3
"""
Advanced generation script using chunked rollouts for long documents.

Demonstrates how to use the chunked rollout function to split long documents
into segments, generate text for each segment, and stitch the results together.

Usage:
    python scripts/generate_chunked.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main() -> None:
    from datatrove.data import Document
    from datatrove.executor.local import LocalPipelineExecutor
    from datatrove.pipeline.inference.run_inference import InferenceConfig, InferenceRunner
    from datatrove.pipeline.writers import JsonlWriter

    from src.rollouts.chunked import chunked_rollout

    OUTPUT_PATH = "data/chunked_output"
    LOGS_PATH = "data/chunked_logs"
    CHECKPOINTS_PATH = "data/chunked_checkpoints"

    # Example: process a list of documents
    documents = [
        Document(text="What is the weather in Tokyo? " * 50, id=str(i))
        for i in range(10)
    ]

    config = InferenceConfig(
        server_type="vllm",
        model_name_or_path="Qwen/Qwen3-0.6B",
        model_max_context=8192,
        metric_interval=120,
        max_concurrent_generations=500,
    )

    executor = LocalPipelineExecutor(
        pipeline=[
            documents,
            InferenceRunner(
                rollout_fn=chunked_rollout,
                config=config,
                records_per_chunk=5,
                checkpoints_local_dir=CHECKPOINTS_PATH,
                output_writer=JsonlWriter(
                    OUTPUT_PATH,
                    output_filename="${rank}_chunk_${chunk_index}.jsonl",
                ),
            ),
        ],
        logging_dir=LOGS_PATH,
        tasks=1,
    )

    logger.info("Starting chunked generation...")
    executor.run()
    logger.info("Chunked generation complete! Output at: %s", OUTPUT_PATH)


if __name__ == "__main__":
    main()
