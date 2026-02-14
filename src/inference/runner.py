"""
Inference runner setup.

Constructs the InferenceRunner pipeline step that orchestrates
rollout function execution, checkpointing, and output writing.
"""

from __future__ import annotations

import logging
from typing import Callable, Any, Awaitable

from datatrove.pipeline.inference.run_inference import InferenceConfig, InferenceRunner
from datatrove.pipeline.writers.disk_base import DiskWriter

logger = logging.getLogger(__name__)


def build_inference_runner(
    rollout_fn: Callable,
    config: InferenceConfig,
    output_writer: DiskWriter,
    checkpoints_local_dir: str | None = None,
    records_per_chunk: int = 500,
    metadata_key: str = "rollout_results",
) -> InferenceRunner:
    """Build an InferenceRunner pipeline step.

    Args:
        rollout_fn: Async function that processes each document through the model.
        config: InferenceConfig specifying server and processing parameters.
        output_writer: Writer for generated output (e.g., ParquetWriter).
        checkpoints_local_dir: Local directory for fault-tolerant checkpointing.
            Set to None to disable checkpointing.
        records_per_chunk: Number of documents per checkpoint chunk.
        metadata_key: Key under which rollout results are stored in document metadata.

    Returns:
        Configured InferenceRunner instance.
    """
    logger.info(
        "Building inference runner: chunk_size=%d, checkpointing=%s",
        records_per_chunk,
        "enabled" if checkpoints_local_dir else "disabled",
    )

    return InferenceRunner(
        rollout_fn=rollout_fn,
        config=config,
        output_writer=output_writer,
        checkpoints_local_dir=checkpoints_local_dir,
        records_per_chunk=records_per_chunk,
        metadata_key=metadata_key,
    )
