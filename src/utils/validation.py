"""
Configuration validation utilities.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

MAX_GPUS_PER_NODE = 8


def validate_parallelism_config(
    tp: int,
    pp: int,
    dp: int,
    nodes_per_task: int,
) -> int:
    """Validate tensor/pipeline/data parallelism settings and compute GPUs per node.

    Args:
        tp: Tensor parallelism degree.
        pp: Pipeline parallelism degree.
        dp: Data parallelism degree.
        nodes_per_task: Number of nodes allocated per task.

    Returns:
        Number of GPUs required per node.

    Raises:
        ValueError: If the configuration is invalid.
    """
    if tp < 1:
        raise ValueError(f"tp must be >= 1, got {tp}")
    if pp < 1:
        raise ValueError(f"pp must be >= 1, got {pp}")
    if dp < 1:
        raise ValueError(f"dp must be >= 1, got {dp}")
    if nodes_per_task < 1:
        raise ValueError(f"nodes_per_task must be >= 1, got {nodes_per_task}")

    total_gpus = tp * pp * dp

    if total_gpus > MAX_GPUS_PER_NODE * nodes_per_task:
        raise ValueError(
            f"TPxPPxDP ({tp}x{pp}x{dp}={total_gpus}) exceeds available GPUs. "
            f"Max GPUs = {MAX_GPUS_PER_NODE * nodes_per_task} "
            f"(nodes_per_task={nodes_per_task})."
        )

    if total_gpus % nodes_per_task != 0:
        raise ValueError(
            f"TPxPPxDP ({tp}x{pp}x{dp}={total_gpus}) must be divisible "
            f"by nodes_per_task ({nodes_per_task})."
        )

    gpus_per_node = total_gpus // nodes_per_task

    if gpus_per_node > MAX_GPUS_PER_NODE:
        raise ValueError(
            f"gpus_per_node ({gpus_per_node}) exceeds MAX_GPUS_PER_NODE "
            f"({MAX_GPUS_PER_NODE}). Increase nodes_per_task or reduce tp/pp."
        )

    if tp > MAX_GPUS_PER_NODE:
        logger.warning(
            "tp (%d) exceeds MAX_GPUS_PER_NODE (%d). "
            "This uses slower inter-node GPU communication.",
            tp,
            MAX_GPUS_PER_NODE,
        )

    return gpus_per_node
