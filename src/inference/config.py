"""
Inference server configuration.

Builds InferenceConfig objects that control the inference server type,
model loading, parallelism settings, and concurrency parameters.
"""

from __future__ import annotations

import logging
from typing import Any

from datatrove.pipeline.inference.run_inference import InferenceConfig

logger = logging.getLogger(__name__)


def build_inference_config(
    server_type: str = "vllm",
    model_name_or_path: str = "Qwen/Qwen3-0.6B",
    model_revision: str = "main",
    model_max_context: int = 8192,
    tp: int = 1,
    pp: int = 1,
    dp: int = 1,
    max_concurrent_generations: int = 500,
    max_concurrent_documents: int = 500,
    max_num_seqs: int = 256,
    max_num_batched_tokens: int = 8192,
    gpu_memory_utilization: float = 0.9,
    block_size: int = 16,
    optimization_level: int = 3,
    metric_interval: int = 120,
    rollouts_per_document: int = 1,
    server_log_folder: str | None = None,
    extra_model_kwargs: dict[str, Any] | None = None,
) -> InferenceConfig:
    """Build an InferenceConfig for the inference server.

    Args:
        server_type: Inference backend ('vllm', 'sglang', 'endpoint', 'custom', 'dummy').
        model_name_or_path: HuggingFace model name or local path.
        model_revision: Model revision/branch to use.
        model_max_context: Maximum context window length.
        tp: Tensor parallelism degree.
        pp: Pipeline parallelism degree.
        dp: Data parallelism degree.
        max_concurrent_generations: Max in-flight generation requests.
        max_concurrent_documents: Max documents processed concurrently.
        max_num_seqs: Maximum sequences batched by the server.
        max_num_batched_tokens: Chunked prefill batch size.
        gpu_memory_utilization: Fraction of GPU memory for KV cache.
        block_size: KV cache block size (16 or 32).
        optimization_level: Server optimization level (0=fast startup, 3=best throughput).
        metric_interval: Seconds between metric reports.
        rollouts_per_document: Number of rollouts per document.
        server_log_folder: Directory for server logs.
        extra_model_kwargs: Additional keyword arguments for the model server.

    Returns:
        Configured InferenceConfig instance.
    """
    model_kwargs: dict[str, Any] = {
        "revision": model_revision,
        "dtype": "bfloat16",
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_num_batched_tokens,
        "block-size": block_size,
        "gpu-memory-utilization": gpu_memory_utilization,
        "optimization-level": optimization_level,
    }

    if extra_model_kwargs:
        model_kwargs.update(extra_model_kwargs)

    logger.info(
        "Building inference config: server=%s, model=%s, tp=%d, pp=%d, dp=%d",
        server_type,
        model_name_or_path,
        tp,
        pp,
        dp,
    )

    return InferenceConfig(
        server_type=server_type,
        model_name_or_path=model_name_or_path,
        model_kwargs=model_kwargs,
        model_max_context=model_max_context,
        rollouts_per_document=rollouts_per_document,
        max_concurrent_generations=max_concurrent_generations,
        max_concurrent_documents=max_concurrent_documents,
        metric_interval=metric_interval,
        tp=tp,
        dp=dp,
        pp=pp,
        server_log_folder=server_log_folder,
    )
