#!/usr/bin/env python3
"""
Generate synthetic data using LLM inference with datatrove.

This is the main entry point for the synthetic data generation pipeline.
It reads an input dataset from HuggingFace Hub, runs LLM inference on each
document using vLLM or SGLang, and writes the results as Parquet files.

Usage:
    # View all options
    python scripts/generate.py --help

    # Local execution on a single GPU
    python scripts/generate.py \
        --input-dataset-name simplescaling/s1K-1.1 \
        --prompt-column question \
        --model-name-or-path Qwen/Qwen3-0.6B \
        --output-dataset-name s1K-synthetic \
        --tasks 1 --workers 1 --local-execution

    # With a prompt template
    python scripts/generate.py \
        --input-dataset-name Salesforce/wikitext \
        --input-dataset-config wikitext-2-v1 \
        --prompt-column text \
        --prompt-template "Summarize the following document: [[DOCUMENT]]" \
        --model-name-or-path Qwen/Qwen3-0.6B \
        --output-dataset-name wikitext-summaries \
        --tasks 1 --workers 1 --local-execution

    # Slurm cluster execution
    python scripts/generate.py \
        --input-dataset-name simplescaling/s1K-1.1 \
        --prompt-column question \
        --model-name-or-path Qwen/Qwen3-4B-Thinking-2507 \
        --output-dataset-name s1K-dataforge \
        --tasks 20 --workers 10
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable

import typer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Add project root to path for imports
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main(
    # Input dataset
    input_dataset_name: str = "simplescaling/s1K-1.1",
    input_dataset_config: str | None = None,
    input_dataset_split: str = "train",
    prompt_column: str = "question",
    prompt_template: str | None = None,
    system_prompt: str | None = None,
    max_examples: int = -1,
    # Output
    output_dataset_name: str = "s1K-synthetic",
    output_private: bool = True,
    output_dir: str = "data",
    # Inference server
    server_type: str = "vllm",
    model_name_or_path: str = "Qwen/Qwen3-0.6B",
    model_revision: str = "main",
    model_max_context: int = 32768,
    trust_remote_code: bool = False,
    # Parallelism
    tp: int = 1,
    pp: int = 1,
    dp: int = 1,
    nodes_per_task: int = 1,
    # Server tuning
    max_concurrent_generations: int = 500,
    max_concurrent_documents: int = 500,
    max_num_seqs: int = 256,
    max_num_batched_tokens: int = 8192,
    gpu_memory_utilization: float = 0.9,
    block_size: int = 16,
    optimization_level: int = 3,
    metric_interval: int = 120,
    # Generation parameters
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    max_tokens: int = 16384,
    rollouts_per_document: int = 1,
    seed: int | None = None,
    # Processing
    examples_per_chunk: int = 500,
    tasks: int = 10,
    workers: int = 10,
    local_execution: bool = False,
    # Slurm
    name: str = "synth",
    time: str = "12:00:00",
    qos: str = "low",
    # Monitoring
    enable_monitoring: bool = False,
    benchmark_mode: bool = False,
) -> None:
    """Generate synthetic data using LLM inference with datatrove."""
    from transformers import GenerationConfig

    from datatrove.pipeline.inference.dataset_card_generator import (
        InferenceDatasetCardGenerator,
        InferenceDatasetCardParams,
    )
    from datatrove.pipeline.inference.run_inference import InferenceConfig, InferenceRunner
    from datatrove.pipeline.readers import HuggingFaceDatasetReader
    from datatrove.pipeline.writers import ParquetWriter

    from src.utils.hf_helpers import check_hf_auth, resolve_repo_id, ensure_repo_exists
    from src.utils.validation import validate_parallelism_config

    MB = 1024 * 1024

    # --- Validate and setup ---
    full_repo_id = None
    if benchmark_mode:
        enable_monitoring = False
    else:
        check_hf_auth()
        full_repo_id = resolve_repo_id(output_dataset_name)
        ensure_repo_exists(full_repo_id, private=output_private)

    if local_execution:
        import torch

        available_gpus = torch.cuda.device_count()
        if available_gpus == 0:
            raise ValueError("Local execution requires at least one CUDA GPU.")
        tp = min(tp, available_gpus)
        pp = 1
        nodes_per_task = 1
        logger.info("Local execution on %d GPUs", available_gpus)
    else:
        validate_parallelism_config(tp=tp, pp=pp, dp=dp, nodes_per_task=nodes_per_task)

    # --- Resolve generation parameters from model config ---
    generation_config = GenerationConfig.from_pretrained(
        model_name_or_path, revision=model_revision, trust_remote_code=trust_remote_code
    )
    temperature = temperature if temperature is not None else getattr(generation_config, "temperature", 1.0)
    top_p = top_p if top_p is not None else getattr(generation_config, "top_p", 1.0)
    top_k = top_k if top_k is not None else getattr(generation_config, "top_k", -1)

    # --- Build rollout function ---
    from src.rollouts.simple import make_simple_rollout

    rollout_fn = make_simple_rollout(
        system_prompt=system_prompt,
        prompt_template=prompt_template,
        model_max_context=model_max_context,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=seed,
    )

    # --- Setup paths ---
    model_safe = model_name_or_path.replace("/", "_")
    run_dir = Path(output_dir) / model_safe
    output_path = f"hf://datasets/{full_repo_id}" if not benchmark_mode else str(run_dir / "output")
    checkpoints_path = str(run_dir / "checkpoints")
    inference_logs_path = run_dir / "inference_logs"
    datacard_logs_path = run_dir / "datacard_logs"

    # --- Build model kwargs ---
    model_kwargs: dict[str, Any] = {
        "revision": model_revision,
        "dtype": "bfloat16",
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_num_batched_tokens,
        "block-size": block_size,
        "gpu-memory-utilization": gpu_memory_utilization,
        "optimization-level": optimization_level,
    }

    if not local_execution and nodes_per_task > 1:
        model_kwargs["distributed-executor-backend"] = "ray"
        os.environ["RAY_ADDRESS"] = "auto"

    # --- Build inference config ---
    inference_config = InferenceConfig(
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
        server_log_folder=str(inference_logs_path / "server_logs"),
    )

    # --- Build pipeline ---
    inference_pipeline = [
        HuggingFaceDatasetReader(
            dataset=input_dataset_name,
            dataset_options={"name": input_dataset_config, "split": input_dataset_split},
            text_key=prompt_column,
            limit=max_examples,
        ),
        InferenceRunner(
            rollout_fn=rollout_fn,
            config=inference_config,
            records_per_chunk=examples_per_chunk,
            checkpoints_local_dir=checkpoints_path if not benchmark_mode else None,
            output_writer=ParquetWriter(
                output_folder=output_path,
                output_filename="data/${rank}_${chunk_index}.parquet",
                expand_metadata=True,
                max_file_size=MB if local_execution else 256 * MB,
                batch_size=10 if local_execution else 1000,
            ),
        ),
    ]

    # --- Dataset card pipeline ---
    dataset_card_params = InferenceDatasetCardParams(
        output_repo_id=full_repo_id,
        input_dataset_name=input_dataset_name,
        input_dataset_split=input_dataset_split,
        input_dataset_config=input_dataset_config,
        prompt_column=prompt_column,
        prompt_template=prompt_template,
        system_prompt=system_prompt,
        model_name=model_name_or_path,
        model_revision=model_revision,
        generation_kwargs={
            "max_tokens": max_tokens,
            "model_max_context": model_max_context,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "seed": seed,
        },
        stats_path=str(inference_logs_path / "stats.json"),
    )

    datacard_pipeline = [InferenceDatasetCardGenerator(params=dataset_card_params)]

    # --- Execute ---
    if local_execution:
        from datatrove.executor import LocalPipelineExecutor

        executor = LocalPipelineExecutor(
            pipeline=inference_pipeline,
            logging_dir=str(inference_logs_path),
            tasks=tasks,
            workers=workers,
        )
        logger.info("Starting local inference...")
        executor.run()

        if not benchmark_mode:
            datacard_executor = LocalPipelineExecutor(
                pipeline=datacard_pipeline,
                logging_dir=str(datacard_logs_path),
                tasks=1,
                workers=1,
            )
            datacard_executor.run()

        logger.info("Completed successfully!")
    else:
        from datatrove.executor import SlurmPipelineExecutor

        gpus_per_node = validate_parallelism_config(tp, pp, dp, nodes_per_task)

        inference_executor = SlurmPipelineExecutor(
            pipeline=inference_pipeline,
            logging_dir=str(inference_logs_path),
            tasks=tasks,
            workers=workers,
            time=time,
            partition="hopper-prod",
            max_array_launch_parallel=True,
            qos=qos,
            job_name=f"{name}_inference",
            cpus_per_task=gpus_per_node * 11,
            mem_per_cpu_gb=22,
            gpus_per_task=gpus_per_node,
            nodes_per_task=nodes_per_task,
        )
        logger.info("Submitting Slurm inference job...")
        inference_executor.run()

        if enable_monitoring:
            from datatrove.pipeline.inference.progress_monitor import InferenceProgressMonitor

            monitor_pipeline = [
                InferenceProgressMonitor(
                    params=dataset_card_params,
                    max_examples=max_examples,
                    update_interval=3600,
                )
            ]
            monitor_pipeline[0].inference_job_id = inference_executor.job_id

            SlurmPipelineExecutor(
                pipeline=monitor_pipeline,
                logging_dir=str(run_dir / "monitor_logs"),
                tasks=1,
                workers=1,
                time="7-00:00:00",
                partition="hopper-cpu",
                qos=qos,
                job_name=f"{name}_monitor",
                cpus_per_task=1,
                sbatch_args={"mem-per-cpu": "4G"},
            ).run()

        if not benchmark_mode:
            SlurmPipelineExecutor(
                pipeline=datacard_pipeline,
                logging_dir=str(datacard_logs_path),
                tasks=1,
                workers=1,
                time="0:10:00",
                partition="hopper-cpu",
                qos=qos,
                job_name=f"{name}_datacard",
                cpus_per_task=1,
                depends=inference_executor,
                run_on_dependency_fail=False,
                sbatch_args={"mem-per-cpu": "4G"},
            ).run()

        logger.info("Slurm jobs submitted. Inference job ID: %s", inference_executor.job_id)


if __name__ == "__main__":
    typer.run(main)
