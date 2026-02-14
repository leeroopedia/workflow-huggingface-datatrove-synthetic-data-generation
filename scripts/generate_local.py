#!/usr/bin/env python3
"""
Simplified local generation script for quick single-GPU experimentation.

This is a minimal entry point that runs the pipeline locally without Slurm
dependencies. For full control over all parameters, use scripts/generate.py.

Usage:
    python scripts/generate_local.py \
        --input-dataset simplescaling/s1K-1.1 \
        --prompt-column question \
        --model Qwen/Qwen3-0.6B \
        --output-dataset my-synthetic-data \
        --max-examples 100
"""

from __future__ import annotations

import argparse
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
    parser = argparse.ArgumentParser(
        description="Generate synthetic data locally on a single GPU.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input-dataset", required=True, help="HuggingFace dataset name")
    parser.add_argument("--prompt-column", default="text", help="Column with prompt text")
    parser.add_argument("--input-split", default="train", help="Dataset split")
    parser.add_argument("--input-config", default=None, help="Dataset config/subset")
    parser.add_argument("--model", required=True, help="Model name or path")
    parser.add_argument("--output-dataset", required=True, help="Output HF dataset name")
    parser.add_argument("--max-examples", type=int, default=-1, help="Max examples (-1 for all)")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max tokens per generation")
    parser.add_argument("--system-prompt", default=None, help="System prompt")
    parser.add_argument("--prompt-template", default=None, help="Template with [[DOCUMENT]]")
    parser.add_argument("--output-dir", default="data", help="Local output directory")
    parser.add_argument("--examples-per-chunk", type=int, default=50, help="Docs per checkpoint")
    args = parser.parse_args()

    from datatrove.executor import LocalPipelineExecutor
    from datatrove.pipeline.inference.run_inference import InferenceConfig, InferenceRunner
    from datatrove.pipeline.readers import HuggingFaceDatasetReader
    from datatrove.pipeline.writers import ParquetWriter

    from src.rollouts.simple import make_simple_rollout
    from src.utils.hf_helpers import check_hf_auth, resolve_repo_id, ensure_repo_exists

    MB = 1024 * 1024

    check_hf_auth()
    full_repo_id = resolve_repo_id(args.output_dataset)
    ensure_repo_exists(full_repo_id, private=True)

    rollout_fn = make_simple_rollout(
        system_prompt=args.system_prompt,
        prompt_template=args.prompt_template,
        max_tokens=args.max_tokens,
    )

    model_safe = args.model.replace("/", "_")
    run_dir = Path(args.output_dir) / model_safe
    inference_logs_path = str(run_dir / "inference_logs")
    checkpoints_path = str(run_dir / "checkpoints")

    dataset_options: dict = {"split": args.input_split}
    if args.input_config:
        dataset_options["name"] = args.input_config

    pipeline = [
        HuggingFaceDatasetReader(
            dataset=args.input_dataset,
            dataset_options=dataset_options,
            text_key=args.prompt_column,
            limit=args.max_examples,
        ),
        InferenceRunner(
            rollout_fn=rollout_fn,
            config=InferenceConfig(
                server_type="vllm",
                model_name_or_path=args.model,
                model_kwargs={"max_num_seqs": 256, "enforce-eager": True},
                server_log_folder=str(run_dir / "server_logs"),
            ),
            records_per_chunk=args.examples_per_chunk,
            checkpoints_local_dir=checkpoints_path,
            output_writer=ParquetWriter(
                output_folder=f"hf://datasets/{full_repo_id}",
                output_filename="data/${rank}_${chunk_index}.parquet",
                expand_metadata=True,
                max_file_size=MB,
                batch_size=10,
            ),
        ),
    ]

    executor = LocalPipelineExecutor(
        pipeline=pipeline,
        logging_dir=inference_logs_path,
        tasks=1,
        workers=1,
    )

    logger.info("Starting local generation with model %s...", args.model)
    executor.run()
    logger.info("Done! Output: https://huggingface.co/datasets/%s", full_repo_id)


if __name__ == "__main__":
    main()
