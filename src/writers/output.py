"""
Output writer configuration for generated data.

Configures ParquetWriter to write inference results to HuggingFace Hub
or local storage with incremental uploads and configurable file sizes.
"""

from __future__ import annotations

import logging

from datatrove.pipeline.writers import ParquetWriter

logger = logging.getLogger(__name__)

MB = 1024 * 1024


def build_parquet_writer(
    output_folder: str,
    output_filename: str = "data/${rank}_${chunk_index}.parquet",
    expand_metadata: bool = True,
    max_file_size: int = 256 * MB,
    batch_size: int = 1000,
    compression: str = "snappy",
) -> ParquetWriter:
    """Build a ParquetWriter for inference output.

    Args:
        output_folder: Destination path. Use 'hf://datasets/<repo_id>' for
            direct HuggingFace Hub uploads, or a local/S3 path.
        output_filename: Filename template with ${rank} and ${chunk_index} placeholders.
        expand_metadata: Whether to flatten rollout_results metadata into columns.
        max_file_size: Maximum Parquet file size in bytes (default ~256MB).
        batch_size: Number of rows per write batch.
        compression: Parquet compression codec ('snappy', 'gzip', 'zstd', etc.).

    Returns:
        Configured ParquetWriter instance.
    """
    logger.info(
        "Building output writer: folder=%s, max_size=%dMB",
        output_folder,
        max_file_size // MB,
    )

    return ParquetWriter(
        output_folder=output_folder,
        output_filename=output_filename,
        expand_metadata=expand_metadata,
        max_file_size=max_file_size,
        batch_size=batch_size,
        compression=compression,
    )
