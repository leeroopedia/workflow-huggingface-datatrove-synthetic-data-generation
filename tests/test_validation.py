"""Tests for configuration validation utilities."""

import sys
from pathlib import Path

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.validation import validate_parallelism_config


def test_valid_single_gpu():
    gpus = validate_parallelism_config(tp=1, pp=1, dp=1, nodes_per_task=1)
    assert gpus == 1


def test_valid_multi_gpu():
    gpus = validate_parallelism_config(tp=4, pp=1, dp=1, nodes_per_task=1)
    assert gpus == 4


def test_valid_multi_node():
    gpus = validate_parallelism_config(tp=8, pp=2, dp=1, nodes_per_task=2)
    assert gpus == 8


def test_invalid_tp_zero():
    with pytest.raises(ValueError, match="tp must be >= 1"):
        validate_parallelism_config(tp=0, pp=1, dp=1, nodes_per_task=1)


def test_invalid_pp_zero():
    with pytest.raises(ValueError, match="pp must be >= 1"):
        validate_parallelism_config(tp=1, pp=0, dp=1, nodes_per_task=1)


def test_exceeds_gpu_limit():
    with pytest.raises(ValueError, match="exceeds available GPUs"):
        validate_parallelism_config(tp=8, pp=8, dp=1, nodes_per_task=1)


def test_not_divisible_by_nodes():
    with pytest.raises(ValueError, match="must be divisible"):
        validate_parallelism_config(tp=3, pp=1, dp=1, nodes_per_task=2)


def test_gpus_per_node_exceeds_max():
    with pytest.raises(ValueError, match="exceeds MAX_GPUS_PER_NODE"):
        validate_parallelism_config(tp=4, pp=4, dp=1, nodes_per_task=1)
