"""Tests for rollout function factories."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rollouts.simple import make_simple_rollout, simple_rollout


@pytest.fixture
def mock_document():
    doc = MagicMock()
    doc.text = "What is the capital of France?"
    doc.id = "test-1"
    return doc


@pytest.fixture
def mock_generate():
    result = MagicMock()
    result.text = "Paris is the capital of France."
    result.finish_reason = "stop"
    result.usage = {"prompt_tokens": 10, "completion_tokens": 8}
    return AsyncMock(return_value=result)


def test_simple_rollout(mock_document, mock_generate):
    result = asyncio.run(simple_rollout(mock_document, mock_generate))
    mock_generate.assert_called_once()
    call_payload = mock_generate.call_args[0][0]
    assert call_payload["messages"][0]["role"] == "user"
    assert call_payload["max_tokens"] == 2048


def test_make_simple_rollout_with_system_prompt(mock_document, mock_generate):
    rollout = make_simple_rollout(system_prompt="You are a helpful assistant.")
    asyncio.run(rollout(mock_document, mock_generate))
    call_payload = mock_generate.call_args[0][0]
    assert call_payload["messages"][0]["role"] == "system"
    assert call_payload["messages"][0]["content"] == "You are a helpful assistant."
    assert call_payload["messages"][1]["role"] == "user"


def test_make_simple_rollout_with_template(mock_document, mock_generate):
    rollout = make_simple_rollout(prompt_template="Summarize: [[DOCUMENT]]")
    asyncio.run(rollout(mock_document, mock_generate))
    call_payload = mock_generate.call_args[0][0]
    content = call_payload["messages"][0]["content"]
    assert content.startswith("Summarize: ")
    assert "What is the capital of France?" in content


def test_make_simple_rollout_with_seed(mock_document, mock_generate):
    rollout = make_simple_rollout(seed=42)
    asyncio.run(rollout(mock_document, mock_generate))
    call_payload = mock_generate.call_args[0][0]
    assert call_payload["seed"] == 42


def test_make_simple_rollout_truncation(mock_document, mock_generate):
    mock_document.text = "A" * 100000
    rollout = make_simple_rollout(model_max_context=100, max_tokens=50)
    asyncio.run(rollout(mock_document, mock_generate))
    call_payload = mock_generate.call_args[0][0]
    content = call_payload["messages"][0]["content"]
    # Should be truncated to (100 - 50) * 3 = 150 chars
    assert len(content) <= 150
