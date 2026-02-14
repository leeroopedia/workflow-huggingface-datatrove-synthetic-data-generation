# Synthetic Data Generation with Datatrove

> End-to-end pipeline for generating synthetic training data at scale using LLM inference with vLLM or SGLang backends.

## Overview

### What is this?

This workflow automates the process of generating synthetic data from existing datasets using large language models. It reads documents from a HuggingFace dataset, sends them through an LLM inference server (vLLM or SGLang), and writes the generated results as Parquet files back to HuggingFace Hub. Built on top of HuggingFace's [datatrove](https://github.com/huggingface/datatrove) library, it handles fault-tolerant checkpointing, distributed multi-node execution, and automatic dataset card generation.

### Why use this?

Generating synthetic data at scale requires orchestrating many moving parts: managing GPU-backed inference servers, batching requests efficiently, resuming from failures, and organizing outputs. Without this workflow, you would need to write custom code to handle concurrent API calls, implement checkpointing logic, manage Slurm job dependencies, and build HuggingFace Hub upload pipelines from scratch.

### When to use this?

Use this workflow when you need to:

- Generate completions, summaries, or translations from an existing dataset using an LLM
- Run inference at scale across multiple GPUs or nodes
- Produce synthetic training data with automatic checkpointing and fault tolerance

**Example use cases:**

- Generating reasoning traces for a math dataset using a thinking model
- Creating summaries of long documents in a corpus
- Translating a dataset into multiple languages using an instruction-tuned model
- Augmenting training data with model-generated paraphrases or continuations

---

## Quick Start

### Prerequisites

- Python 3.10+
- At least one NVIDIA GPU with CUDA support
- A HuggingFace account with a write-capable access token (`HF_TOKEN`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-datatrove-synthetic-data-generation.git
cd workflow-huggingface-datatrove-synthetic-data-generation
pip install -r requirements.txt
```

Set your HuggingFace token:

```bash
export HF_TOKEN="hf_your_write_token_here"
```

### Basic Usage

```bash
# Generate synthetic data locally on a single GPU
python scripts/generate.py \
    --input-dataset-name simplescaling/s1K-1.1 \
    --prompt-column question \
    --model-name-or-path Qwen/Qwen3-0.6B \
    --output-dataset-name my-synthetic-data \
    --tasks 1 --workers 1 --local-execution
```

Or use the simplified local script:

```bash
python scripts/generate_local.py \
    --input-dataset simplescaling/s1K-1.1 \
    --prompt-column question \
    --model Qwen/Qwen3-0.6B \
    --output-dataset my-synthetic-data \
    --max-examples 100
```

---

## Project Structure

```
workflow-huggingface-datatrove-synthetic-data-generation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default pipeline configuration
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── reader.py             # Input dataset reader configuration
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── config.py             # Inference server configuration builder
│   │   └── runner.py             # InferenceRunner pipeline step builder
│   ├── rollouts/
│   │   ├── __init__.py
│   │   ├── simple.py             # Single-request rollout function
│   │   └── chunked.py            # Multi-chunk rollout for long documents
│   ├── writers/
│   │   ├── __init__.py
│   │   └── output.py             # Parquet output writer configuration
│   └── utils/
│       ├── __init__.py
│       ├── hf_helpers.py         # HuggingFace auth and repo management
│       └── validation.py         # Parallelism configuration validation
├── scripts/
│   ├── generate.py               # Full-featured CLI entry point (local + Slurm)
│   ├── generate_local.py         # Simplified local-only entry point
│   └── generate_chunked.py       # Chunked rollout example
└── tests/
    ├── __init__.py
    ├── test_validation.py        # Parallelism config validation tests
    └── test_rollouts.py          # Rollout function tests
```

**Why this structure?** The pipeline is organized by responsibility: `data/` handles input reading, `inference/` manages server configuration, `rollouts/` contains the document processing logic, and `writers/` handles output. This separation makes it straightforward to swap components (e.g., use a different rollout strategy or output format) without modifying the rest of the pipeline.

---

## Configuration

### Configuration File

The `config/default.yaml` file documents all configurable parameters with their defaults. Parameters can be overridden via CLI flags on `scripts/generate.py`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--input-dataset-name` | HuggingFace dataset to read from | `simplescaling/s1K-1.1` |
| `--prompt-column` | Column containing prompt text | `question` |
| `--model-name-or-path` | Model to use for generation | `Qwen/Qwen3-0.6B` |
| `--server-type` | Inference backend (vllm, sglang, endpoint) | `vllm` |
| `--max-tokens` | Maximum tokens per generation | `16384` |
| `--tp` | Tensor parallelism (GPUs for model sharding) | `1` |
| `--pp` | Pipeline parallelism (stages across nodes) | `1` |
| `--dp` | Data parallelism (model replicas) | `1` |
| `--local-execution` | Run on local machine instead of Slurm | `false` |
| `--examples-per-chunk` | Documents per checkpoint chunk | `500` |
| `--prompt-template` | Template with `[[DOCUMENT]]` placeholder | `null` |
| `--system-prompt` | System prompt prepended to conversations | `null` |

---

## Detailed Usage

### Step-by-Step Pipeline

The pipeline executes six stages:

1. **Configure Input Dataset** - Load source data from HuggingFace Hub using `HuggingFaceDatasetReader`. Specify the dataset name, split, and prompt column.

2. **Launch Inference Server** - Start a vLLM or SGLang server process that loads the model with configurable tensor/pipeline parallelism and memory settings.

3. **Execute Rollout Functions** - For each document, run the rollout function asynchronously. The rollout constructs the API payload and calls the inference server. Multiple documents are processed concurrently.

4. **Checkpoint and Cache Results** - Completed documents are written to local chunk files at configurable intervals. A SQLite-backed request cache prevents re-sending completed generations on retry.

5. **Write Output Data** - Upload completed chunks as Parquet files to HuggingFace Hub incrementally as they finish.

6. **Generate Dataset Card** - After inference completes, generate a dataset card with model config, generation parameters, and job statistics.

### Input Data Formats

The `--prompt-column` should point to a column containing one of:

**Plain string (single-turn):**
```json
{"question": "What color is the sky?"}
```

**Plain string with template:**
```bash
--prompt-template "Summarize the following document: [[DOCUMENT]]"
```

**Message list (multi-turn chat):**
```json
{"messages": [
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello!"},
    {"role": "user", "content": "What color is the sky?"}
]}
```

### Slurm Cluster Execution

For large-scale production workloads:

```bash
python scripts/generate.py \
    --input-dataset-name simplescaling/s1K-1.1 \
    --prompt-column question \
    --model-name-or-path Qwen/Qwen3-4B-Thinking-2507 \
    --output-dataset-name s1K-dataforge \
    --tasks 20 --workers 10 \
    --enable-monitoring
```

This submits three Slurm jobs:
- **inference** (GPU array job): Main data processing
- **monitor** (CPU job): Live progress tracking on the dataset card
- **datacard** (CPU job): Final dataset card generation after inference completes

### Multi-Node Inference

For models that require more than one node:

```bash
python scripts/generate.py \
    --model-name-or-path meta-llama/Llama-3.1-70B-Instruct \
    --tp 8 --pp 2 --nodes-per-task 2 \
    --tasks 10 --workers 5
```

### Custom Rollout Functions

For advanced use cases (chunked documents, multi-step reasoning), write custom rollout functions. See `src/rollouts/chunked.py` for an example, or `scripts/generate_chunked.py` for a runnable demo.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on all function signatures. Format with:

```bash
pip install ruff
ruff check src/ scripts/ tests/
ruff format src/ scripts/ tests/
```

---

## References

- [Datatrove repository](https://github.com/huggingface/datatrove) - The underlying pipeline framework
- [vLLM documentation](https://docs.vllm.ai) - vLLM inference server
- [SGLang documentation](https://sgl-project.github.io) - SGLang inference server
- [HuggingFace Datasets](https://huggingface.co/docs/datasets) - Input/output data format

---

## License

This project is released under the Apache License 2.0, consistent with the datatrove library.
