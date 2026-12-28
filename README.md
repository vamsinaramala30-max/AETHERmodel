# AETHER MODEL

Authoritative Model & Inference Service for Aether AI.

## Architecture

- `tokenizer/`: Aether subword/character tokenizer
- `model/`: Causal Transformer architecture
- `inference/`: Autoregressive generation & confidence classifier
- `safety/`: Guardrails engine
- `serving/`: HTTP & SSE streaming server on port 5002

## Running the Server

### Production

Install the serving, GGUF, embeddings, and RAG dependencies:

```bash
python -m pip install -r requirements.txt
python serving/server.py
```

### Development and tests

The development manifest includes the production stack plus test and configuration tools:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

### CPU benchmark

The benchmark manifest includes the production stack plus benchmark tooling. For a local
CPU-only run, install CPU PyTorch first and verify the final install:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install -r requirements-benchmark.txt
python -c "import torch; assert torch.version.cuda is None and not torch.cuda.is_available() and torch.__version__.endswith('+cpu')"
```

The manual GitHub Actions benchmark workflow additionally constrains dependency resolution
to the exact installed CPU build and verifies CPU-only PyTorch before running.

### Hugging Face training

Install this separate manifest for Transformers/LoRA training and its data/configuration tools:

```bash
python -m pip install -r requirements_hf.txt
```

`bitsandbytes` is for CUDA-enabled 4-bit training; omit it on CPU-only training systems.

### Starting the server

```bash
python serving/server.py
```
