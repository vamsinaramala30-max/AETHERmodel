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

For production Docker builds, use the repository `Dockerfile`. It installs CPU-only
PyTorch, constrains dependency resolution to that build, and requires a prebuilt
`llama-cpp-python` wheel rather than compiling it during deployment. Do not install
`requirements_hf.txt` in the serving image; it is the separate Hugging Face training
stack, and its generic PyTorch plus CUDA-only `bitsandbytes` dependencies are not needed
for GGUF inference. The serving `requirements.txt` also pins the verified CPU PyTorch
build and configures the CPU wheel indexes so direct installs cannot pull CUDA PyTorch
or compile llama.cpp from source.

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
