FROM python:3.11-slim

WORKDIR /app

ENV GGML_CUDA=OFF
ENV CMAKE_BUILD_PARALLEL_LEVEL=1

# Install health-check and model-download utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    wget \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
# Install CPU-only PyTorch first, then constrain all dependency resolution to that exact build.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.13.0+cpu" \
    && python -c "import torch; assert torch.version.cuda is None and torch.__version__.endswith('+cpu'), f'Expected CPU PyTorch, got {torch.__version__} (CUDA={torch.version.cuda})'; open('/tmp/torch-cpu-constraints.txt', 'w').write('torch==' + torch.__version__ + '\n')" \
    && pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
        --only-binary=llama-cpp-python \
        --constraint /tmp/torch-cpu-constraints.txt \
        -r requirements.txt \
    && python -c "import torch, chromadb; assert torch.version.cuda is None and not torch.cuda.is_available(), f'CUDA detected: {torch.version.cuda}'"

COPY . ./

ENV AETHER_HOST=0.0.0.0
ENV AETHER_ENV=production
ENV AETHER_GGUF_PATH=checkpoints/model.gguf
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV MALLOC_ARENA_MAX=2
ENV TOKENIZERS_PARALLELISM=false
ENV OMP_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV MKL_NUM_THREADS=1

RUN useradd -m -u 1000 aether && mkdir -p /app/checkpoints && chown -R aether:aether /app

USER aether

EXPOSE 5002

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD ["sh", "-c", "curl -f http://localhost:${PORT:-5002}/health || exit 1"]

CMD ["python", "serving/server.py"]
