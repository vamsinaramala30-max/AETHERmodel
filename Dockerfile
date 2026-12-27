FROM python:3.11-slim

WORKDIR /app

# Install system build dependencies for llama-cpp-python and health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    wget \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
# Configure CMake flags for ARM64 / Ampere A1 (Neoverse N1) CPU compatibility
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF"
# Install CPU-only PyTorch first to avoid multi-GB CUDA wheel bloat on Linux
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt \
    && python -c "import torch, chromadb; assert torch.version.cuda is None and not torch.cuda.is_available(), f'CUDA detected: {torch.version.cuda}'"

COPY . ./

ENV AETHER_HOST=0.0.0.0
ENV AETHER_PORT=5002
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
  CMD curl -f http://localhost:5002/health || exit 1

CMD ["python", "serving/server.py"]
