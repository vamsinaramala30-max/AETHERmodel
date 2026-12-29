"""
AETHER MODEL — Canonical Server Entry Point
Runs the unified FastAPI serving application on port 5002.
"""

import os
import sys

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_dir = os.path.join(root_dir, "src")
for p in [root_dir, src_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

PORT = int(
    os.environ.get("AETHER_MODEL_PORT")
    or os.environ.get("PORT")
    or os.environ.get("AETHER_PORT")
    or "5002"
)
HOST = os.environ.get("AETHER_MODEL_HOST", os.environ.get("AETHER_HOST", "0.0.0.0"))

def ensure_model_weights():
    from pathlib import Path

    from aether.config import settings
    from scripts.download_model import (
        DEFAULT_MODEL,
        RECOMMENDED_MODELS,
        download_model,
        verify_file_integrity,
    )

    gguf_path = settings.model.gguf_model_path
    model_path = Path(gguf_path)
    model_info = RECOMMENDED_MODELS[DEFAULT_MODEL]

    if model_path.is_file():
        verify_file_integrity(
            model_path,
            expected_sha256=model_info.get("expected_sha256"),
            expected_size_bytes=model_info.get("expected_size_bytes"),
        )
        print(f"[AETHER MODEL] Existing model integrity verified: {model_path}")
        return

    if os.environ.get("AETHER_AUTO_DOWNLOAD", "0") == "1":
        print(f"[AETHER MODEL] Checkpoint not found at {model_path}. Downloading the verified default model...")
        download_model(DEFAULT_MODEL, model_path)
        return

    if os.environ.get("AETHER_ENV", "production").strip().lower() in {"production", "prod"}:
        raise FileNotFoundError(
            f"GGUF model file not found at {model_path}; provide the verified artifact or set AETHER_AUTO_DOWNLOAD=1."
        )

def run_server(port: int = PORT, host: str = HOST):
    ensure_model_weights()
    import uvicorn
    from aether.api.server import app
    print(f"[AETHER MODEL] Starting Production FastAPI server on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")

if __name__ == "__main__":
    run_server()

