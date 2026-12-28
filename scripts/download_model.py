"""
AETHER — GGUF Model Downloader
Downloads the recommended model from HuggingFace Hub in GGUF format.

Usage:
    python scripts/download_model.py
    python scripts/download_model.py --model Qwen/Qwen2.5-3B-Instruct --quant Q4_K_M
    python scripts/download_model.py --list-models

The model is saved to checkpoints/model.gguf by default.
Set AETHER_GGUF_PATH to override the save path.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

# Recommended models for 6 GB RAM, CPU-only hardware
RECOMMENDED_MODELS = {
    "Qwen2.5-1.5B-Instruct": {
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "description": "~1.0 GB on disk, ~1.4 GB RAM. Recommended for 6 GB systems.",
        "size_gb": 1.0,
        "expected_sha256": "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
        "expected_size_bytes": 1117320736,
    },
    "Qwen2.5-3B-Instruct": {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "description": "~2.0 GB on disk, ~2.4 GB RAM. Better quality, more RAM.",
        "size_gb": 2.0,
    },
    "Llama-3.2-1B-Instruct": {
        "repo_id": "bartowski/Llama-3.2-1B-Instruct-GGUF",
        "filename": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "description": "~0.7 GB on disk, ~1.0 GB RAM. Fastest, lowest quality.",
        "size_gb": 0.7,
    },
}

DEFAULT_MODEL = "Qwen2.5-1.5B-Instruct"

_ROOT = Path(__file__).parent.parent
_DEFAULT_OUTPUT = _ROOT / "checkpoints" / "model.gguf"


def list_models():
    print("\nAvailable models for AETHER (CPU-only, 6 GB RAM):")
    print("=" * 60)
    for name, info in RECOMMENDED_MODELS.items():
        print(f"\n  {name}")
        print(f"    Size:   ~{info['size_gb']} GB")
        print(f"    Notes:  {info['description']}")
    print()


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file_integrity(
    file_path: Path,
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
) -> dict:
    if not file_path.exists():
        raise FileNotFoundError(f"Model file not found: {file_path}")
    actual_size = file_path.stat().st_size
    if expected_size_bytes is not None and actual_size != expected_size_bytes:
        raise ValueError(
            f"Model size mismatch for {file_path}: expected {expected_size_bytes} bytes, got {actual_size}"
        )
    actual_sha = compute_sha256(file_path)
    if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
        raise ValueError(
            f"Model SHA-256 mismatch for {file_path}: expected {expected_sha256}, got {actual_sha}"
        )
    return {"path": str(file_path), "size_bytes": actual_size, "sha256": actual_sha, "verified": True}


def download_model(model_key: str, output_path: Path):
    info = RECOMMENDED_MODELS.get(model_key)
    if not info:
        print(f"Unknown model: {model_key}")
        print("Run with --list-models to see available options.")
        sys.exit(1)

    repo_id = info["repo_id"]
    filename = info["filename"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Try huggingface_hub first (best approach)
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import]
        print(f"\nDownloading {model_key} ({info['size_gb']} GB) via huggingface_hub...")
        print(f"  Repo: {repo_id}")
        print(f"  File: {filename}")
        print(f"  Save: {output_path}\n")
        with tempfile.TemporaryDirectory(
            prefix=".aether-download-", dir=str(output_path.parent)
        ) as staging_dir:
            path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=staging_dir,
                local_dir_use_symlinks=False,
            )
            verify_file_integrity(
                Path(path),
                expected_sha256=info.get("expected_sha256"),
                expected_size_bytes=info.get("expected_size_bytes"),
            )
            os.replace(path, output_path)
        print(f"[OK] SHA-256 & byte-size verified for: {output_path}")
        print(f"\n[OK] Model saved to: {output_path}")
        return
    except ImportError:
        pass

    # Fallback: direct HF URL download
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    print(f"\nDownloading {model_key} from HuggingFace...")
    print(f"  URL:  {url}")
    print(f"  Save: {output_path}")
    print(f"  Size: ~{info['size_gb']} GB (this may take a while)\n")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 // total_size)
            mb = downloaded / (1024 * 1024)
            total_mb = total_size / (1024 * 1024)
            print(f"\r  Progress: {pct}% ({mb:.0f}/{total_mb:.0f} MB)", end="", flush=True)

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".part", dir=str(output_path.parent)
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        urllib.request.urlretrieve(url, str(temp_path), reporthook=_progress)
        verify_file_integrity(
            temp_path,
            expected_sha256=info.get("expected_sha256"),
            expected_size_bytes=info.get("expected_size_bytes"),
        )
        os.replace(temp_path, output_path)
        print(f"\n[OK] SHA-256 & byte-size verified for: {output_path}")
        print(f"\n\n[OK] Model saved to: {output_path}")
    except Exception as exc:
        print(f"\n[ERROR] Download failed: {exc}")
        print("\nTry installing huggingface_hub: pip install huggingface_hub")
        print(f"Then: huggingface-cli download {repo_id} {filename} --local-dir checkpoints/")
        sys.exit(1)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def main():
    parser = argparse.ArgumentParser(
        description="Download a GGUF model for AETHER",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        choices=list(RECOMMENDED_MODELS.keys()),
        help=f"Model to download (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--output", default=str(_DEFAULT_OUTPUT),
        help=f"Output path for the .gguf file (default: {_DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--list-models", action="store_true",
        help="List available models and exit",
    )
    parser.add_argument(
        "--verify-only", action="store_true",
        help="Verify SHA-256 and byte-size of existing file and exit",
    )
    args = parser.parse_args()

    if args.list_models:
        list_models()
        return

    output_path = Path(os.environ.get("AETHER_GGUF_PATH", args.output))
    info = RECOMMENDED_MODELS[args.model]

    if args.verify_only:
        res = verify_file_integrity(
            output_path,
            expected_sha256=info.get("expected_sha256"),
            expected_size_bytes=info.get("expected_size_bytes"),
        )
        print(f"[OK] Verified: size={res['size_bytes']} sha256={res['sha256']}")
        return

    if output_path.exists():
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"Model already exists at {output_path} ({size_mb:.0f} MB).")
        if info.get("expected_sha256") or info.get("expected_size_bytes"):
            verify_file_integrity(
                output_path,
                expected_sha256=info.get("expected_sha256"),
                expected_size_bytes=info.get("expected_size_bytes"),
            )
            print("[OK] Existing model integrity verified.")
        return

    download_model(args.model, output_path)
    print(f"\nTo start the server: uvicorn aether.api.server:app --port 5002")


if __name__ == "__main__":
    main()
