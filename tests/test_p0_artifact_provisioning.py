from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from aether import config
from scripts import download_model
from serving import server


def _set_model_path(monkeypatch, path: Path) -> None:
    monkeypatch.setattr(
        config,
        "settings",
        SimpleNamespace(model=SimpleNamespace(gguf_model_path=str(path))),
    )


def _set_expected_artifact(monkeypatch, payload: bytes) -> None:
    monkeypatch.setitem(
        download_model.RECOMMENDED_MODELS,
        download_model.DEFAULT_MODEL,
        {
            "repo_id": "test/repository",
            "filename": "test.gguf",
            "description": "test artifact",
            "size_gb": 0.01,
            "expected_sha256": hashlib.sha256(payload).hexdigest(),
            "expected_size_bytes": len(payload),
        },
    )


def test_startup_verifies_existing_model_without_downloading(tmp_path, monkeypatch):
    payload = b"verified-model"
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(payload)
    _set_expected_artifact(monkeypatch, payload)
    _set_model_path(monkeypatch, model_path)
    monkeypatch.setenv("AETHER_ENV", "production")
    monkeypatch.delenv("AETHER_AUTO_DOWNLOAD", raising=False)

    server.ensure_model_weights()


def test_startup_rejects_existing_model_with_wrong_sha256(tmp_path, monkeypatch):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"wrong-model")
    _set_expected_artifact(monkeypatch, b"right-model")
    _set_model_path(monkeypatch, model_path)
    monkeypatch.setenv("AETHER_ENV", "production")
    monkeypatch.delenv("AETHER_AUTO_DOWNLOAD", raising=False)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        server.ensure_model_weights()


def test_download_verifies_sha_before_publishing_file(tmp_path, monkeypatch):
    payload = b"verified-download"
    output_path = tmp_path / "model.gguf"
    _set_expected_artifact(monkeypatch, payload)
    hub = ModuleType("huggingface_hub")

    def download_file(**kwargs):
        staged_path = Path(kwargs["local_dir"]) / kwargs["filename"]
        staged_path.write_bytes(payload)
        return str(staged_path)

    hub.hf_hub_download = download_file
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    download_model.download_model(download_model.DEFAULT_MODEL, output_path)

    assert output_path.read_bytes() == payload


def test_download_does_not_publish_sha_mismatch(tmp_path, monkeypatch):
    expected = b"verified-download"
    output_path = tmp_path / "model.gguf"
    _set_expected_artifact(monkeypatch, expected)
    hub = ModuleType("huggingface_hub")

    def download_file(**kwargs):
        staged_path = Path(kwargs["local_dir"]) / kwargs["filename"]
        staged_path.write_bytes(b"modified-download")
        return str(staged_path)

    hub.hf_hub_download = download_file
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_model.download_model(download_model.DEFAULT_MODEL, output_path)

    assert not output_path.exists()


def test_production_startup_requires_artifact_or_opt_in_download(tmp_path, monkeypatch):
    _set_model_path(monkeypatch, tmp_path / "missing.gguf")
    monkeypatch.setenv("AETHER_ENV", "production")
    monkeypatch.delenv("AETHER_AUTO_DOWNLOAD", raising=False)

    with pytest.raises(FileNotFoundError, match="AETHER_AUTO_DOWNLOAD=1"):
        server.ensure_model_weights()


def test_auto_download_is_used_only_when_enabled(tmp_path, monkeypatch):
    model_path = tmp_path / "missing.gguf"
    _set_model_path(monkeypatch, model_path)
    monkeypatch.setenv("AETHER_ENV", "production")
    monkeypatch.setenv("AETHER_AUTO_DOWNLOAD", "1")
    calls = []
    monkeypatch.setattr(
        download_model,
        "download_model",
        lambda model, output: calls.append((model, output)),
    )

    server.ensure_model_weights()

    assert calls == [(download_model.DEFAULT_MODEL, model_path)]

