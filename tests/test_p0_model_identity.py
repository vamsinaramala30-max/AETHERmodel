import os
from pathlib import Path
from dataclasses import replace
import asyncio
from types import SimpleNamespace

import aether.api.server as server


def test_status_reports_configured_but_not_loaded_for_missing_checkpoint(monkeypatch, tmp_path):
    missing = tmp_path / "missing.gguf"
    original_settings = server.settings
    monkeypatch.setattr(
        server,
        "settings",
        replace(original_settings, model=replace(original_settings.model, gguf_model_path=str(missing))),
    )

    status = server._ModelStatus()
    status.state = server.ModelState.UNAVAILABLE
    status.error = f"GGUF model not found at: {missing}"

    payload = status.to_dict()
    assert payload["state"] == "UNAVAILABLE"
    assert payload["configured_checkpoint"] == "missing.gguf"
    assert payload["checkpoint_available"] is False
    assert payload["loaded"] is False
    assert payload["model"] is None
    assert payload["loaded_model"] is None


def test_status_reports_failed_initialization_without_loaded_identity():
    status = server._ModelStatus()
    status.state = server.ModelState.FAILED
    status.error = "native backend illegal-instruction failure"

    payload = status.to_dict()
    assert payload["state"] == "FAILED"
    assert payload["loaded"] is False
    assert payload["model"] is None
    assert payload["loaded_model"] is None
    assert payload["error"] == "native backend illegal-instruction failure"


def test_status_reports_loaded_identity_only_after_ready(monkeypatch):
    status = server._ModelStatus()
    status.model_name = "model.gguf"
    status.state = server.ModelState.READY

    payload = status.to_dict()
    assert payload["state"] in {"READY", "DEGRADED"}
    assert payload["loaded"] is True
    assert payload["loaded_model"] == "model.gguf"
    assert payload["model"] == "model.gguf"


def test_models_endpoint_never_reports_failed_or_unavailable_model_as_loaded(monkeypatch):
    key = "test-model-api-key-with-at-least-32-bytes"
    monkeypatch.setenv("AETHER_ENV", "production")
    monkeypatch.setenv("AETHER_MODEL_API_KEY", key)
    original_status = server._model_status.state
    original_name = server._model_status.model_name
    original_error = server._model_status.error
    try:
        server._model_status.state = server.ModelState.FAILED
        server._model_status.model_name = None
        server._model_status.error = "native initialization failed"

        payload = asyncio.run(
            server.list_models(
                SimpleNamespace(headers={"X-Aether-Model-Key": key}),
            ),
        )
        model = payload["data"][0]
        assert model["loaded"] is False
        assert model["state"] == "FAILED"
        assert model["model"] is None
    finally:
        server._model_status.state = original_status
        server._model_status.model_name = original_name
        server._model_status.error = original_error
