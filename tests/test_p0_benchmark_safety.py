"""Unit tests for Section 11.9 M-01..M-05 model download & benchmark safety fixes."""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import bench_full_rss, download_model


class TestP0BenchmarkSafety(unittest.TestCase):
    def test_m01_recommended_model_has_trusted_sha256_and_size(self) -> None:
        info = download_model.RECOMMENDED_MODELS["Qwen2.5-1.5B-Instruct"]
        self.assertEqual(
            info["expected_sha256"],
            "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
        )
        self.assertEqual(info["expected_size_bytes"], 1117320736)

    def test_m01_verify_file_integrity_accepts_match_and_rejects_mismatch(self) -> None:
        payload = b"aether-gguf-integrity-test"
        expected_sha = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.gguf"
            p.write_bytes(payload)
            res = download_model.verify_file_integrity(p, expected_sha, len(payload))
            self.assertTrue(res["verified"])
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                download_model.verify_file_integrity(p, "0" * 64, len(payload))
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                download_model.verify_file_integrity(p, expected_sha, len(payload) + 1)
            with self.assertRaises(FileNotFoundError):
                download_model.verify_file_integrity(Path(tmp) / "missing.gguf", expected_sha, 1)

    def test_m01_download_failures_preserve_target_and_remove_partial_file(self) -> None:
        expected = b"complete model bytes"
        model_info = {
            "repo_id": "test/model",
            "filename": "model.gguf",
            "description": "test",
            "size_gb": 0.1,
            "expected_sha256": hashlib.sha256(expected).hexdigest(),
            "expected_size_bytes": len(expected),
        }

        for interrupted in (True, False):
            with self.subTest(interrupted=interrupted), tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp) / "model.gguf"
                target.write_bytes(b"previous valid checkpoint")

                def transfer(_url, filename, reporthook=None):
                    Path(filename).write_bytes(
                        b"partial" if interrupted else b"x" * len(expected)
                    )
                    if interrupted:
                        raise OSError("connection interrupted")
                    return filename, None

                with patch.dict(download_model.RECOMMENDED_MODELS, {"test": model_info}):
                    with patch.dict(sys.modules, {"huggingface_hub": None}):
                        with patch.object(download_model.urllib.request, "urlretrieve", side_effect=transfer):
                            with self.assertRaises(SystemExit):
                                download_model.download_model("test", target)

                self.assertEqual(target.read_bytes(), b"previous valid checkpoint")
                self.assertEqual(list(Path(tmp).glob("*.part")), [])
                self.assertEqual(list(Path(tmp).glob(".*.part")), [])

    def test_m01_hub_download_hash_mismatch_is_not_published(self) -> None:
        model_info = {
            "repo_id": "test/model",
            "filename": "model.gguf",
            "description": "test",
            "size_gb": 0.1,
            "expected_sha256": hashlib.sha256(b"expected model").hexdigest(),
            "expected_size_bytes": len(b"expected model"),
        }
        hub = types.ModuleType("huggingface_hub")

        def fake_hf_hub_download(repo_id, filename, local_dir, local_dir_use_symlinks):
            downloaded = Path(local_dir) / filename
            downloaded.write_bytes(b"x" * len(b"expected model"))
            return str(downloaded)

        hub.hf_hub_download = fake_hf_hub_download
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "model.gguf"
            target.write_bytes(b"previous valid checkpoint")
            with patch.dict(download_model.RECOMMENDED_MODELS, {"test": model_info}):
                with patch.dict(sys.modules, {"huggingface_hub": hub}):
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        download_model.download_model("test", target)

            self.assertEqual(target.read_bytes(), b"previous valid checkpoint")
            self.assertEqual(list(Path(tmp).glob(".aether-download-*")), [])

    def test_m01_hub_interruption_cleans_staging_and_preserves_target(self) -> None:
        model_info = {
            "repo_id": "test/model",
            "filename": "model.gguf",
            "description": "test",
            "size_gb": 0.1,
            "expected_sha256": hashlib.sha256(b"expected model").hexdigest(),
            "expected_size_bytes": len(b"expected model"),
        }
        hub = types.ModuleType("huggingface_hub")

        def interrupted_hf_hub_download(repo_id, filename, local_dir, local_dir_use_symlinks):
            (Path(local_dir) / filename).write_bytes(b"partial")
            raise OSError("connection interrupted")

        hub.hf_hub_download = interrupted_hf_hub_download
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "model.gguf"
            target.write_bytes(b"previous valid checkpoint")
            with patch.dict(download_model.RECOMMENDED_MODELS, {"test": model_info}):
                with patch.dict(sys.modules, {"huggingface_hub": hub}):
                    with self.assertRaisesRegex(OSError, "connection interrupted"):
                        download_model.download_model("test", target)

            self.assertEqual(target.read_bytes(), b"previous valid checkpoint")
            self.assertEqual(list(Path(tmp).glob(".aether-download-*")), [])

    def test_m01_runtime_and_default_downloader_select_same_checkpoint(self) -> None:
        from aether.config import settings

        configured_download_path = Path(
            os.environ.get("AETHER_GGUF_PATH", str(download_model._DEFAULT_OUTPUT))
        )
        self.assertEqual(
            Path(settings.model.gguf_model_path).resolve(),
            configured_download_path.resolve(),
        )

    def test_m02_check_torch_cpu_only_rejects_cuda_and_accepts_cpu(self) -> None:
        orig = sys.modules.get("torch")
        try:
            fake_cuda = types.ModuleType("torch")
            fake_cuda.version = types.SimpleNamespace(cuda="12.1")
            fake_cuda.cuda = types.SimpleNamespace(is_available=lambda: True)
            sys.modules["torch"] = fake_cuda
            with self.assertRaisesRegex(RuntimeError, "CPU-only check failed"):
                bench_full_rss.check_torch_cpu_only(require_cpu_only=True)

            fake_cpu = types.ModuleType("torch")
            fake_cpu.version = types.SimpleNamespace(cuda=None)
            fake_cpu.cuda = types.SimpleNamespace(is_available=lambda: False)
            sys.modules["torch"] = fake_cpu
            info = bench_full_rss.check_torch_cpu_only(require_cpu_only=True)
            self.assertTrue(info["installed"])
            self.assertIsNone(info["cuda_version"])
            self.assertFalse(info["cuda_available"])
        finally:
            if orig is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = orig

    def test_m03_record_stage_mem_records_instant_and_peak(self) -> None:
        report: dict = {"rss_mb": {}, "peak_rss_mb": {}}
        bench_full_rss.record_stage_mem(report, "stage_test")
        self.assertIn("stage_test", report["rss_mb"])
        self.assertIn("stage_test", report["peak_rss_mb"])

    def test_m04_concurrent_captures_errors_and_timeouts_without_crashing(self) -> None:
        class FailingEngine:
            def generate(self, prompt: str, max_tokens: int, temperature: float):
                if "item 0" in prompt:
                    raise RuntimeError("boom")
                time.sleep(0.3)
                return types.SimpleNamespace(success=True, tokens_used=1, tokens_per_second=1.0)

        wall_s, results = bench_full_rss.run_concurrent_requests(
            FailingEngine(), concurrency=2, max_tokens=8, worker_timeout_s=0.05
        )
        self.assertGreaterEqual(wall_s, 0.0)
        self.assertEqual(len(results), 2)
        by_idx = {r["idx"]: r for r in results}
        self.assertFalse(by_idx[0]["success"])
        self.assertEqual(by_idx[0]["error_type"], "RuntimeError")
        self.assertFalse(by_idx[1]["success"])
        self.assertTrue(by_idx[1]["timed_out"])
        self.assertEqual(by_idx[1]["error_type"], "TimeoutError")

    def test_m05_assert_no_sensitive_keys_blocks_prompts_and_secrets(self) -> None:
        bench_full_rss.assert_no_sensitive_keys({"status": "COMPLETED", "rss_mb": {"baseline": 10.0}})
        for bad_key in ["prompt", "password", "secret", "token", "api_key", "database_url"]:
            with self.assertRaisesRegex(ValueError, "Forbidden key"):
                bench_full_rss.assert_no_sensitive_keys({"nested": {bad_key: "x"}})


if __name__ == "__main__":
    unittest.main(verbosity=2)
