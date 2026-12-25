#!/usr/bin/env python3
"""
AETHERmodel — Full CPU-Only Linux RSS, Latency & Concurrency Benchmark.

Run ONLY inside an isolated CPU-only Linux container/VM (e.g. GitHub Actions
ubuntu-latest) after installing CPU-only PyTorch + dependencies and verifying
the GGUF SHA-256 checksum.

Measures (no fabricated values, no user prompts/secrets written to output):
  1. Baseline Python RSS & kernel high-water mark (ru_maxrss)
  2. CPU-only PyTorch & llama.cpp n_gpu_layers == 0 assertions
  3. RSS / peak RSS after RetrievalEngine + shared MemoryStore init
  4. RSS / peak RSS after lazy GGUF model load (+ cold load duration)
  5. Single-request TTFT, total latency, tokens/sec, instant/peak RSS
  6. Concurrent (concurrency=2) latency, per-worker error/timeout capture & peak RSS

Usage:
  AETHER_CTX_LEN=2048 AETHER_N_BATCH=128 AETHER_LAZY_RAG=1 \
  AETHER_GGUF_PATH=/app/checkpoints/model.gguf \
  python scripts/bench_full_rss.py --require-cpu-only --out /tmp/aether_rss_report.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.metadata
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FORBIDDEN_REPORT_KEYS = {"prompt", "password", "secret", "token", "api_key", "database_url", "authorization"}
SYNTHETIC_BENCH_PROMPT = "Summarize the benefits of automated database backups in two sentences."


def rss_mb() -> float:
    try:
        import psutil  # type: ignore[import]

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except ImportError:
        status = Path("/proc/self/status")
        if status.exists():
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return round(float(line.split()[1]) / 1024.0, 2)
        return -1.0


def peak_rss_mb() -> float:
    """Return kernel high-water mark RSS in MB (Linux KB -> MB, macOS B -> MB)."""
    try:
        import resource

        raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return round(raw / (1024.0 * 1024.0), 2)
        return round(raw / 1024.0, 2)
    except Exception:
        return rss_mb()


def record_stage_mem(report: dict[str, Any], stage: str) -> None:
    report["rss_mb"][stage] = rss_mb()
    report["peak_rss_mb"][stage] = peak_rss_mb()


def collect_package_versions() -> dict[str, str]:
    pkgs = ["torch", "numpy", "llama-cpp-python", "fastapi", "uvicorn", "pydantic", "psutil", "sentence-transformers", "chromadb", "huggingface-hub"]
    out: dict[str, str] = {}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "not_installed"
    return out


def assert_no_sensitive_keys(obj: Any, path: str = "$") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_REPORT_KEYS:
                raise ValueError(f"Forbidden key '{k}' found in benchmark report at {path}")
            assert_no_sensitive_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_no_sensitive_keys(item, f"{path}[{idx}]")


def check_torch_cpu_only(require_cpu_only: bool) -> dict[str, Any]:
    info: dict[str, Any] = {"installed": False, "cuda_version": None, "cuda_available": False}
    try:
        import torch  # type: ignore[import]

        info["installed"] = True
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        info["cuda_available"] = bool(torch.cuda.is_available())
    except ImportError:
        if require_cpu_only:
            raise RuntimeError("PyTorch is not installed; cannot verify CPU-only requirement")
        return info

    if require_cpu_only and (info["cuda_version"] is not None or info["cuda_available"]):
        raise RuntimeError(
            f"CPU-only check failed: torch.version.cuda={info['cuda_version']}, cuda_available={info['cuda_available']}"
        )
    return info


def run_concurrent_requests(
    eng: Any,
    concurrency: int,
    max_tokens: int,
    worker_timeout_s: float,
) -> tuple[float, list[dict[str, Any]]]:
    def _run_one(idx: int) -> dict[str, Any]:
        ts = time.perf_counter()
        try:
            res = eng.generate(
                prompt=f"{SYNTHETIC_BENCH_PROMPT} (item {idx})",
                max_tokens=max_tokens,
                temperature=0.0,
            )
            return {
                "idx": idx,
                "success": bool(res.success),
                "timed_out": False,
                "error_type": None if res.success else "GENERATION_FAILED",
                "tokens_generated": res.tokens_used,
                "latency_ms": round((time.perf_counter() - ts) * 1000, 2),
                "tok_per_sec": res.tokens_per_second,
            }
        except Exception as exc:
            return {
                "idx": idx,
                "success": False,
                "timed_out": False,
                "error_type": type(exc).__name__,
                "tokens_generated": 0,
                "latency_ms": round((time.perf_counter() - ts) * 1000, 2),
                "tok_per_sec": None,
            }

    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [(i, pool.submit(_run_one, i)) for i in range(concurrency)]
        for i, fut in futs:
            try:
                results.append(fut.result(timeout=worker_timeout_s))
            except concurrent.futures.TimeoutError:
                results.append(
                    {
                        "idx": i,
                        "success": False,
                        "timed_out": True,
                        "error_type": "TimeoutError",
                        "tokens_generated": 0,
                        "latency_ms": round(worker_timeout_s * 1000, 2),
                        "tok_per_sec": None,
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "idx": i,
                        "success": False,
                        "timed_out": False,
                        "error_type": type(exc).__name__,
                        "tokens_generated": 0,
                        "latency_ms": None,
                        "tok_per_sec": None,
                    }
                )
    wall_s = round(time.perf_counter() - t_start, 3)
    return wall_s, results


def write_report(report: dict[str, Any], out_path: str) -> None:
    assert_no_sensitive_keys(report)
    out_json = json.dumps(report, indent=2)
    print(out_json)
    if out_path:
        Path(out_path).write_text(out_json, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="", help="Optional JSON output path")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--worker-timeout-s", type=float, default=180.0)
    parser.add_argument("--require-cpu-only", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("AETHER_CTX_LEN", "2048")
    os.environ.setdefault("AETHER_N_BATCH", "128")
    os.environ.setdefault("AETHER_LAZY_RAG", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("MALLOC_ARENA_MAX", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "STARTED",
        "config": {
            "AETHER_CTX_LEN": os.environ.get("AETHER_CTX_LEN"),
            "AETHER_N_BATCH": os.environ.get("AETHER_N_BATCH"),
            "AETHER_LAZY_RAG": os.environ.get("AETHER_LAZY_RAG"),
            "AETHER_N_THREADS": os.environ.get("AETHER_N_THREADS"),
            "cpu_count": os.cpu_count(),
            "max_tokens": args.max_tokens,
            "concurrency": args.concurrency,
            "worker_timeout_s": args.worker_timeout_s,
            "require_cpu_only": args.require_cpu_only,
        },
        "packages": collect_package_versions(),
        "torch": {},
        "rss_mb": {},
        "peak_rss_mb": {},
        "timings": {},
        "errors": [],
    }

    record_stage_mem(report, "python_baseline")
    eng = None
    exit_code = 0

    try:
        report["torch"] = check_torch_cpu_only(args.require_cpu_only)

        from aether.config import settings
        from aether.core.llama_engine import LlamaEngineManager
        from aether.core.memory import MemoryStore
        from aether.core.retrieval import RetrievalEngine

        record_stage_mem(report, "after_imports")

        with tempfile.TemporaryDirectory(prefix="aether_bench_db_") as tmpdb:
            t0 = time.perf_counter()
            ret = RetrievalEngine(
                db_path=tmpdb,
                embedding_model=settings.retrieval.embedding_model,
                collection_name="bench_knowledge",
            )
            mem = MemoryStore(
                db_path=tmpdb,
                embedding_model=settings.retrieval.embedding_model,
                shared_embedder=ret.embedder,
                shared_client=ret.client,
            )
            mem.remember("bench_user_a", "Synthetic record alpha.")
            mem.remember("bench_user_b", "Synthetic record beta.")
            report["timings"]["embedding_init_s"] = round(time.perf_counter() - t0, 3)
            record_stage_mem(report, "after_embedding_and_2_users")

            t1 = time.perf_counter()
            emb = ret.embedder.encode([SYNTHETIC_BENCH_PROMPT], normalize_embeddings=True).tolist()
            report["timings"]["single_embed_ms"] = round((time.perf_counter() - t1) * 1000, 2)
            report["embedding_dim"] = len(emb[0]) if emb else 0

            gguf_path = settings.model.gguf_model_path
            if not os.path.exists(gguf_path):
                report["status"] = "BLOCKED_MISSING_GGUF"
                report["errors"].append("GGUF checkpoint missing at configured AETHER_GGUF_PATH")
                write_report(report, args.out)
                return 2

            t2 = time.perf_counter()
            eng = LlamaEngineManager.get_engine(model_path=gguf_path)
            eng_info = eng.get_info()
            report["llama_n_gpu_layers"] = eng_info.get("n_gpu_layers")
            if args.require_cpu_only and eng_info.get("n_gpu_layers", 0) != 0:
                raise RuntimeError(f"Expected n_gpu_layers=0 for CPU-only run, got {eng_info.get('n_gpu_layers')}")
            report["timings"]["gguf_cold_load_s"] = round(time.perf_counter() - t2, 3)
            record_stage_mem(report, "after_gguf_load")

            t3 = time.perf_counter()
            ttft_ms = None
            gen_tokens = 0
            for chunk in eng.stream_generate(
                prompt=SYNTHETIC_BENCH_PROMPT, max_tokens=args.max_tokens, temperature=0.0
            ):
                if chunk.get("delta") and ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t3) * 1000, 2)
                gen_tokens = chunk.get("tokens_generated", gen_tokens)
            gen_s = time.perf_counter() - t3
            report["timings"]["single_ttft_ms"] = ttft_ms
            report["timings"]["single_total_s"] = round(gen_s, 3)
            report["timings"]["single_tokens_generated"] = gen_tokens
            report["timings"]["single_tok_per_sec"] = round(gen_tokens / max(gen_s, 0.001), 2)
            record_stage_mem(report, "after_single_gen")

            wall_s, conc_results = run_concurrent_requests(
                eng, args.concurrency, args.max_tokens, args.worker_timeout_s
            )
            report["timings"]["concurrent_wall_s"] = wall_s
            report["timings"]["concurrent_results"] = conc_results
            record_stage_mem(report, "after_concurrent")

            any_failed = any(not r["success"] for r in conc_results)
            if any_failed:
                report["status"] = "PARTIAL_FAILURE"
                exit_code = 1
            else:
                report["status"] = "COMPLETED"
    except Exception as exc:
        report["status"] = "FAILED"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        exit_code = 3
    finally:
        if eng is not None:
            try:
                eng.close()
            except Exception:
                pass
            record_stage_mem(report, "after_engine_close")
        write_report(report, args.out)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
