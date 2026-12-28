"""Phase 1 regression tests for non-blocking, race-free lazy RAG initialization."""
from __future__ import annotations

import asyncio
import ast
import hmac
import os
import tempfile
import threading
import time
import types
import unittest
import subprocess
import sys


_SERVER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "aether",
    "api",
    "server.py",
)


def _load_lazy_rag_and_health_ns() -> tuple[dict, dict]:
    src = open(_SERVER_PATH, encoding="utf-8").read()
    counters = {"re": 0, "ms": 0, "init_thread_ids": []}
    lock = threading.Lock()

    class _FakeHTTPException(Exception):
        def __init__(self, status_code: int, detail=None):
            super().__init__(str(detail))
            self.status_code = status_code
            self.detail = detail

    class _FakeJSONResponse:
        def __init__(self, status_code: int, content: dict):
            self.status_code = status_code
            self.content = content

    class _FakeState:
        FAILED = "FAILED"
        UNAVAILABLE = "UNAVAILABLE"

    class _FakeStatus:
        state = "READY"
        error = None
        active_generations = 0

        def to_dict(self):
            return {
                "status": "READY",
                "state": "READY",
                "configured_model": "qwen2.5-1.5b",
                "configured_checkpoint": "qwen2.5-1.5b.gguf",
                "loaded_model": None,
                "loaded": False,
                "has_trained_weights": True,
            }

    class _FakeRE:
        def __init__(self, **kw):
            time.sleep(0.18)  # Simulate slow synchronous model/Chroma load
            with lock:
                counters["re"] += 1
                counters["init_thread_ids"].append(threading.get_ident())
            self.embedder = object()
            self.client = object()

    class _FakeMS:
        def __init__(self, **kw):
            with lock:
                counters["ms"] += 1
                counters["init_thread_ids"].append(threading.get_ident())
            self.shared_embedder = kw.get("shared_embedder")
            self.shared_client = kw.get("shared_client")

    import weakref

    ns = {
        "asyncio": asyncio,
        "hmac": hmac,
        "os": os,
        "time": time,
        "weakref": weakref,
        "Optional": __import__("typing").Optional,
        "Request": object,
        "HTTPException": _FakeHTTPException,
        "JSONResponse": _FakeJSONResponse,
        "ModelState": _FakeState,
        "_model_status": _FakeStatus(),
        "_startup_time": time.time(),
        "_MODEL_API_KEY": "",
        "settings": types.SimpleNamespace(
            retrieval=types.SimpleNamespace(
                db_path=os.path.join(tempfile.gettempdir(), "aether_phase1_rag_test"),
                embedding_model="BAAI/bge-small-en-v1.5",
                knowledge_collection="knowledge",
                relevance_threshold=0.55,
            )
        ),
        "RetrievalEngine": _FakeRE,
        "MemoryStore": _FakeMS,
        "_retrieval_engine": None,
        "_memory_store": None,
        "_is_production_environment": lambda: os.environ.get("AETHER_ENV", "production").strip().lower()
        in {"production", "prod"},
    }

    # Extract _verify_auth
    auth_start = src.index("def _verify_auth(")
    auth_end = src.index("# --------------------", auth_start)
    exec(src[auth_start:auth_end], ns)

    # Extract health() body without FastAPI decorators
    health_start = src.index("async def health():")
    health_end = src.index("@app.get(\"/ready\")", health_start)
    exec(src[health_start:health_end], ns)

    # Extract lazy RAG lock & initializer
    rag_start = src.index("_rag_init_locks:")
    rag_end = src.index('@app.post("/embedding")', rag_start)
    exec(src[rag_start:rag_end], ns)

    return ns, counters


class TestP0LazyRag(unittest.TestCase):
    def test_platform_port_takes_precedence_over_legacy_port(self):
        src = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "serving",
            "server.py",
        )
        env = os.environ.copy()
        env["AETHER_PORT"] = "5002"
        env["PORT"] = "10000"
        env["AETHER_MODEL_PORT"] = ""
        out = subprocess.check_output(
            [sys.executable, "-c", f"import runpy; d=runpy.run_path({src!r}); print(d['PORT'])"],
            env=env,
            text=True,
        ).strip()
        self.assertEqual(out, "10000")

    def test_concurrent_init_single_load_shared_resources_and_nonblocking_health(self):
        ns, counters = _load_lazy_rag_and_health_ns()
        main_tid = threading.get_ident()

        async def _scenario():
            init_tasks = [asyncio.create_task(ns["_ensure_rag_initialized"]()) for _ in range(5)]
            await asyncio.sleep(0.03)
            t0 = time.perf_counter()
            health_resp = await ns["health"]()
            health_elapsed = time.perf_counter() - t0
            await asyncio.gather(*init_tasks)
            return health_resp, health_elapsed

        health_resp, health_elapsed = asyncio.run(_scenario())

        self.assertTrue(health_resp["ok"])
        self.assertLess(
            health_elapsed,
            0.10,
            f"health() blocked event loop during lazy RAG init ({health_elapsed:.3f}s)",
        )
        self.assertEqual(counters["re"], 1)
        self.assertEqual(counters["ms"], 1)
        for tid in counters["init_thread_ids"]:
            self.assertNotEqual(tid, main_tid, "RAG init ran synchronously on event-loop thread")
        self.assertIs(ns["_memory_store"].shared_embedder, ns["_retrieval_engine"].embedder)
        self.assertIs(ns["_memory_store"].shared_client, ns["_retrieval_engine"].client)

    def test_multi_loop_safety(self):
        ns, counters = _load_lazy_rag_and_health_ns()
        asyncio.run(ns["_ensure_rag_initialized"]())
        asyncio.run(ns["_ensure_rag_initialized"]())
        self.assertEqual(counters["re"], 1)
        self.assertEqual(counters["ms"], 1)

    def test_verify_auth_remains_fail_closed_and_enforced(self):
        ns, _ = _load_lazy_rag_and_health_ns()
        prev_env = os.environ.get("AETHER_ENV")
        prev_key = os.environ.get("AETHER_MODEL_API_KEY")
        try:
            os.environ["AETHER_ENV"] = "production"
            os.environ["AETHER_MODEL_API_KEY"] = ""
            with self.assertRaises(ns["HTTPException"]) as ctx:
                ns["_verify_auth"](types.SimpleNamespace(headers={}))
            self.assertEqual(ctx.exception.status_code, 503)

            os.environ["AETHER_MODEL_API_KEY"] = "secret-test-key-123"
            with self.assertRaises(ns["HTTPException"]) as ctx2:
                ns["_verify_auth"](types.SimpleNamespace(headers={"X-Aether-Model-Key": "wrong"}))
            self.assertEqual(ctx2.exception.status_code, 401)

            ns["_verify_auth"](types.SimpleNamespace(headers={"X-Aether-Model-Key": "secret-test-key-123"}))
            ns["_verify_auth"](types.SimpleNamespace(headers={"Authorization": "Bearer secret-test-key-123"}))
        finally:
            if prev_env is None:
                os.environ.pop("AETHER_ENV", None)
            else:
                os.environ["AETHER_ENV"] = prev_env
            if prev_key is None:
                os.environ.pop("AETHER_MODEL_API_KEY", None)
            else:
                os.environ["AETHER_MODEL_API_KEY"] = prev_key

    def test_production_environment_aliases_and_wildcard_cors_are_guarded(self):
        ns, _ = _load_lazy_rag_and_health_ns()
        prev_env = os.environ.get("AETHER_ENV")
        prev_cors = os.environ.get("AETHER_CORS_ORIGINS")
        try:
            os.environ["AETHER_ENV"] = "prod"
            self.assertTrue(ns["_is_production_environment"]())
            os.environ["AETHER_ENV"] = "production"
            self.assertTrue(ns["_is_production_environment"]())
            os.environ["AETHER_ENV"] = "development"
            self.assertFalse(ns["_is_production_environment"]())

            src = open(_SERVER_PATH, encoding="utf-8").read()
            self.assertIn('raise RuntimeError("Wildcard AETHER_CORS_ORIGINS is forbidden in production.")', src)
        finally:
            if prev_env is None:
                os.environ.pop("AETHER_ENV", None)
            else:
                os.environ["AETHER_ENV"] = prev_env
            if prev_cors is None:
                os.environ.pop("AETHER_CORS_ORIGINS", None)
            else:
                os.environ["AETHER_CORS_ORIGINS"] = prev_cors

    def test_all_operational_routes_still_call_verify_auth(self):
        src = open(_SERVER_PATH, encoding="utf-8").read()
        tree = ast.parse(src)
        protected = {
            "generate", "stream_generate", "load_model", "agent_stream",
            "agent_endpoint", "remember", "index_document", "knowledge_count",
            "create_embedding", "audit",
        }
        seen = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in protected:
                seen[node.name] = any(
                    isinstance(c, ast.Call) and getattr(c.func, "id", "") == "_verify_auth"
                    for c in ast.walk(node)
                )
        self.assertEqual(set(seen.keys()), protected)
        self.assertTrue(all(seen.values()), f"Unprotected handler(s): {seen}")


if __name__ == "__main__":
    unittest.main()
