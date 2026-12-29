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
from unittest.mock import patch

from aether.api import server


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
        STARTING = "STARTING"
        NOT_LOADED = "NOT_LOADED"
        LOADING = "LOADING"
        READY = "READY"
        GENERATING = "GENERATING"
        DEGRADED = "DEGRADED"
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
                "rag_available": False,
                "embedding_available": False,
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
        "_is_strong_model_api_key": server._is_strong_model_api_key,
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

    def test_ready_exposes_independent_capabilities(self):
        src = open(_SERVER_PATH, encoding="utf-8").read()
        start = src.index("async def ready():")
        end = src.index("@app.get(\"/model/status\")", start)
        ns = {
            "_model_status": types.SimpleNamespace(
                state="READY",
                error=None,
                active_generations=0,
                to_dict=lambda: {
                    "status": "READY",
                    "state": "READY",
                    "model": "test.gguf",
                    "loaded": True,
                    "checkpoint_available": True,
                    "rag_available": False,
                    "embedding_available": False,
                },
            ),
            "ModelState": types.SimpleNamespace(
                READY="READY",
                GENERATING="GENERATING",
                DEGRADED="DEGRADED",
                STARTING="STARTING",
                NOT_LOADED="NOT_LOADED",
                LOADING="LOADING",
                FAILED="FAILED",
                UNAVAILABLE="UNAVAILABLE",
            ),
            "JSONResponse": lambda status_code, content: types.SimpleNamespace(
                status_code=status_code,
                content=content,
            ),
        }
        exec(src[start:end], ns)

        response = asyncio.run(ns["ready"]())
        self.assertTrue(response["ready"])
        self.assertTrue(response["loaded"])
        self.assertTrue(response["generation_available"])
        self.assertTrue(response["inference_available"])
        self.assertFalse(response["rag_available"])
        self.assertFalse(response["embedding_available"])

    def test_ready_reports_loadable_checkpoint_as_not_ready_until_loaded(self):
        src = open(_SERVER_PATH, encoding="utf-8").read()
        start = src.index("async def ready():")
        end = src.index("@app.get(\"/model/status\")", start)
        ns = {
            "_model_status": types.SimpleNamespace(
                state="NOT_LOADED",
                error=None,
                to_dict=lambda: {
                    "status": "NOT_LOADED",
                    "state": "NOT_LOADED",
                    "model": None,
                    "checkpoint_available": True,
                    "rag_available": False,
                    "embedding_available": False,
                },
            ),
            "ModelState": types.SimpleNamespace(
                READY="READY",
                GENERATING="GENERATING",
                DEGRADED="DEGRADED",
                STARTING="STARTING",
                NOT_LOADED="NOT_LOADED",
                LOADING="LOADING",
            ),
            "JSONResponse": lambda status_code, content: types.SimpleNamespace(
                status_code=status_code,
                content=content,
            ),
        }
        exec(src[start:end], ns)

        response = asyncio.run(ns["ready"]())
        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.content["ready"])
        self.assertFalse(response.content["loaded"])
        self.assertTrue(response.content["model_loadable"])
        self.assertTrue(response.content["unavailable"] is False)
        self.assertTrue(response.content["load_on_request"])
        self.assertFalse(response.content["inference_available"])
        self.assertFalse(response.content["generation_available"])

    def test_ready_reports_missing_checkpoint_as_unavailable(self):
        src = open(_SERVER_PATH, encoding="utf-8").read()
        start = src.index("async def ready():")
        end = src.index("@app.get(\"/model/status\")", start)
        ns = {
            "_model_status": types.SimpleNamespace(
                state="UNAVAILABLE",
                to_dict=lambda: {
                    "status": "UNAVAILABLE",
                    "state": "UNAVAILABLE",
                    "model": None,
                    "loaded": False,
                    "checkpoint_available": False,
                    "rag_available": False,
                    "embedding_available": False,
                },
            ),
            "ModelState": types.SimpleNamespace(
                READY="READY",
                GENERATING="GENERATING",
                DEGRADED="DEGRADED",
                STARTING="STARTING",
                NOT_LOADED="NOT_LOADED",
                LOADING="LOADING",
            ),
            "JSONResponse": lambda status_code, content: types.SimpleNamespace(
                status_code=status_code,
                content=content,
            ),
        }
        exec(src[start:end], ns)

        response = asyncio.run(ns["ready"]())
        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.content["model_loadable"])
        self.assertTrue(response.content["unavailable"])

    def test_stream_terminal_contract_has_one_success_done_marker(self):
        src = open(_SERVER_PATH, encoding="utf-8").read()
        start = src.index("async def stream_generate")
        end = src.index("\n\n    return StreamingResponse", start)
        stream_source = src[start:end]
        self.assertEqual(stream_source.count('yield "data: [DONE]\\n\\n"'), 1)
        self.assertIn('"finish_reason": "timeout"', stream_source)
        self.assertIn('"finish_reason": "error"', stream_source)
        self.assertNotIn('yield "data: [DONE]\\n\\n"', stream_source[
            stream_source.index("except HTTPException"):stream_source.index("loop = asyncio")
        ])

    def test_production_startup_requires_model_api_key(self):
        src = open(_SERVER_PATH, encoding="utf-8").read()
        start = src.index("@app.on_event(\"startup\")")
        start = src.index("async def startup_event():", start)
        end = src.index("\n\ndef _register_task_tools", start)
        ns = {
            "_is_production_environment": lambda: True,
            "_is_strong_model_api_key": server._is_strong_model_api_key,
            "os": os,
        }
        exec(src[start:end], ns)

        prev_env = os.environ.get("AETHER_ENV")
        prev_key = os.environ.get("AETHER_MODEL_API_KEY")
        try:
            os.environ["AETHER_ENV"] = "production"
            os.environ["AETHER_MODEL_API_KEY"] = ""
            with self.assertRaises(RuntimeError):
                asyncio.run(ns["startup_event"]())
            os.environ["AETHER_MODEL_API_KEY"] = "short-key"
            with self.assertRaises(RuntimeError):
                asyncio.run(ns["startup_event"]())
            os.environ["AETHER_MODEL_API_KEY"] = " test-model-api-key-with-at-least-32-bytes"
            with self.assertRaises(RuntimeError):
                asyncio.run(ns["startup_event"]())
        finally:
            if prev_env is None:
                os.environ.pop("AETHER_ENV", None)
            else:
                os.environ["AETHER_ENV"] = prev_env
            if prev_key is None:
                os.environ.pop("AETHER_MODEL_API_KEY", None)
            else:
                os.environ["AETHER_MODEL_API_KEY"] = prev_key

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

            os.environ["AETHER_MODEL_API_KEY"] = "test-model-api-key-with-at-least-32-bytes"
            with self.assertRaises(ns["HTTPException"]) as ctx2:
                ns["_verify_auth"](types.SimpleNamespace(headers={"X-Aether-Model-Key": "wrong"}))
            self.assertEqual(ctx2.exception.status_code, 401)

            ns["_verify_auth"](types.SimpleNamespace(headers={"X-Aether-Model-Key": "test-model-api-key-with-at-least-32-bytes"}))
            ns["_verify_auth"](types.SimpleNamespace(headers={"Authorization": "Bearer test-model-api-key-with-at-least-32-bytes"}))

            os.environ["AETHER_MODEL_API_KEY"] = "short-key"
            with self.assertRaises(ns["HTTPException"]) as ctx3:
                ns["_verify_auth"](types.SimpleNamespace(headers={}))
            self.assertEqual(ctx3.exception.status_code, 503)

            os.environ["AETHER_MODEL_API_KEY"] = " test-model-api-key-with-at-least-32-bytes"
            with self.assertRaises(ns["HTTPException"]) as ctx4:
                ns["_verify_auth"](types.SimpleNamespace(headers={}))
            self.assertEqual(ctx4.exception.status_code, 503)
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
            "create_embedding", "audit", "model_status", "list_models",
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

    def test_model_diagnostics_require_auth(self):
        key = "test-model-api-key-with-at-least-32-bytes"
        with patch.dict(
            os.environ,
            {"AETHER_ENV": "production", "AETHER_MODEL_API_KEY": key},
        ):
            for endpoint in (server.model_status, server.list_models):
                with self.assertRaises(server.HTTPException) as ctx:
                    asyncio.run(endpoint(types.SimpleNamespace(headers={})))
                self.assertEqual(ctx.exception.status_code, 401)

                payload = asyncio.run(
                    endpoint(
                        types.SimpleNamespace(
                            headers={"X-Aether-Model-Key": key},
                        ),
                    ),
                )
                self.assertIsInstance(payload, dict)


if __name__ == "__main__":
    unittest.main()
