"""
AETHER — FastAPI Server (Phase 3 / 11 / 12 / 14)

Architecture:
  - Thin HTTP layer. All business logic lives in aether/agent/ and aether/core/.
  - Model loads LAZILY on first request (server reaches HTTP-ready instantly).
  - ModelState machine: NOT_LOADED → LOADING → READY | ERROR.
  - /health: always responds in <100ms regardless of model state.
  - /model/status: reports real state with error details.
  - /v1/stream: SSE forwarding of engine-emitted chunks.
  - /v1/agent/stream: orchestrator + SSE events → tokens.
  - All errors converted to structured responses. Stack traces never reach client.
  - Rate limiting: simple in-memory token bucket per user_id.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import CancelledError as FutureCancelledError
from concurrent.futures import TimeoutError as FutureTimeoutError
import hmac
import json
import logging
import os
import weakref
import sys
import threading
import time
import uuid
from collections import defaultdict
from enum import Enum
from typing import Any, AsyncGenerator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field, field_validator

# Ensure AETHER_MODEL root is importable
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from aether.config import settings
from aether.core.retrieval import RetrievalEngine
from aether.core.memory import MemoryStore, detect_remember_intent
from aether.tools.task_manager import TaskManager
from aether.agent.tool_registry import (
    ToolRegistry, ToolSpec, Permission, build_default_registry,
)
from aether.agent.orchestrator import Orchestrator
from aether.agent.state import AgentState, Stage
from aether.api.sse_events import (
    sse_status, sse_token, sse_completed, sse_error, sse_meta,
)

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=getattr(logging, settings.server.log_level, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s | %(message)s",
)
logger = logging.getLogger("aether.server")

# ---------------------------------------------------------------------------
# Model State Machine
# ---------------------------------------------------------------------------

class ModelState(str, Enum):
    STARTING      = "STARTING"
    NOT_LOADED    = "NOT_LOADED"
    LOADING       = "LOADING"
    READY         = "READY"
    GENERATING    = "GENERATING"
    DEGRADED      = "DEGRADED"
    FAILED        = "FAILED"
    UNAVAILABLE   = "UNAVAILABLE"
    # Backwards-compatibility aliases
    UNINITIALIZED = "STARTING"
    ERROR         = "FAILED"


class _ModelStatus:
    """
    Singleton tracking model lifecycle state.
    All reads/writes are protected by _lock (asyncio.Lock).
    """
    def __init__(self):
        self.state: ModelState = ModelState.STARTING
        self.error: Optional[str] = None
        self.model_name: Optional[str] = None
        self.load_started_at: Optional[float] = None
        self.load_finished_at: Optional[float] = None
        self.active_generations: int = 0
        self._lock: asyncio.Lock = asyncio.Lock()

    def to_dict(self) -> dict:
        checkpoint_available = os.path.exists(settings.model.gguf_model_path)
        effective_state = self.state.value
        if self.state in (ModelState.READY, ModelState.DEGRADED) and self.active_generations > 0:
            effective_state = ModelState.GENERATING.value
        rag_available = _retrieval_engine is not None
        embedding_available = (
            rag_available
            and getattr(_retrieval_engine, "embedder", None) is not None
        )
        configured_name = os.path.basename(settings.model.gguf_model_path)
        loaded_name = self.model_name if self.state in (
            ModelState.READY,
            ModelState.DEGRADED,
            ModelState.GENERATING,
        ) else None
        return {
            "state": effective_state,
            "status": effective_state,
            "configured_model": settings.model.model_name,
            "configured_checkpoint": configured_name,
            "checkpoint_path": settings.model.gguf_model_path,
            "model": loaded_name,
            "loaded_model": loaded_name,
            "loaded": loaded_name is not None,
            "error": self.error,
            "checkpoint_available": checkpoint_available,
            "has_trained_weights": checkpoint_available,
            "active_generations": self.active_generations,
            "retrieval_ok": _retrieval_engine is not None,
            "rag_available": rag_available,
            "embedding_available": embedding_available,
            "load_duration_s": (
                round(self.load_finished_at - self.load_started_at, 2)
                if self.load_started_at and self.load_finished_at else None
            ),
        }


_model_status = _ModelStatus()

# ---------------------------------------------------------------------------
# Concurrency, Security, and Limits
# ---------------------------------------------------------------------------
_MAX_CONCURRENCY = int(os.environ.get("AETHER_MAX_CONCURRENCY", "2"))
_concurrency_sem = asyncio.Semaphore(_MAX_CONCURRENCY)
_MAX_PROMPT_LEN = int(os.environ.get("AETHER_MAX_PROMPT_CHARS", "32768"))
_MODEL_API_KEY = os.environ.get("AETHER_MODEL_API_KEY", "").strip()
_MODEL_API_KEY_MIN_BYTES = 32


def _is_strong_model_api_key(value: str) -> bool:
    return (
        value == value.strip()
        and len(value.encode("utf-8")) >= _MODEL_API_KEY_MIN_BYTES
    )

def _verify_auth(request: Request) -> None:
    """Validate internal API key authentication between BAC and MODEL.

    Fail-closed in production when AETHER_MODEL_API_KEY is unset, and uses
    constant-time comparison to prevent timing side channels.
    """
    production = _is_production_environment()
    configured_key = os.environ.get("AETHER_MODEL_API_KEY", _MODEL_API_KEY)
    if production and not _is_strong_model_api_key(configured_key):
        raise HTTPException(
            status_code=503,
            detail={
                "code": "MODEL_AUTH_NOT_CONFIGURED",
                "message": "AETHER_MODEL_API_KEY must be configured with at least 32 UTF-8 bytes and no surrounding whitespace in production.",
            },
        )

    expected_key = configured_key.strip()
    if not expected_key:
        if production:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "MODEL_AUTH_NOT_CONFIGURED",
                    "message": "AETHER_MODEL_API_KEY must be configured in production.",
                },
            )
        return
    auth_header = request.headers.get("Authorization", "")
    key_header = request.headers.get("X-Aether-Model-Key", "")
    token = ""
    if auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
    elif key_header:
        token = key_header.strip()
    if not token or not hmac.compare_digest(token.encode("utf-8"), expected_key.encode("utf-8")):
        raise HTTPException(
            status_code=401,
            detail={"code": "UNAUTHORIZED", "message": "Invalid or missing model service API key"},
        )


# Singletons populated during lazy load
_llama_engine = None           # LlamaCppEngine
_orchestrator: Optional[Orchestrator] = None
_registry: Optional[ToolRegistry] = None
_retrieval_engine: Optional[RetrievalEngine] = None
_memory_store: Optional[MemoryStore] = None
_task_manager: Optional[TaskManager] = None
_startup_time: float = time.time()

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Aether Agentic AI",
    description="Local LLM + RAG + Memory + Tool-Use — CPU-optimised (llama.cpp)",
    version="4.0.0",
)

def _is_production_environment() -> bool:
    return os.environ.get("AETHER_ENV", "production").strip().lower() in {"production", "prod"}


_RAW_CORS = os.environ.get("AETHER_CORS_ORIGINS", "").strip()
_CONFIGURED_ORIGINS = [o.strip() for o in _RAW_CORS.split(",") if o.strip()]
if _is_production_environment() and "*" in _CONFIGURED_ORIGINS:
    raise RuntimeError("Wildcard AETHER_CORS_ORIGINS is forbidden in production.")

_ALLOWED_ORIGINS = (
    _CONFIGURED_ORIGINS
    if _CONFIGURED_ORIGINS
    else ([] if _is_production_environment() else ["*"])
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Startup banner + eager config resolution (lazy weight load)
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event():
    global _retrieval_engine, _memory_store, _task_manager, _registry

    if _is_production_environment():
        production_key = os.environ.get("AETHER_MODEL_API_KEY", "")
        if not _is_strong_model_api_key(production_key):
            raise RuntimeError(
                "AETHER_MODEL_API_KEY must be configured with at least 32 UTF-8 bytes and no surrounding whitespace in production."
            )

    # ── Print startup banner (resolved from config — no placeholders) ──
    gguf_path = settings.model.gguf_model_path
    gguf_exists = os.path.exists(gguf_path)
    gguf_size_gb = (
        round(os.path.getsize(gguf_path) / (1024 ** 3), 2) if gguf_exists else "NOT FOUND"
    )
    source_status = "local checkpoint" if gguf_exists else "NOT FOUND — run: python scripts/download_model.py"
    n_threads = settings.model.n_threads or os.cpu_count()

    logger.info(
        "\n"
        "╔══════════════════════════════════════════════════════════╗\n"
        "║              AETHER MODEL RUNTIME v4.0                  ║\n"
        "╠══════════════════════════════════════════════════════════╣\n"
        f"║  Model:         {os.path.basename(gguf_path):<42}║\n"
        f"║  Source:        {source_status:<42}║\n"
        f"║  Format:        GGUF (llama.cpp)                        ║\n"
        f"║  Weights size:  {str(gguf_size_gb) + ' GB':<42}║\n"
        f"║  Context:       {settings.model.context_length} tokens{' ' * 35}║\n"
        f"║  Device:        CPU ({n_threads} threads)                     ║\n"
        f"║  Status:        NOT_LOADED (lazy — loads on first request)║\n"
        "╚══════════════════════════════════════════════════════════╝"
    )

    if not gguf_exists:
        _model_status.state = ModelState.UNAVAILABLE
        _model_status.error = f"GGUF model not found at: {gguf_path}"
        logger.warning(
            f"GGUF model not found at: {gguf_path}\n"
            "Download with: python scripts/download_model.py"
        )
    else:
        _model_status.state = ModelState.NOT_LOADED
        _model_status.error = None

    # ── Optional components (degrade gracefully on failure) ──

    if os.environ.get("AETHER_LAZY_RAG", "0") == "1":
        logger.info("AETHER_LAZY_RAG=1 active: Retrieval/Memory will initialize on first request")
    else:
        try:
            os.makedirs(settings.retrieval.db_path, exist_ok=True)
            _retrieval_engine = RetrievalEngine(
                db_path=settings.retrieval.db_path,
                embedding_model=settings.retrieval.embedding_model,
                collection_name=settings.retrieval.knowledge_collection,
                relevance_threshold=settings.retrieval.relevance_threshold,
            )
            _memory_store = MemoryStore(
                db_path=settings.retrieval.db_path,
                embedding_model=settings.retrieval.embedding_model,
                relevance_threshold=0.35,
                shared_embedder=_retrieval_engine.embedder,
                shared_client=_retrieval_engine.client,
            )
            logger.info("Retrieval + Memory engines ready (shared embedder & client)")
        except Exception as exc:
            logger.warning(f"Retrieval/Memory unavailable: {exc} — continuing without RAG")

    try:
        tasks_db = os.path.join(_ROOT, "data", "tasks.db")
        os.makedirs(os.path.dirname(tasks_db), exist_ok=True)
        _task_manager = TaskManager(db_path=tasks_db)
        logger.info("TaskManager ready")
    except Exception as exc:
        logger.warning(f"TaskManager unavailable: {exc}")

    # ── Build tool registry ──
    _registry = build_default_registry()
    if _task_manager:
        _register_task_tools(_registry, _task_manager, user_id="default")

    if gguf_exists and os.environ.get("AETHER_EAGER_LOAD", "1") == "1":
        logger.info("Eager model loading enabled — loading model during startup...")
        try:
            await _ensure_model_loaded()
            logger.info("=== Aether Server Ready (Model Loaded: READY) ===")
        except Exception as e:
            logger.error(f"Eager model load failed: {e}")
    else:
        logger.info("=== Aether Server Ready (Model state: NOT_LOADED) ===")


def _register_task_tools(registry: ToolRegistry, tm: TaskManager, user_id: str) -> None:
    """Register TaskManager methods as typed ToolSpecs."""
    registry.register(ToolSpec(
        name="list_tasks",
        description="List the user's tasks. Can filter by status (pending/done/in_progress/cancelled) and priority (low/medium/high).",
        input_schema={
            "type": "object",
            "properties": {
                "status":   {"type": "string", "enum": ["pending", "in_progress", "done", "cancelled"]},
                "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                "limit":    {"type": "integer"},
            },
            "required": [],
        },
        output_schema={"type": "array"},
        permission=Permission.READ_ONLY,
        handler=lambda **kw: tm.list_tasks(user_id=user_id, **kw),
        tags=["tasks"],
    ))
    registry.register(ToolSpec(
        name="add_task",
        description="Add a new task with a title, optional priority and notes.",
        input_schema={
            "type": "object",
            "properties": {
                "title":    {"type": "string"},
                "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                "notes":    {"type": "string"},
            },
            "required": ["title"],
        },
        output_schema={"type": "object"},
        permission=Permission.WRITE,
        handler=lambda **kw: tm.add_task(user_id=user_id, **kw),
        tags=["tasks"],
    ))
    registry.register(ToolSpec(
        name="update_task",
        description="Update an existing task's status, priority, or notes by task ID.",
        input_schema={
            "type": "object",
            "properties": {
                "task_id":  {"type": "string"},
                "status":   {"type": "string", "enum": ["pending", "in_progress", "done", "cancelled"]},
                "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                "notes":    {"type": "string"},
            },
            "required": ["task_id"],
        },
        output_schema={"type": "object"},
        permission=Permission.WRITE,
        handler=lambda **kw: tm.update_task(**kw),
        tags=["tasks"],
    ))


# ---------------------------------------------------------------------------
# Lazy model loading — called on first request, not at startup
# ---------------------------------------------------------------------------

async def _ensure_model_loaded() -> None:
    """
    Load the model if not already loaded. Thread-safe via asyncio.Lock.
    Concurrent requests during LOADING wait on the same lock instead of
    triggering parallel loads.
    """
    global _llama_engine, _orchestrator

    if _model_status.state in (ModelState.READY, ModelState.DEGRADED, ModelState.GENERATING):
        return
    if _model_status.state in (ModelState.ERROR, ModelState.FAILED, ModelState.UNAVAILABLE):
        raise HTTPException(
            status_code=503,
            detail={
                "code": "MODEL_UNAVAILABLE" if _model_status.state == ModelState.UNAVAILABLE else "MODEL_ERROR",
                "message": f"Model failed to load: {_model_status.error}",
            },
        )

    async with _model_status._lock:
        # Re-check after acquiring lock (another request may have loaded it)
        if _model_status.state in (ModelState.READY, ModelState.DEGRADED, ModelState.GENERATING):
            return
        if _model_status.state in (ModelState.ERROR, ModelState.FAILED, ModelState.UNAVAILABLE):
            raise HTTPException(
                status_code=503,
                detail={"code": "MODEL_ERROR", "message": _model_status.error},
            )

        _model_status.state = ModelState.LOADING
        _model_status.load_started_at = time.time()
        logger.info("Lazy model load triggered by request...")

        try:
            from aether.core.llama_engine import LlamaCppEngine

            gguf_path = settings.model.gguf_model_path
            if not os.path.exists(gguf_path):
                _model_status.state = ModelState.UNAVAILABLE
                _model_status.error = f"GGUF model not found: {gguf_path}"
                raise FileNotFoundError(_model_status.error)

            loop = asyncio.get_event_loop()
            _llama_engine = await loop.run_in_executor(
                None,
                lambda: LlamaCppEngine(
                    model_path=gguf_path,
                    n_ctx=settings.model.context_length,
                    n_threads=settings.model.n_threads,
                    verbose=False,
                )
            )

            _orchestrator = Orchestrator(
                engine=_llama_engine,
                registry=_registry,
                memory_store=_memory_store,
                retrieval_engine=_retrieval_engine,
                max_steps=settings.agent.max_steps,
                context_token_budget=settings.agent.context_token_budget,
                generation_timeout_s=settings.agent.generation_timeout_s,
                tool_timeout_s=settings.agent.tool_timeout_s,
            )

            _model_status.model_name = os.path.basename(gguf_path)
            _model_status.state = ModelState.READY
            _model_status.load_finished_at = time.time()
            load_s = round(_model_status.load_finished_at - _model_status.load_started_at, 2)
            logger.info(f"Model loaded in {load_s}s: {_model_status.model_name} [{_model_status.state.value}]")

        except FileNotFoundError as fnf_err:
            _model_status.state = (
                ModelState.UNAVAILABLE
                if _model_status.state == ModelState.UNAVAILABLE
                else ModelState.FAILED
            )
            _model_status.error = str(fnf_err)
            logger.warning(f"GGUF model unavailable: {fnf_err}")
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "MODEL_UNAVAILABLE",
                    "message": str(fnf_err),
                },
            )
        except Exception as exc:
            _model_status.state = ModelState.FAILED
            _model_status.error = str(exc)
            logger.critical(f"Model load failed: {exc}", exc_info=True)
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "MODEL_LOAD_FAILED",
                    "message": f"Model load failed: {exc}",
                },
            )



# ---------------------------------------------------------------------------
# Rate limiter (in-memory, per user_id, token bucket)
# ---------------------------------------------------------------------------

_rate_counts: dict = defaultdict(list)   # user_id → [timestamp, ...]
_RATE_WINDOW_S = 60.0


def _check_rate_limit(user_id: str) -> None:
    now = time.time()
    window_start = now - _RATE_WINDOW_S
    # Clean old entries
    _rate_counts[user_id] = [t for t in _rate_counts[user_id] if t > window_start]
    if len(_rate_counts[user_id]) >= settings.server.rate_limit_rpm:
        raise HTTPException(
            status_code=429,
            detail={"code": "RATE_LIMITED", "message": "Too many requests. Please wait a moment."},
        )
    _rate_counts[user_id].append(now)


# ---------------------------------------------------------------------------
# Pydantic request schemas
# ---------------------------------------------------------------------------

class MessageSchema(BaseModel):
    role: str
    content: str


class GenerateRequest(BaseModel):
    prompt: str = ""
    messages: List[MessageSchema] = Field(default_factory=list)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=2048)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=50, ge=1, le=500)
    user_id: str = Field(default="default")
    use_rag: bool = Field(default=False)
    use_memory: bool = Field(default=False)
    context: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("prompt", mode="before")
    @classmethod
    def resolve_prompt(cls, v, info):
        return v or ""

    def effective_prompt(self) -> str:
        if self.prompt:
            return self.prompt
        for msg in reversed(self.messages):
            if msg.role == "user":
                return msg.content
        return ""


class AgentRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    user_id: str = Field(default="default")
    max_steps: int = Field(default=5, ge=1, le=10)
    conversation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))


class RememberRequest(BaseModel):
    fact: str = Field(..., min_length=1)
    user_id: str = Field(default="default")


class IndexDocumentRequest(BaseModel):
    text: str = Field(..., min_length=1)
    doc_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
@app.get("/v1/health")
async def health():
    """
    Health check. Always responds in <100ms — does NOT wait for model load.
    Returns 503 when model is in FAILED or ERROR state.
    """
    uptime_s = round(time.time() - _startup_time, 1)
    retrieval_ok = _retrieval_engine is not None
    info = _model_status.to_dict()
    is_failed = _model_status.state in (ModelState.FAILED, ModelState.UNAVAILABLE)

    if is_failed:
        return JSONResponse(
            status_code=503,
            content={
                "ok": False,
                "status": info["status"],
                "state": info["state"],
                "inference_available": False,
                "error": "Model inference is unavailable.",
                "model": info["loaded_model"],
                "configured_model": info["configured_model"],
                "configured_checkpoint": info["configured_checkpoint"],
                "has_trained_weights": info["checkpoint_available"],
                "loaded": info["loaded"],
                "uptime_s": uptime_s,
                "retrieval_ok": retrieval_ok,
                "rag_available": retrieval_ok,
                "embedding_available": info["embedding_available"],
                "timestamp_ms": int(time.time() * 1000),
            },
        )

    return {
        "ok": True,
        "status": info["status"],
        "state": info["state"],
        "inference_available": _model_status.state in (
            ModelState.READY,
            ModelState.GENERATING,
            ModelState.DEGRADED,
        ),
        "model": info["loaded_model"],
        "configured_model": info["configured_model"],
        "configured_checkpoint": info["configured_checkpoint"],
        "loaded": info["loaded"],
        "has_trained_weights": info["has_trained_weights"],
        "retrieval_ok": retrieval_ok,
        "rag_available": retrieval_ok,
        "embedding_available": info["embedding_available"],
        "uptime_s": uptime_s,
        "active_generations": _model_status.active_generations,
        "timestamp_ms": int(time.time() * 1000),
    }


@app.get("/ready")
@app.get("/v1/ready")
async def ready():
    """
    Readiness probe reports generation readiness only after the model is loaded.
    """
    info = _model_status.to_dict()
    generation_state = _model_status.state in (
        ModelState.READY,
        ModelState.GENERATING,
        ModelState.DEGRADED,
    )
    loaded = bool(info.get("loaded")) and generation_state
    checkpoint_available = bool(info.get("checkpoint_available"))
    model_loadable = (
        _model_status.state in (
            ModelState.STARTING,
            ModelState.NOT_LOADED,
            ModelState.LOADING,
        )
        and checkpoint_available
    )
    load_on_request = model_loadable and _model_status.state in (
        ModelState.STARTING,
        ModelState.NOT_LOADED,
    )
    if not loaded:
        return JSONResponse(
            status_code=503,
            content={
                "ready": False,
                "loaded": False,
                "model_loadable": model_loadable,
                "load_on_request": load_on_request,
                "unavailable": not model_loadable,
                "checkpoint_available": checkpoint_available,
                "inference_available": False,
                "generation_available": False,
                "embedding_available": info["embedding_available"],
                "rag_available": info["rag_available"],
                "status": info["status"],
                "state": info["state"],
                "error": (
                    "Model weights are loading."
                    if _model_status.state == ModelState.LOADING
                    else "Model is available for lazy loading but is not loaded."
                    if model_loadable
                    else "Model is not available for inference."
                ),
                "model": info["model"],
            },
        )
    return {
        "ready": True,
        "loaded": True,
        "model_loadable": False,
        "load_on_request": False,
        "unavailable": False,
        "checkpoint_available": checkpoint_available,
        "inference_available": True,
        "generation_available": True,
        "embedding_available": info["embedding_available"],
        "rag_available": info["rag_available"],
        "status": info["status"],
        "state": info["state"],
        "model": info["model"],
    }



@app.get("/model/status")
@app.get("/v1/model/status")
async def model_status(request: Request):
    """
    Returns the current model lifecycle state.
    UNINITIALIZED / NOT_LOADED -> LOADING -> READY | FAILED | UNAVAILABLE.
    """
    _verify_auth(request)
    return _model_status.to_dict()


@app.get("/models")
@app.get("/v1/models")
async def list_models(request: Request):
    _verify_auth(request)
    info = _model_status.to_dict()
    info["id"] = info["loaded_model"] or info["configured_checkpoint"]
    info["loaded"] = info["loaded_model"] is not None
    info["backend"] = "llama.cpp"
    info["architecture"] = "qwen2"
    info["quantization"] = "Q4_K_M"
    info["context_length"] = settings.model.context_length
    return {"object": "list", "data": [info]}


def _release_generation_slot_after_worker(future: asyncio.Future) -> None:
    if not future.cancelled():
        error = future.exception()
        if error is not None:
            logger.error(
                "Inference worker failed after its request ended (%s)",
                type(error).__name__,
            )
    _model_status.active_generations = max(0, _model_status.active_generations - 1)
    _concurrency_sem.release()


async def _wait_for_request_disconnect(request: Request) -> None:
    while not await request.is_disconnected():
        await asyncio.sleep(_STREAM_DISCONNECT_POLL_INTERVAL_S)


# ---------------------------------------------------------------------------
# Generate (non-streaming)
# ---------------------------------------------------------------------------

@app.post("/v1/generate")
@app.post("/generate")
async def generate(req: GenerateRequest, request: Request):
    """
    Generate a response. Performs memory recall + RAG before generation.
    evidence_used is NEVER hardcoded — computed from retrieval scores.
    """
    _verify_auth(request)
    rid = str(uuid.uuid4())[:12]
    _check_rate_limit(req.user_id)
    await _ensure_model_loaded()

    prompt = req.effective_prompt()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt or messages[].content is required")
    if len(prompt) > _MAX_PROMPT_LEN:
        raise HTTPException(
            status_code=413,
            detail={"code": "PAYLOAD_TOO_LARGE", "message": f"Prompt exceeds max length of {_MAX_PROMPT_LEN} characters"},
        )

    try:
        await asyncio.wait_for(_concurrency_sem.acquire(), timeout=0.1)
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=429,
            detail={"code": "MODEL_BUSY", "message": "Inference capacity reached. Please try again shortly."},
        )

    t0 = time.perf_counter()
    logger.info(f"[{rid}] POST /v1/generate | user='{req.user_id}' | prompt_len={len(prompt)}")
    generation_slot_deferred = False

    try:
        # Memory: handle "remember that" commands
        if req.use_memory and _memory_store:
            is_remember, reply = _memory_store.handle_input(req.user_id, prompt)
            if is_remember:
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                return {
                    "id": f"gen_{rid}", "object": "text_completion",
                    "content": reply, "confidence": "HIGH_CONFIDENCE",
                    "evidence_used": False, "memory_stored": True,
                    "model": _model_status.model_name,
                    "usage": {"latency_ms": latency_ms},
                }

        # Memory recall
        memory_context = ""
        if req.use_memory and _memory_store:
            memories = _memory_store.recall(req.user_id, prompt)
            if memories:
                memory_context = _memory_store.format_memory_context(memories)

        # RAG retrieval
        retrieved_chunks: list[str] = []
        evidence_used = False
        if req.use_rag and _retrieval_engine:
            retrieved_chunks, evidence_used = _retrieval_engine.retrieve(
                prompt, k=settings.retrieval.default_k
            )

        # Build augmented prompt
        augmented = RetrievalEngine.build_augmented_prompt(prompt, retrieved_chunks) if retrieved_chunks else prompt
        if memory_context:
            augmented = f"{memory_context}\n\n{augmented}"

        system_prompt = req.context.get("system_prompt") if req.context else None
        if not system_prompt and memory_context:
            system_prompt = "You are Aether, an intelligent assistant. Answer the user request accurately using the stored memory context provided."

        _model_status.active_generations += 1
        loop = asyncio.get_event_loop()
        generation_future = loop.run_in_executor(
            None,
            lambda: _llama_engine.generate(
                prompt=augmented,
                system_prompt=system_prompt,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                top_k=req.top_k,
                request_id=rid,
            ),
        )
        generation_future.add_done_callback(_release_generation_slot_after_worker)
        generation_slot_deferred = True
        disconnect_task = asyncio.create_task(_wait_for_request_disconnect(request))
        try:
            done, _ = await asyncio.wait(
                (generation_future, disconnect_task),
                timeout=settings.agent.generation_timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                raise asyncio.TimeoutError
            if disconnect_task in done:
                disconnect_task.result()
                raise asyncio.CancelledError
            result = generation_future.result()
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail={"code": "GENERATION_TIMEOUT", "message": f"Generation timed out after {settings.agent.generation_timeout_s}s"},
            )
        finally:
            disconnect_task.cancel()
            try:
                await disconnect_task
            except asyncio.CancelledError:
                pass
    finally:
        if not generation_slot_deferred:
            _model_status.active_generations = max(0, _model_status.active_generations - 1)
            _concurrency_sem.release()


    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    if not result.success:
        logger.error(f"[{rid}] Generation failed: {result.error}")
        raise HTTPException(status_code=500, detail={"code": "GENERATION_FAILED", "message": result.error or "Generation failed"})

    return {
        "id": f"gen_{rid}",
        "object": "text_completion",
        "content": result.text,
        "confidence": "HIGH_CONFIDENCE" if evidence_used else "MEDIUM_CONFIDENCE",
        "evidence_used": evidence_used,
        "has_trained_weights": True,
        "retrieved_chunks": len(retrieved_chunks),
        "model": _model_status.model_name,
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.tokens_used,
            "total_tokens": result.total_tokens,
            "latency_ms": latency_ms,
            "tokens_per_sec": result.tokens_per_second,
        },
        "finish_reason": result.finish_reason or "stop",
        "metadata": {
            "request_id": rid,
            "rag_enabled": req.use_rag,
            "memory_enabled": req.use_memory,
            "latency_ms": latency_ms,
        },
    }


# ---------------------------------------------------------------------------
# Stream (SSE forwarding with client disconnect support)
# ---------------------------------------------------------------------------

_STREAM_QUEUE_CAPACITY = 1
_STREAM_DISCONNECT_POLL_INTERVAL_S = 0.1
_STREAM_IDLE_TIMEOUT_S = 120.0
_STREAM_PRODUCER_FINISHED = object()


@app.post("/v1/stream")
@app.post("/generate/stream")
async def stream_generate(req: GenerateRequest, request: Request):
    """
    Forward engine-emitted chunks as SSE JSON, terminating with [DONE].
    """
    _verify_auth(request)
    rid = str(uuid.uuid4())[:12]
    _check_rate_limit(req.user_id)

    prompt = req.effective_prompt()
    if not prompt:
        raise HTTPException(status_code=400, detail={"code": "EMPTY_PROMPT", "message": "prompt is required"})
    if len(prompt) > _MAX_PROMPT_LEN:
        raise HTTPException(
            status_code=413,
            detail={"code": "PAYLOAD_TOO_LARGE", "message": f"Prompt exceeds max length of {_MAX_PROMPT_LEN} characters"},
        )

    try:
        await asyncio.wait_for(_concurrency_sem.acquire(), timeout=0.1)
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=429,
            detail={"code": "MODEL_BUSY", "message": "Inference capacity reached. Please try again shortly."},
        )

    abort_event = threading.Event()
    active_generation_counted = False
    slot_released = False

    async def release_generation_slot() -> None:
        nonlocal slot_released
        if slot_released:
            return
        slot_released = True
        abort_event.set()
        if active_generation_counted:
            _model_status.active_generations = max(0, _model_status.active_generations - 1)
        _concurrency_sem.release()

    try:
        logger.info(f"[{rid}] POST /v1/stream | user='{req.user_id}' | prompt_len={len(prompt)}")

        memory_context = ""
        if req.use_memory and _memory_store:
            try:
                memories = _memory_store.recall(req.user_id, prompt)
                if memories:
                    memory_context = _memory_store.format_memory_context(memories)
            except Exception:
                logger.warning(
                    f"[{rid}] Stream memory recall failed; continuing without memory context.",
                    exc_info=True,
                )

        retrieved_chunks: list[str] = []
        if req.use_rag and _retrieval_engine:
            try:
                retrieved_chunks, _ = _retrieval_engine.retrieve(prompt)
            except Exception:
                logger.warning(
                    f"[{rid}] Stream retrieval failed; continuing without retrieved context.",
                    exc_info=True,
                )

        augmented = (
            RetrievalEngine.build_augmented_prompt(prompt, retrieved_chunks)
            if retrieved_chunks
            else prompt
        )
        if memory_context:
            augmented = f"{memory_context}\n\n{augmented}"

        system_prompt = req.context.get("system_prompt") if req.context else None
        _model_status.active_generations += 1
        active_generation_counted = True

        async def event_generator() -> AsyncGenerator[str, None]:
            try:
                yield ": loading\n\n"
                try:
                    await _ensure_model_loaded()
                except HTTPException as exc:
                    detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
                    err_payload = {
                        "error": detail.get("message") or "Model unavailable.",
                        "code": detail.get("code"),
                        "done": True,
                        "finish_reason": "error",
                    }
                    yield f"data: {json.dumps(err_payload)}\n\n"
                    return
                except Exception:
                    logger.error(f"[{rid}] Model load failed during stream", exc_info=True)
                    yield f'data: {json.dumps({"error": "Model unavailable.", "code": "MODEL_UNAVAILABLE", "done": True, "finish_reason": "error"})}\n\n'
                    return

                loop = asyncio.get_event_loop()
                queue: asyncio.Queue = asyncio.Queue(maxsize=_STREAM_QUEUE_CAPACITY)

                def _enqueue_from_worker(item: Any) -> bool:
                    if abort_event.is_set() or loop.is_closed():
                        return False

                    put_coro = queue.put(item)
                    try:
                        pending_put = asyncio.run_coroutine_threadsafe(put_coro, loop)
                    except RuntimeError:
                        put_coro.close()
                        return False
                    while not abort_event.is_set():
                        try:
                            pending_put.result(timeout=_STREAM_DISCONNECT_POLL_INTERVAL_S)
                            return True
                        except FutureTimeoutError:
                            continue
                        except (FutureCancelledError, RuntimeError):
                            return False
                    pending_put.cancel()
                    return False

                def _run_stream():
                    try:
                        for chunk in _llama_engine.stream_generate(
                            prompt=augmented,
                            system_prompt=system_prompt,
                            max_tokens=req.max_tokens,
                            temperature=req.temperature,
                            top_p=req.top_p,
                            top_k=req.top_k,
                            request_id=rid,
                            abort_event=abort_event,
                        ):
                            if not _enqueue_from_worker(chunk):
                                break
                    except Exception as exc:
                        _enqueue_from_worker({"error": str(exc), "done": True, "delta": ""})
                    finally:
                        _enqueue_from_worker(_STREAM_PRODUCER_FINISHED)

                loop.run_in_executor(None, _run_stream)
                idle_deadline = loop.time() + _STREAM_IDLE_TIMEOUT_S
                while True:
                    if await request.is_disconnected():
                        logger.info(f"[{rid}] Client disconnected during stream")
                        abort_event.set()
                        return

                    wait_s = min(
                        _STREAM_DISCONNECT_POLL_INTERVAL_S,
                        max(0.0, idle_deadline - loop.time()),
                    )
                    try:
                        chunk = await asyncio.wait_for(queue.get(), timeout=wait_s)
                    except asyncio.TimeoutError:
                        if loop.time() >= idle_deadline:
                            abort_event.set()
                            err_payload = {
                                "error": "Response timed out.",
                                "code": "GENERATION_TIMEOUT",
                                "done": True,
                                "finish_reason": "timeout",
                            }
                            yield f"data: {json.dumps(err_payload)}\n\n"
                            return
                        continue

                    idle_deadline = loop.time() + _STREAM_IDLE_TIMEOUT_S

                    if chunk is _STREAM_PRODUCER_FINISHED:
                        err_payload = {
                            "error": "Generation stream ended without a completion event.",
                            "done": True,
                            "code": "INCOMPLETE_STREAM",
                            "finish_reason": "error",
                        }
                        yield f"data: {json.dumps(err_payload)}\n\n"
                        return

                    if chunk.get("error"):
                        abort_event.set()
                        err_payload = {
                            "error": chunk["error"],
                            "code": chunk.get("code") or "GENERATION_FAILED",
                            "done": True,
                            "finish_reason": chunk.get("finish_reason") or "error",
                        }
                        yield f"data: {json.dumps(err_payload)}\n\n"
                        return

                    if chunk.get("delta"):
                        token_payload = {
                            "delta": chunk["delta"],
                            "text": chunk["delta"],
                            "done": False,
                            "tokens_generated": chunk.get("tokens_generated", 0),
                        }
                        yield f"data: {json.dumps(token_payload)}\n\n"

                    if chunk.get("done"):
                        done_payload = {
                            "delta": "",
                            "text": "",
                            "done": True,
                            "final": True,
                            "tokens_generated": chunk.get("tokens_generated", 0),
                            "finish_reason": chunk.get("finish_reason") or "stop",
                        }
                        yield f"data: {json.dumps(done_payload)}\n\n"
                        yield "data: [DONE]\n\n"
                        return
            finally:
                await release_generation_slot()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
            background=BackgroundTask(release_generation_slot),
        )
    except BaseException:
        await release_generation_slot()
        raise


# ---------------------------------------------------------------------------
# Explicit model load / warmup endpoint
# ---------------------------------------------------------------------------

@app.post("/model/load")
@app.post("/v1/model/load")
async def load_model(request: Request):
    """Explicitly trigger model loading (warmup)."""
    _verify_auth(request)
    await _ensure_model_loaded()
    return _model_status.to_dict()


# ---------------------------------------------------------------------------
# Agent endpoints (DEPRECATED for application orchestration — research/eval only)
# ---------------------------------------------------------------------------

@app.post("/v1/agent/stream")
async def agent_stream(req: AgentRequest, request: Request):
    """
    [DEPRECATED FOR APPLICATION ORCHESTRATION]
    Central application orchestration is authoritative in AETHER_CORE (AETHER_BAC).
    This endpoint is preserved for model research evaluation and legacy test harness.
    """
    _verify_auth(request)
    logger.warning(
        "[DEPRECATION] /v1/agent/stream invoked on AETHER_MODEL. "
        "Application-level agent orchestration belongs to AETHER_CORE in AETHER_BAC."
    )
    rid = str(uuid.uuid4())[:12]
    _check_rate_limit(req.user_id)
    await _ensure_model_loaded()

    logger.info(f"[{rid}] POST /v1/agent/stream | user='{req.user_id}'")

    state = AgentState(
        request_id=rid,
        conversation_id=req.conversation_id,
        user_input=req.prompt,
        user_id=req.user_id,
    )

    async def event_generator() -> AsyncGenerator[str, None]:
        yield sse_meta(rid)

        try:
            gen = await _orchestrator.run(state)
            async for event in gen:
                if event.stage == Stage.ERROR:
                    yield sse_error(event.error_message or "An error occurred.")
                    return
                elif event.stage == Stage.COMPLETED:
                    # Stream the final response token by token
                    final_text = state.final_response or ""
                    if final_text:
                        yield sse_token(final_text)
                    yield sse_completed()
                    return
                else:
                    yield sse_status(event.stage, tool_name=event.tool_name)

        except Exception as exc:
            logger.error(f"[{rid}] agent_stream unhandled: {exc}", exc_info=True)
            yield sse_error("An unexpected error occurred.")

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/v1/agent")
async def agent_endpoint(req: AgentRequest, request: Request):
    """
    [DEPRECATED FOR APPLICATION ORCHESTRATION]
    Central application orchestration is authoritative in AETHER_CORE (AETHER_BAC).
    This endpoint is preserved for model research evaluation and legacy test harness.
    """
    _verify_auth(request)
    logger.warning(
        "[DEPRECATION] /v1/agent invoked on AETHER_MODEL. "
        "Application-level agent orchestration belongs to AETHER_CORE in AETHER_BAC."
    )
    rid = str(uuid.uuid4())[:12]
    await _ensure_model_loaded()
    logger.info(f"[{rid}] POST /v1/agent | user='{req.user_id}'")

    state = AgentState(
        request_id=rid,
        conversation_id=req.conversation_id,
        user_input=req.prompt,
        user_id=req.user_id,
    )

    try:
        gen = await _orchestrator.run(state)
        async for _ in gen:
            pass  # consume all events (they drive state mutations)
    except Exception as exc:
        logger.error(f"[{rid}] Agent error: {exc}", exc_info=True)
        return {
            "status": "error",
            "detail": "An internal error occurred.",
            "steps_taken": state.current_step,
            "tool_calls": [],
        }

    if state.error:
        return {
            "status": "error",
            "detail": state.error,
            "steps_taken": state.current_step,
            "tool_calls": [r.__dict__ for r in state.tool_results],
        }

    return {
        "status": "done",
        "response": state.final_response or "",
        "steps_taken": state.current_step,
        "tool_calls": [r.__dict__ for r in state.tool_results],
    }


# ---------------------------------------------------------------------------
# Memory + knowledge endpoints (unchanged contract, updated internals)
# ---------------------------------------------------------------------------

@app.post("/v1/memory/remember", deprecated=True)
async def remember(req: RememberRequest, request: Request, response: Response):
    """
    [DEPRECATED — P3V-002 / P3-ARC-001] Legacy Python memory endpoint.
    Conversational memory and RAG are authoritatively handled by AETHER_BAC
    via PostgreSQL and pgvector. Maintained for backwards compatibility.
    """
    _verify_auth(request)
    response.headers["Deprecation"] = "true"
    response.headers["X-Aether-Authoritative-Service"] = "AETHER_BAC"
    if _memory_store is None:
        raise HTTPException(status_code=503, detail="Memory store not available")
    doc_id = _memory_store.remember(user_id=req.user_id, fact=req.fact)
    return {"stored": True, "doc_id": doc_id, "fact": req.fact, "deprecated": True}


@app.post("/v1/knowledge/index")
async def index_document(req: IndexDocumentRequest, request: Request):
    _verify_auth(request)
    if _retrieval_engine is None:
        raise HTTPException(status_code=503, detail="Retrieval engine not available")
    doc_id = _retrieval_engine.add_document(
        text=req.text, doc_id=req.doc_id, metadata=req.metadata
    )
    return {"indexed": True, "doc_id": doc_id}


@app.get("/v1/knowledge/count")
async def knowledge_count(request: Request):
    _verify_auth(request)
    if _retrieval_engine is None:
        raise HTTPException(status_code=503, detail="Retrieval engine not available")
    return {"count": _retrieval_engine.collection_count()}


# ---------------------------------------------------------------------------
# Embeddings endpoint (Local SentenceTransformer / bge-small-en-v1.5)
# ---------------------------------------------------------------------------

class EmbeddingRequest(BaseModel):
    content: Optional[str] = None
    input: Optional[Any] = None
    model: Optional[str] = None


_rag_init_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = (
    weakref.WeakKeyDictionary()
)


def _get_rag_init_lock() -> asyncio.Lock:
    """Return an asyncio.Lock scoped to the currently running event loop."""
    loop = asyncio.get_running_loop()
    lock = _rag_init_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _rag_init_locks[loop] = lock
    return lock


def _build_rag_components(
    existing_retrieval: Optional[RetrievalEngine],
    existing_memory: Optional[MemoryStore],
) -> tuple[RetrievalEngine, MemoryStore]:
    """Synchronously construct RetrievalEngine + shared MemoryStore (run in worker thread)."""
    retrieval = existing_retrieval
    if retrieval is None:
        os.makedirs(settings.retrieval.db_path, exist_ok=True)
        retrieval = RetrievalEngine(
            db_path=settings.retrieval.db_path,
            embedding_model=settings.retrieval.embedding_model,
            collection_name=settings.retrieval.knowledge_collection,
            relevance_threshold=settings.retrieval.relevance_threshold,
        )
    memory = existing_memory
    if memory is None:
        memory = MemoryStore(
            db_path=settings.retrieval.db_path,
            embedding_model=settings.retrieval.embedding_model,
            relevance_threshold=0.35,
            shared_embedder=retrieval.embedder,
            shared_client=retrieval.client,
        )
    return retrieval, memory


async def _ensure_rag_initialized() -> None:
    """Non-blocking, loop-safe, race-free lazy initializer for RAG + shared MemoryStore."""
    global _retrieval_engine, _memory_store
    if _retrieval_engine is not None and _memory_store is not None:
        return
    async with _get_rag_init_lock():
        if _retrieval_engine is not None and _memory_store is not None:
            return
        retrieval, memory = await asyncio.to_thread(
            _build_rag_components,
            _retrieval_engine,
            _memory_store,
        )
        _retrieval_engine = retrieval
        _memory_store = memory


@app.post("/embedding")
@app.post("/v1/embeddings")
@app.post("/api/embeddings")
async def create_embedding(req: EmbeddingRequest, request: Request):
    _verify_auth(request)
    global _retrieval_engine

    if _retrieval_engine is None:
        try:
            await _ensure_rag_initialized()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Embedding engine unavailable: {exc}")

    raw = req.content if req.content is not None else req.input
    if raw is None:
        raise HTTPException(status_code=400, detail="content or input field is required")

    texts: List[str] = []
    is_batch = False
    if isinstance(raw, str):
        texts = [raw]
    elif isinstance(raw, (list, tuple)):
        texts = [str(t) for t in raw]
        is_batch = True
    else:
        texts = [str(raw)]

    try:
        embeddings = _retrieval_engine.embedder.encode(texts, normalize_embeddings=True).tolist()
        first_emb = embeddings[0] if embeddings else []
        dimensions = len(first_emb)

        if not is_batch and req.content is not None:
            return {
                "embedding": first_emb,
                "dimensions": dimensions,
                "model": settings.retrieval.embedding_model,
            }

        return {
            "object": "list",
            "data": [
                {"object": "embedding", "index": idx, "embedding": emb}
                for idx, emb in enumerate(embeddings)
            ],
            "embedding": first_emb,
            "embeddings": embeddings,
            "dimensions": dimensions,
            "model": settings.retrieval.embedding_model,
        }
    except Exception as exc:
        logger.error(f"Embedding failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Embedding failed: {exc}")



# ---------------------------------------------------------------------------
# Legacy compat
# ---------------------------------------------------------------------------

@app.post("/audit")
@app.post("/v1/audit")
async def audit(request: Request):
    _verify_auth(request)
    body = await request.json()
    prompt = body.get("prompt") or body.get("message") or ""
    return {
        "has_rag": _retrieval_engine is not None,
        "has_memory": _memory_store is not None,
        "prompt_length_chars": len(prompt),
        "model": _model_status.model_name,
        "model_state": _model_status.state.value,
    }


# ---------------------------------------------------------------------------
# Shutdown Lifecycle
# ---------------------------------------------------------------------------

@app.on_event("shutdown")
async def shutdown_event():
    logger.info("[AETHER MODEL] Graceful shutdown initiated. Cleaning up runtime resources...")
    # Allow any small trailing stream tasks to exit cleanly


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "aether.api.server:app",
        host=settings.server.host,
        port=settings.server.port,
        reload=False,
        log_level=settings.server.log_level.lower(),
    )
