from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aether.api import server


class _MockRequest:
    def __init__(self, disconnected):
        self._disconnected = disconnected

    async def is_disconnected(self):
        return self._disconnected()


@asynccontextmanager
async def _open_stream(engine, disconnected=lambda: False):
    semaphore = asyncio.Semaphore(1)
    model_status = SimpleNamespace(active_generations=0)
    request = _MockRequest(disconnected)
    with (
        patch.object(server, "_verify_auth"),
        patch.object(server, "_check_rate_limit"),
        patch.object(server, "_ensure_model_loaded", new=AsyncMock()),
        patch.object(server, "_llama_engine", engine),
        patch.object(server, "_concurrency_sem", semaphore),
        patch.object(server, "_model_status", model_status),
    ):
        response = await server.stream_generate(
            server.GenerateRequest(prompt="stream test"),
            request,
        )
        try:
            yield response, semaphore, model_status
        finally:
            await response.body_iterator.aclose()


async def _collect(iterator):
    return [
        chunk
        async for chunk in iterator
        if chunk != ": loading\n\n"
    ]


async def _next_payload(iterator):
    while True:
        chunk = await iterator.__anext__()
        if chunk != ": loading\n\n":
            return chunk


def test_stream_forwards_first_chunk_before_generation_completes():
    async def run():
        producer_waiting = threading.Event()
        continue_producing = threading.Event()

        class MockEngine:
            def stream_generate(self, **kwargs):
                def chunks():
                    yield {"delta": "first", "done": False, "tokens_generated": 1}
                    producer_waiting.set()
                    if not continue_producing.wait(timeout=2):
                        raise TimeoutError("test did not release producer")
                    yield {"delta": "second", "done": False, "tokens_generated": 2}
                    yield {"delta": "", "done": True, "tokens_generated": 2}

                return chunks()

        async with _open_stream(MockEngine()) as (response, _, _):
            iterator = response.body_iterator.__aiter__()
            first = await asyncio.wait_for(_next_payload(iterator), timeout=1)
            assert '"delta": "first"' in first
            assert await asyncio.to_thread(producer_waiting.wait, 1)

            continue_producing.set()
            remaining = await asyncio.wait_for(_collect(iterator), timeout=1)

        assert any('"delta": "second"' in chunk for chunk in remaining)
        assert remaining[-1] == "data: [DONE]\n\n"

    asyncio.run(run())


def test_stream_surfaces_generation_exception_and_terminates_sse():
    async def run():
        class MockEngine:
            def stream_generate(self, **kwargs):
                def chunks():
                    raise RuntimeError("mock generation failure")
                    yield {}

                return chunks()

        async with _open_stream(MockEngine()) as (response, _, _):
            chunks = await asyncio.wait_for(_collect(response.body_iterator), timeout=1)

        error = json.loads(chunks[0].removeprefix("data: ").strip())
        assert error["error"] == "mock generation failure"
        assert chunks[-1] == "data: [DONE]\n\n"

    asyncio.run(run())


def test_stream_reports_unexpected_clean_producer_end():
    async def run():
        class MockEngine:
            def stream_generate(self, **kwargs):
                return iter(())

        async with _open_stream(MockEngine()) as (response, _, _):
            chunks = await asyncio.wait_for(_collect(response.body_iterator), timeout=1)

        error = json.loads(chunks[0].removeprefix("data: ").strip())
        assert error["error"] == "Generation stream ended without a completion event."
        assert chunks[-1] == "data: [DONE]\n\n"

    asyncio.run(run())


def test_stream_preserves_engine_finish_reason_in_existing_sse_terminal_event():
    async def run():
        class MockEngine:
            def stream_generate(self, **kwargs):
                return iter([
                    {
                        "delta": "",
                        "done": True,
                        "tokens_generated": 3,
                        "finish_reason": "length",
                    },
                ])

        async with _open_stream(MockEngine()) as (response, _, _):
            chunks = await _collect(response.body_iterator)

        terminal = next(
            json.loads(chunk.removeprefix("data: ").strip())
            for chunk in chunks
            if chunk.startswith("data: {") and '"final": true' in chunk
        )
        assert terminal["finish_reason"] == "length"
        assert chunks[-1] == "data: [DONE]\n\n"


def test_stream_flushes_loading_sse_before_lazy_model_initialization():
    async def run():
        load_started = asyncio.Event()
        release_load = asyncio.Event()

        async def slow_load():
            load_started.set()
            await release_load.wait()

        class MockEngine:
            def stream_generate(self, **kwargs):
                return iter([
                    {"delta": "ready", "done": False, "tokens_generated": 1},
                    {"delta": "", "done": True, "tokens_generated": 1},
                ])

        semaphore = asyncio.Semaphore(1)
        model_status = SimpleNamespace(active_generations=0)
        request = _MockRequest(lambda: False)
        with (
            patch.object(server, "_verify_auth"),
            patch.object(server, "_check_rate_limit"),
            patch.object(server, "_ensure_model_loaded", slow_load),
            patch.object(server, "_llama_engine", MockEngine()),
            patch.object(server, "_concurrency_sem", semaphore),
            patch.object(server, "_model_status", model_status),
        ):
            response = await server.stream_generate(
                server.GenerateRequest(prompt="stream test"),
                request,
            )
            assert response.headers["cache-control"] == "no-cache, no-transform"
            assert response.headers["x-accel-buffering"] == "no"

            iterator = response.body_iterator.__aiter__()
            first = await asyncio.wait_for(iterator.__anext__(), timeout=1)
            assert first == ": loading\n\n"

            next_chunk = asyncio.create_task(iterator.__anext__())
            assert await asyncio.wait_for(load_started.wait(), timeout=1)
            release_load.set()
            first_payload = await asyncio.wait_for(next_chunk, timeout=1)
            remaining = await asyncio.wait_for(_collect(iterator), timeout=1)

        assert '"delta": "ready"' in first_payload
        assert remaining[-1] == "data: [DONE]\n\n"

    asyncio.run(run())

    asyncio.run(run())


def test_closing_stream_sets_abort_and_releases_generation_slot():
    async def run():
        producer_stopped = threading.Event()
        captured_abort = []

        class MockEngine:
            def stream_generate(self, abort_event, **kwargs):
                captured_abort.append(abort_event)

                def chunks():
                    try:
                        yield {"delta": "first", "done": False, "tokens_generated": 1}
                        while not abort_event.wait(0.01):
                            yield {"delta": "next", "done": False, "tokens_generated": 2}
                    finally:
                        producer_stopped.set()

                return chunks()

        async with _open_stream(MockEngine()) as (response, semaphore, model_status):
            iterator = response.body_iterator.__aiter__()
            first = await asyncio.wait_for(_next_payload(iterator), timeout=1)
            assert '"delta": "first"' in first
            await iterator.aclose()

            assert captured_abort[0].is_set()
            assert await asyncio.to_thread(producer_stopped.wait, 1)
            assert model_status.active_generations == 0
            await asyncio.wait_for(semaphore.acquire(), timeout=0.1)
            semaphore.release()

    asyncio.run(run())


def test_client_disconnect_interrupts_wait_for_next_chunk():
    async def run():
        disconnected = asyncio.Event()
        producer_started = threading.Event()
        observed_abort = threading.Event()

        class MockEngine:
            def stream_generate(self, abort_event, **kwargs):
                def chunks():
                    producer_started.set()
                    while not abort_event.wait(0.01):
                        pass
                    observed_abort.set()
                    if False:
                        yield {}

                return chunks()

        async with _open_stream(
            MockEngine(), disconnected=lambda: disconnected.is_set()
        ) as (response, semaphore, model_status):
            consume = asyncio.create_task(_collect(response.body_iterator))
            assert await asyncio.to_thread(producer_started.wait, 1)
            await asyncio.sleep(0.02)
            disconnected.set()
            chunks = await asyncio.wait_for(consume, timeout=1)

            assert chunks == []
            assert await asyncio.to_thread(observed_abort.wait, 1)
            assert model_status.active_generations == 0
            await asyncio.wait_for(semaphore.acquire(), timeout=0.1)
            semaphore.release()

    asyncio.run(run())
