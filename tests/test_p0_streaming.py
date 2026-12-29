from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from aether.api import server


class _MockRequest:
    def __init__(self, disconnected):
        self._disconnected = disconnected

    async def is_disconnected(self):
        return self._disconnected()


def test_nonstream_timeout_holds_capacity_until_native_worker_finishes():
    async def run():
        worker_started = threading.Event()
        release_worker = threading.Event()
        semaphore = asyncio.Semaphore(1)
        model_status = SimpleNamespace(active_generations=0)

        class MockEngine:
            def generate(self, **kwargs):
                worker_started.set()
                release_worker.wait(timeout=2)
                return SimpleNamespace(success=True, text="done")

        request = _MockRequest(lambda: False)
        with (
            patch.object(server, "_verify_auth"),
            patch.object(server, "_check_rate_limit"),
            patch.object(server, "_ensure_model_loaded", new=AsyncMock()),
            patch.object(server, "_llama_engine", MockEngine()),
            patch.object(server, "_concurrency_sem", semaphore),
            patch.object(server, "_model_status", model_status),
            patch.object(
                server,
                "settings",
                SimpleNamespace(agent=SimpleNamespace(generation_timeout_s=0.01)),
            ),
        ):
            try:
                with pytest.raises(server.HTTPException) as error:
                    await server.generate(
                        server.GenerateRequest(
                            prompt="timeout test",
                            use_rag=False,
                            use_memory=False,
                        ),
                        request,
                    )
                assert error.value.status_code == 504
                assert await asyncio.to_thread(worker_started.wait, 1)
                assert model_status.active_generations == 1
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(semaphore.acquire(), timeout=0.01)

                release_worker.set()
                for _ in range(100):
                    if model_status.active_generations == 0:
                        break
                    await asyncio.sleep(0.01)

                assert model_status.active_generations == 0
                await asyncio.wait_for(semaphore.acquire(), timeout=0.1)
                semaphore.release()
            finally:
                release_worker.set()

    asyncio.run(run())


def test_nonstream_disconnect_holds_capacity_until_native_worker_finishes():
    async def run():
        worker_started = threading.Event()
        release_worker = threading.Event()
        disconnected = threading.Event()
        semaphore = asyncio.Semaphore(1)
        model_status = SimpleNamespace(active_generations=0)

        class MockEngine:
            def generate(self, **kwargs):
                worker_started.set()
                release_worker.wait(timeout=2)
                return SimpleNamespace(success=True, text="done")

        with (
            patch.object(server, "_verify_auth"),
            patch.object(server, "_check_rate_limit"),
            patch.object(server, "_ensure_model_loaded", new=AsyncMock()),
            patch.object(server, "_llama_engine", MockEngine()),
            patch.object(server, "_concurrency_sem", semaphore),
            patch.object(server, "_model_status", model_status),
            patch.object(
                server,
                "settings",
                SimpleNamespace(agent=SimpleNamespace(generation_timeout_s=1)),
            ),
        ):
            try:
                task = asyncio.create_task(
                    server.generate(
                        server.GenerateRequest(
                            prompt="disconnect test",
                            use_rag=False,
                            use_memory=False,
                        ),
                        _MockRequest(lambda: disconnected.is_set()),
                    ),
                )
                assert await asyncio.to_thread(worker_started.wait, 1)
                disconnected.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=1)

                assert model_status.active_generations == 1
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(semaphore.acquire(), timeout=0.01)

                release_worker.set()
                for _ in range(100):
                    if model_status.active_generations == 0:
                        break
                    await asyncio.sleep(0.01)

                assert model_status.active_generations == 0
                await asyncio.wait_for(semaphore.acquire(), timeout=0.1)
                semaphore.release()
            finally:
                release_worker.set()

    asyncio.run(run())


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
        assert error["code"] == "GENERATION_FAILED"
        assert error["finish_reason"] == "error"
        assert all(chunk != "data: [DONE]\n\n" for chunk in chunks)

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
        assert error["code"] == "INCOMPLETE_STREAM"
        assert error["finish_reason"] == "error"
        assert all(chunk != "data: [DONE]\n\n" for chunk in chunks)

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


def test_closing_at_initial_heartbeat_releases_generation_slot_once():
    async def run():
        class MockEngine:
            def stream_generate(self, **kwargs):
                return iter(())

        async with _open_stream(MockEngine()) as (response, semaphore, model_status):
            iterator = response.body_iterator.__aiter__()
            assert await iterator.__anext__() == ": loading\n\n"
            await iterator.aclose()
            await response.background()

            assert model_status.active_generations == 0
            await asyncio.wait_for(semaphore.acquire(), timeout=0.1)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(semaphore.acquire(), timeout=0.01)
            semaphore.release()

    asyncio.run(run())


def test_cancellation_during_model_load_releases_generation_slot_once():
    async def run():
        load_started = asyncio.Event()
        never_finish_load = asyncio.Event()

        async def slow_load():
            load_started.set()
            await never_finish_load.wait()

        class MockEngine:
            def stream_generate(self, **kwargs):
                return iter(())

        semaphore = asyncio.Semaphore(1)
        model_status = SimpleNamespace(active_generations=0)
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
                _MockRequest(lambda: False),
            )
            iterator = response.body_iterator.__aiter__()
            assert await iterator.__anext__() == ": loading\n\n"

            load_task = asyncio.create_task(iterator.__anext__())
            await asyncio.wait_for(load_started.wait(), timeout=1)
            load_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await load_task
            await iterator.aclose()
            await response.background()

            assert model_status.active_generations == 0
            await asyncio.wait_for(semaphore.acquire(), timeout=0.1)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(semaphore.acquire(), timeout=0.01)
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
