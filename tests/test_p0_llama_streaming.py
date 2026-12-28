from __future__ import annotations

import threading

from aether.core.llama_engine import EngineState, LlamaCppEngine


class _MockLlama:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []
        self.pulled = 0

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)

        def generate():
            for chunk in self.chunks:
                self.pulled += 1
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk

        return generate()


def _engine(mock_llama):
    engine = LlamaCppEngine.__new__(LlamaCppEngine)
    engine.state = EngineState.READY
    engine._llm = mock_llama
    engine._lock = threading.RLock()
    engine._n_ctx = 4096
    engine.tokenize = lambda text, *args, **kwargs: []
    return engine


def _chunk(content=None, finish_reason=None):
    delta = {} if content is None else {"content": content}
    return {
        "choices": [
            {"delta": delta, "finish_reason": finish_reason},
        ],
    }


def test_stream_forwards_native_chunks_incrementally_and_preserves_length_finish():
    mock_llama = _MockLlama(
        [
            _chunk("A"),
            _chunk("B"),
            _chunk(finish_reason="length"),
        ]
    )
    engine = _engine(mock_llama)
    stream = engine.stream_generate(
        "prompt",
        max_tokens=2,
        stop=["<stop>"],
    )

    first = next(stream)
    assert first == {"delta": "A", "done": False, "tokens_generated": 1}
    assert mock_llama.pulled == 1

    second = next(stream)
    assert second == {"delta": "B", "done": False, "tokens_generated": 2}
    assert mock_llama.pulled == 2

    final = next(stream)
    assert final["done"] is True
    assert final["finish_reason"] == "length"
    assert final["tokens_generated"] == 2
    assert mock_llama.calls[0]["stream"] is True
    assert mock_llama.calls[0]["max_tokens"] == 2
    assert mock_llama.calls[0]["stop"] == ["<stop>"]


def test_stream_preserves_native_stop_reason_and_counts_empty_content_chunks():
    mock_llama = _MockLlama(
        [
            _chunk("visible"),
            _chunk(""),
            _chunk("next"),
            _chunk(finish_reason="stop"),
        ]
    )
    chunks = list(_engine(mock_llama).stream_generate("prompt", max_tokens=4))

    assert chunks[0]["tokens_generated"] == 1
    assert chunks[1]["delta"] == "next"
    assert chunks[1]["tokens_generated"] == 3
    assert chunks[-1]["finish_reason"] == "stop"
    assert chunks[-1]["tokens_generated"] == 3


def test_stream_error_after_partial_output_keeps_generated_chunk_count():
    mock_llama = _MockLlama(
        [
            _chunk("partial"),
            RuntimeError("native stream failure"),
        ]
    )
    chunks = list(_engine(mock_llama).stream_generate("prompt"))

    assert chunks[0]["delta"] == "partial"
    assert chunks[-1]["error"] == "native stream failure"
    assert chunks[-1]["tokens_generated"] == 1


def test_abort_does_not_pull_another_native_chunk():
    abort_event = threading.Event()
    mock_llama = _MockLlama([_chunk("first"), _chunk("must not be pulled")])
    stream = _engine(mock_llama).stream_generate("prompt", abort_event=abort_event)

    assert next(stream)["delta"] == "first"
    abort_event.set()
    final = next(stream)

    assert mock_llama.pulled == 1
    assert final["done"] is True
