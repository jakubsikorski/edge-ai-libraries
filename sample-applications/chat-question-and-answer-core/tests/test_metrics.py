# SPDX-FileCopyrightText: (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import threading
import time
import types
from typing import Any, Optional

import httpx
import pytest
from langchain_core.language_models.llms import LLM
from langchain_core.outputs import GenerationChunk
from langchain_core.prompts import ChatPromptTemplate
from prometheus_client import REGISTRY

from tests.test_sources import (
    CANDIDATES,
    FakePipeline,
    FakePipelineLLM,
    FakeReranker,
    FakeStreamer,
    FakeVectorStore,
)

SERIES = {
    "ok": ("chatqna_requests_total", {"outcome": "ok"}),
    "error": ("chatqna_requests_total", {"outcome": "error"}),
    "timeout": ("chatqna_requests_total", {"outcome": "timeout"}),
    "request": ("chatqna_request_seconds_count", {}),
    "ttft": ("chatqna_ttft_seconds_count", {}),
    "ttft_sum": ("chatqna_ttft_seconds_sum", {}),
    "decode": ("chatqna_decode_tokens_per_second_count", {}),
    "decode_sum": ("chatqna_decode_tokens_per_second_sum", {}),
    "queue": ("chatqna_queue_wait_seconds_count", {}),
    "in_flight": ("chatqna_requests_in_flight", {}),
    "input_tokens": ("chatqna_input_tokens_total", {}),
    "output_tokens": ("chatqna_output_tokens_total", {}),
    "retrieval": ("chatqna_retrieval_seconds_count", {}),
    "rerank": ("chatqna_rerank_seconds_count", {}),
}


def sample(key):
    from app.metrics import LABEL_VALUES

    name, extra = SERIES[key]
    return REGISTRY.get_sample_value(name, {**LABEL_VALUES, **extra}) or 0.0


class Snapshot:
    def __init__(self):
        self.before = {key: sample(key) for key in SERIES}

    def delta(self, key):
        from app.metrics import flush

        flush()  # Token recounts run on the metrics thread.
        return sample(key) - self.before[key]

    def changed(self):
        return {key: self.delta(key) for key in SERIES if self.delta(key)}


class WordTokenizer:
    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return text.split()


class StreamLLM(LLM):
    """Streams like HuggingFacePipeline._stream: one on_llm_new_token per generation step."""

    tokens: list = []
    first_delay: float = 0.0
    delay: float = 0.0
    fail_at: Optional[int] = None

    @property
    def _llm_type(self) -> str:
        return "step"

    def _call(self, prompt, stop=None, run_manager=None, **kwargs):
        return "".join(self.tokens)

    def _stream(self, prompt, stop=None, run_manager=None, **kwargs):
        time.sleep(self.first_delay)
        for i, text in enumerate(self.tokens):
            if self.fail_at == i:
                raise RuntimeError("generation failed")
            if i and self.delay:
                time.sleep(self.delay)
            chunk = GenerationChunk(text=text)
            if run_manager:
                run_manager.on_llm_new_token(text, chunk=chunk)
            yield chunk


class StepLLM(StreamLLM):
    """A StreamLLM with an HF-like `pipeline.tokenizer` (OpenVINO LLM on CPU/GPU)."""

    pipeline: Any = None


def with_tokenizer():
    return types.SimpleNamespace(tokenizer=WordTokenizer())


@pytest.fixture
def chain():
    from app import chain as chain_module
    return chain_module


@pytest.fixture
def config():
    from app.config import config as settings
    return settings


@pytest.fixture
def default_path(mocker, chain, config):
    """Default /chat path (RETURN_SOURCES off, empty vector store) with a StepLLM."""

    mocker.patch.object(config, "RETURN_SOURCES", False)
    mocker.patch.object(chain, "prompt", ChatPromptTemplate.from_template("{context}Q: {question}"), create=True)
    mocker.patch("app.server.get_retriever", return_value=None)

    def use(llm):
        mocker.patch.object(chain, "llm", llm, create=True)
        return llm

    return use


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from app.server import app

    return TestClient(app, raise_server_exceptions=False)


def test_metrics_endpoint_lists_all_series(client):
    from app.metrics import LABEL_VALUES

    response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    text = response.text
    for name in (
        "chatqna_ttft_seconds_bucket",
        "chatqna_queue_wait_seconds_bucket",
        "chatqna_decode_tokens_per_second_bucket",
        "chatqna_request_seconds_bucket",
        "chatqna_requests_in_flight",
        "chatqna_retrieval_seconds_bucket",
        "chatqna_rerank_seconds_bucket",
        "chatqna_input_tokens_total",
        "chatqna_output_tokens_total",
    ):
        assert name in text
    for outcome in ("ok", "error", "timeout"):
        assert f'outcome="{outcome}"' in text
    assert set(LABEL_VALUES) == {"model", "device", "precision"}
    assert f'model="{LABEL_VALUES["model"]}"' in text
    assert sample("timeout") == 0


def test_precision_per_device(mocker, config):
    from app import metrics

    mocker.patch.object(config, "MODEL_RUNTIME", "openvino")
    for device, precision in (("CPU", "int8"), ("GPU.0", "int8"), ("NPU", "int4")):
        mocker.patch.object(config, "LLM_DEVICE", device)
        assert metrics._precision() == precision
    mocker.patch.object(config, "MODEL_RUNTIME", "ollama")
    assert metrics._precision() == "unknown"


def test_stream_default_path_records_all_series(client, default_path):
    default_path(StepLLM(tokens=["one ", "two ", "three ", "four"], first_delay=0.05, delay=0.01, pipeline=with_tokenizer()))
    snap = Snapshot()

    response = client.post("/chat", json={"input": "What is AI?", "stream": True})

    assert response.status_code == 200
    assert response.text == "data: one \n\ndata: two \n\ndata: three \n\ndata: four\n\n"
    assert snap.delta("ok") == 1
    assert snap.delta("request") == 1
    assert snap.delta("ttft") == 1
    assert 0.05 <= snap.delta("ttft_sum") < 1.0
    assert snap.delta("decode") == 1
    # 4 tokens (recounted with the tokenizer), 3 steps of >= 10 ms.
    assert 0 < snap.delta("decode_sum") <= 3 / 0.03
    assert snap.delta("output_tokens") == 4
    assert snap.delta("input_tokens") == len("Human: Q: What is AI?".split())
    assert snap.delta("error") == 0
    assert snap.delta("in_flight") == 0
    # No generation lock on the default path.
    assert snap.delta("queue") == 0


def test_stream_without_tokenizer_records_ttft_only(client, default_path):
    default_path(StepLLM(tokens=["a ", "b ", "c"], pipeline=None))
    snap = Snapshot()

    response = client.post("/chat", json={"input": "Q?", "stream": True})

    assert response.status_code == 200
    assert snap.delta("ok") == 1
    assert snap.delta("ttft") == 1
    assert snap.delta("decode") == 0
    assert snap.delta("output_tokens") == 0


def test_single_token_answer_has_no_decode_rate(client, default_path):
    default_path(StepLLM(tokens=["Yes"], pipeline=with_tokenizer()))
    snap = Snapshot()

    client.post("/chat", json={"input": "Q?", "stream": True})

    assert snap.delta("ttft") == 1
    assert snap.delta("decode") == 0
    assert snap.delta("output_tokens") == 1


def test_non_stream_records_request_only(client, default_path):
    default_path(StepLLM(tokens=["a ", "b"], pipeline=with_tokenizer()))
    snap = Snapshot()

    response = client.post("/chat", json={"input": "Q?", "stream": False})

    assert response.json() == {"status": "Success", "metadata": "a b"}
    assert snap.changed() == {"ok": 1, "request": 1}


def test_failure_before_response_is_error(client, mocker, default_path):
    default_path(StepLLM(tokens=["a"]))
    mocker.patch("app.server.build_chain", side_effect=RuntimeError("broken"))
    snap = Snapshot()

    response = client.post("/chat", json={"input": "Q?", "stream": True})

    assert response.status_code == 500
    assert snap.changed() == {"error": 1}


def test_http_500_is_error(client, mocker):
    from fastapi import HTTPException

    mocker.patch("app.server.check_prompt_fits", side_effect=HTTPException(status_code=503, detail="busy"))
    snap = Snapshot()

    assert client.post("/chat", json={"input": "Q?"}).status_code == 503
    assert snap.changed() == {"error": 1}


def test_failure_after_200_is_error(client, default_path):
    default_path(StepLLM(tokens=["a ", "b ", "c"], fail_at=2, pipeline=with_tokenizer()))
    snap = Snapshot()

    response = client.post("/chat", json={"input": "Q?", "stream": True})

    assert response.status_code == 200
    assert snap.changed() == {"error": 1}


@pytest.mark.parametrize("payload", [{"input": ""}, {"stream": True}, {"input": "Q?", "stream": "maybe"}])
def test_caller_rejections_are_not_counted(client, payload):
    snap = Snapshot()

    assert client.post("/chat", json=payload).status_code == 422
    assert snap.changed() == {}


def test_prompt_too_long_is_not_counted(client, mocker):
    from app.openvino_xpu import PromptTooLongError

    mocker.patch("app.server.check_prompt_fits", side_effect=PromptTooLongError("too long"))
    snap = Snapshot()

    assert client.post("/chat", json={"input": "Q?"}).status_code == 413
    assert snap.changed() == {}


def _chat_scope():
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/chat",
        "raw_path": b"/chat",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"host", b"test")],
        "client": ("test", 1),
        "server": ("test", 80),
    }


async def test_client_disconnect_counts_neither_and_restores_gauge(default_path):
    from app.server import app

    default_path(StepLLM(tokens=["t "] * 200, delay=0.005, pipeline=with_tokenizer()))
    body = json.dumps({"input": "Q?", "stream": True}).encode()
    disconnected = asyncio.Event()
    requested = False
    in_flight_during = []
    snap = Snapshot()

    async def receive():
        nonlocal requested
        if not requested:
            requested = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            in_flight_during.append(snap.delta("in_flight"))
            disconnected.set()

    await asyncio.wait_for(app(_chat_scope(), receive, send), timeout=10)

    assert in_flight_during and in_flight_during[0] == 1
    assert snap.changed() == {}


async def test_concurrent_requests_keep_their_own_timers(default_path):
    from app.server import app

    class PerQuestionLLM(StepLLM):
        def _stream(self, prompt, stop=None, run_manager=None, **kwargs):
            self_delay = 0.3 if "slow" in prompt else 0.0
            time.sleep(self_delay)
            yield from super()._stream(prompt, stop, run_manager, **kwargs)

    default_path(PerQuestionLLM(tokens=["a ", "b"], pipeline=with_tokenizer()))
    snap = Snapshot()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        responses = await asyncio.gather(
            http.post("/chat", json={"input": "slow", "stream": True}),
            http.post("/chat", json={"input": "fast", "stream": True}),
        )

    assert [r.status_code for r in responses] == [200, 200]
    assert snap.delta("ok") == 2
    assert snap.delta("ttft") == 2
    # One TTFT of ~0.3 s and one near 0: timers are not shared between requests.
    assert 0.3 <= snap.delta("ttft_sum") < 0.5
    assert snap.delta("in_flight") == 0


# --- RETURN_SOURCES paths (generation lock) -------------------------------------------------

@pytest.fixture
def sources_path(mocker, chain, config):
    pytest.importorskip("transformers")
    mocker.patch("transformers.TextIteratorStreamer", FakeStreamer)
    mocker.patch.object(config, "RETURN_SOURCES", True)
    mocker.patch.object(config, "_ENABLE_RERANK", True)
    mocker.patch.object(config, "RETRIEVAL_TRANSLATE_PROMPT", "")
    mocker.patch.object(chain, "prompt", ChatPromptTemplate.from_template("{context}\nQ: {question}"), create=True)
    mocker.patch.object(chain, "vectorstore", FakeVectorStore(CANDIDATES))
    mocker.patch.object(chain, "reranker", FakeReranker(), create=True)


def test_stream_with_sources_counts_generated_steps(client, mocker, chain, sources_path):
    pipeline = FakePipeline(tokens=["1. Disconnect ", "the ", "battery"], delay=0.01)
    mocker.patch.object(chain, "llm", FakePipelineLLM(pipeline), create=True)
    snap = Snapshot()

    response = client.post("/chat", json={"input": "How?", "stream": True})

    assert response.status_code == 200
    assert snap.delta("ok") == 1
    assert snap.delta("queue") == 1
    assert snap.delta("ttft") == 1
    assert snap.delta("decode") == 1
    assert 0 < snap.delta("decode_sum") <= 2 / 0.02
    assert snap.delta("output_tokens") == 3
    assert snap.delta("input_tokens") == len(pipeline.prompts[0].split())
    assert snap.delta("retrieval") == 1
    assert snap.delta("rerank") == 1
    assert snap.delta("in_flight") == 0


def test_json_with_sources_records_queue_wait(client, mocker, chain, sources_path):
    fake_chain = mocker.Mock()
    fake_chain.invoke.return_value = "Answer [S1]."
    mocker.patch.object(chain, "build_answer_chain", return_value=fake_chain)
    snap = Snapshot()

    response = client.post("/chat", json={"input": "How?", "stream": False})

    assert response.status_code == 200
    assert snap.delta("queue") == 1
    assert snap.delta("ok") == 1
    assert snap.delta("ttft") == 0


def test_stream_with_sources_without_pipeline_uses_callback(client, mocker, chain, sources_path):
    mocker.patch.object(chain, "llm", StreamLLM(tokens=["a ", "b"]), create=True)
    mocker.patch.object(chain, "build_answer_chain", return_value=chain.prompt | chain.llm)
    snap = Snapshot()

    response = client.post("/chat", json={"input": "How?", "stream": True})

    assert response.status_code == 200
    assert snap.delta("ok") == 1
    assert snap.delta("ttft") == 1
    # No generation lock and no tokenizer (e.g. Ollama).
    assert snap.delta("queue") == 0
    assert snap.delta("decode") == 0


async def test_cancelled_while_waiting_records_no_queue_wait(mocker, chain, sources_path):
    import anyio

    mocker.patch.object(chain, "llm", FakePipelineLLM(FakePipeline()), create=True)
    snap = Snapshot()

    assert chain._generation_lock.acquire(timeout=5)
    releaser = threading.Timer(0.5, chain._generation_lock.release)
    releaser.start()
    with anyio.move_on_after(0.05):
        await chain.stream_answer("prompt").__anext__()
    releaser.join()
    # Let the worker notice the cancellation and exit without taking the lock.
    assert chain._generation_lock.acquire(timeout=5)
    chain._generation_lock.release()
    time.sleep(0.2)

    assert snap.delta("queue") == 0
    assert snap.delta("ttft") == 0


async def test_disconnect_during_generation_records_no_generation(mocker, chain, sources_path):
    mocker.patch.object(chain, "llm", FakePipelineLLM(FakePipeline(delay=0.001)), create=True)
    snap = Snapshot()

    stream = chain.stream_answer("prompt")
    await stream.__anext__()
    await stream.aclose()
    assert chain._generation_lock.acquire(timeout=5)
    chain._generation_lock.release()

    assert snap.delta("queue") == 1
    assert snap.delta("ttft") == 0
    assert snap.delta("decode") == 0


def test_count_steps_never_breaks_streaming(chain):
    seen = []

    class Streamer:
        def put(self, value):
            seen.append(value)

    stats = types.SimpleNamespace(input_tokens=None, step=lambda **kwargs: 1 / 0)
    streamer = Streamer()
    chain._count_steps(streamer, stats)
    streamer.put(object())
    streamer.put(object())

    assert len(seen) == 2


# --- OpenVINO GenAI (LLM on NPU) ------------------------------------------------------------

class FakeTTFT:
    # Below the time FakeOVPipe takes to stream its chunks (1 ms each).
    mean = 0.5


class FakePerfMetrics:
    def get_ttft(self):
        return FakeTTFT()

    def get_num_generated_tokens(self):
        return 5

    def get_num_input_tokens(self):
        return 7


@pytest.fixture
def genai(monkeypatch):
    pytest.importorskip("torch")
    from tests.test_xpu import FakeOVPipe, FakeStreamingStatus

    module = types.ModuleType("openvino_genai")
    module.StreamingStatus = FakeStreamingStatus
    monkeypatch.setitem(__import__("sys").modules, "openvino_genai", module)

    class PerfPipe(FakeOVPipe):
        def generate(self, prompt, generation_config, streamer):
            super().generate(prompt, generation_config, streamer)
            return types.SimpleNamespace(perf_metrics=FakePerfMetrics())

    def make(chunks, perf=True):
        from app.openvino_xpu import GenAILLM

        pipe = PerfPipe(chunks=chunks) if perf else FakeOVPipe(chunks=chunks)
        return GenAILLM(ov_pipe=pipe, max_new_tokens=100)

    return make


@pytest.mark.parametrize("return_sources", [False, True])
def test_genai_uses_perf_metrics(client, mocker, chain, config, genai, return_sources):
    mocker.patch.object(config, "RETURN_SOURCES", return_sources)
    mocker.patch.object(config, "RETRIEVAL_TRANSLATE_PROMPT", "")
    mocker.patch.object(chain, "vectorstore", None)
    mocker.patch.object(chain, "prompt", ChatPromptTemplate.from_template("{context}Q: {question}"), create=True)
    mocker.patch("app.server.get_retriever", return_value=None)
    mocker.patch.object(chain, "llm", genai(["a ", "b ", "c ", "d ", "e"]))
    snap = Snapshot()

    response = client.post("/chat", json={"input": "Q?", "stream": True})

    assert response.status_code == 200
    assert snap.delta("ok") == 1
    assert snap.delta("ttft") == 1
    assert snap.delta("ttft_sum") == pytest.approx(0.0005)
    assert snap.delta("output_tokens") == 5
    assert snap.delta("input_tokens") == 7
    assert snap.delta("decode") == 1
    # Generation lock (RETURN_SOURCES) or the GenAILLM lock (NPU lock on NPU).
    assert snap.delta("queue") == 1


def test_genai_without_perf_metrics_still_times_first_token(client, mocker, chain, config, genai):
    mocker.patch.object(config, "RETURN_SOURCES", False)
    mocker.patch.object(chain, "prompt", ChatPromptTemplate.from_template("{context}Q: {question}"), create=True)
    mocker.patch("app.server.get_retriever", return_value=None)
    # FakeOVPipe.generate returns None.
    mocker.patch.object(chain, "llm", genai(["a ", "b"], perf=False))
    snap = Snapshot()

    response = client.post("/chat", json={"input": "Q?", "stream": True})

    assert response.status_code == 200
    assert snap.delta("ttft") == 1
    assert snap.delta("decode") == 0
    assert snap.delta("output_tokens") == 0


def test_genai_cancelled_while_waiting_for_its_lock_records_nothing(genai):
    from app.metrics import GenerationStats

    llm = genai(["a"])
    stats = GenerationStats()
    cancel = threading.Event()
    assert llm._lock.acquire(timeout=5)
    worker = threading.Thread(target=llm.stream_text, args=("prompt",), kwargs={"cancel": cancel, "stats": stats})
    snap = Snapshot()
    worker.start()
    cancel.set()
    llm._lock.release()
    worker.join(timeout=5)

    assert snap.delta("queue") == 0
    assert stats.started is None


# --- Units --------------------------------------------------------------------------------

def test_generation_stats_rules():
    from app.metrics import GenerationStats

    snap = Snapshot()
    stats = GenerationStats()
    stats.record()  # Never started: nothing observed.
    stats.start()
    stats.step(tokens=1)
    stats.record()  # One token: TTFT but no decode rate.
    assert snap.delta("ttft") == 1
    assert snap.delta("decode") == 0

    engine = GenerationStats()
    engine.start(engine=True)
    engine.start()  # Callback start after the engine took over is ignored.
    engine.step()
    assert engine.first is None
    engine.from_perf_metrics(object())  # Unusable perf metrics are ignored.
    engine.from_perf_metrics(None)
    assert engine.output_tokens is None


def test_generation_stats_record_never_raises(mocker):
    from app import metrics

    stats = metrics.GenerationStats()
    stats.start()
    stats.step(tokens=3)
    mocker.patch.object(metrics, "observe", side_effect=RuntimeError("registry broken"))
    stats.record()


def test_observe_drops_missing_and_negative_values():
    from app import metrics

    snap = Snapshot()
    metrics.observe(metrics.TTFT_SECONDS, None)
    metrics.observe(metrics.TTFT_SECONDS, -1.0)
    assert snap.delta("ttft") == 0


def test_count_tokens_guards():
    from app.metrics import count_tokens

    class Broken:
        def encode(self, text, add_special_tokens=True):
            raise ValueError("bad")

    assert count_tokens(None, "text") is None
    assert count_tokens(WordTokenizer(), None) is None
    assert count_tokens(Broken(), "text") is None
    assert count_tokens(WordTokenizer(), "a b c") == 3


def test_callback_without_generations():
    from app.metrics import GenerationCallback

    callback = GenerationCallback(WordTokenizer())
    callback.on_llm_end(types.SimpleNamespace(generations=[]))
    assert callback.text is None


def test_instrument_route_requires_route():
    from fastapi import FastAPI
    from app.metrics import instrument_route

    with pytest.raises(ValueError):
        instrument_route(FastAPI(), "/chat")


async def test_wrapper_passes_through_non_http():
    from app.metrics import ChatRequestMetrics

    calls = []

    async def inner(scope, receive, send):
        calls.append(scope["type"])

    await ChatRequestMetrics(inner)({"type": "lifespan"}, None, None)
    assert calls == ["lifespan"]


async def test_wrapper_ignores_client_disconnect_exception():
    from starlette.requests import ClientDisconnect
    from app.metrics import ChatRequestMetrics

    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise ClientDisconnect()

    async def send(message):
        pass

    snap = Snapshot()
    with pytest.raises(ClientDisconnect):
        await ChatRequestMetrics(inner)({"type": "http"}, None, send)
    assert snap.changed() == {}


def test_timed_retrieve_splits_reranking(mocker, chain):
    class Compression:
        def __init__(self):
            self.base_retriever = types.SimpleNamespace(invoke=lambda q: list(CANDIDATES))
            self.base_compressor = types.SimpleNamespace(compress_documents=lambda docs, q: docs[:1])

    mocker.patch.object(chain, "ContextualCompressionRetriever", Compression)
    snap = Snapshot()

    assert chain._timed_retrieve(Compression(), "q") == CANDIDATES[:1]
    empty = Compression()
    empty.base_retriever = types.SimpleNamespace(invoke=lambda q: [])
    assert chain._timed_retrieve(empty, "q") == []
    assert chain._timed_retrieve(types.SimpleNamespace(invoke=lambda q: CANDIDATES), "q") == CANDIDATES

    assert snap.delta("retrieval") == 3
    assert snap.delta("rerank") == 1


def test_safe_swallows_registry_errors(mocker):
    from app import metrics

    broken = mocker.Mock()
    broken.labels.side_effect = RuntimeError("registry broken")
    metrics.observe(broken, 1.0)


def test_generation_failure_with_sources_is_error(client, mocker, chain, sources_path):
    class FailingPipeline(FakePipeline):
        def __call__(self, prompt, **kwargs):
            raise RuntimeError("infer request failed")

    mocker.patch.object(chain, "llm", FakePipelineLLM(FailingPipeline()), create=True)
    snap = Snapshot()

    response = client.post("/chat", json={"input": "How?", "stream": True})

    assert response.status_code == 200
    assert snap.delta("error") == 1
    assert snap.delta("ok") == 0
    assert snap.delta("ttft") == 0
    assert snap.delta("in_flight") == 0


def test_count_steps_without_put_leaves_streamer(chain):
    streamer = types.SimpleNamespace()
    chain._count_steps(streamer, None)
    assert not hasattr(streamer, "put")


def test_retrieval_without_rerank_is_timed(mocker, chain, config):
    mocker.patch.object(config, "_ENABLE_RERANK", False)
    mocker.patch.object(chain, "vectorstore", FakeVectorStore(CANDIDATES))
    snap = Snapshot()

    assert chain.retrieve_documents("q") == CANDIDATES
    assert snap.delta("retrieval") == 1
    assert snap.delta("rerank") == 0


class PostprocessPipeline(FakePipeline):
    """FakePipeline whose postprocess takes a while after generate() ended the streamer."""

    def __call__(self, prompt, **kwargs):
        out = super().__call__(prompt, **kwargs)
        time.sleep(0.02)
        return out


def test_stream_with_sources_records_when_streamer_ends_before_pipeline_returns(
    client, mocker, chain, sources_path
):
    mocker.patch.object(chain, "llm", FakePipelineLLM(PostprocessPipeline(tokens=["a ", "b ", "c"])), create=True)
    snap = Snapshot()

    for _ in range(3):
        assert client.post("/chat", json={"input": "How?", "stream": True}).status_code == 200
    # Generation threads record after the pipeline returns; the lock is released after that.
    assert chain._generation_lock.acquire(timeout=5)
    chain._generation_lock.release()

    assert snap.delta("ok") == 3
    assert snap.delta("ttft") == 3
    assert snap.delta("decode") == 3


def test_timed_retrieve_matches_contextual_compression_retriever(chain):
    from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
    from langchain_core.documents.compressor import BaseDocumentCompressor
    from langchain_core.retrievers import BaseRetriever

    class ListRetriever(BaseRetriever):
        docs: list = []

        def _get_relevant_documents(self, query, *, run_manager=None):
            return list(self.docs)

    class ReverseFirst(BaseDocumentCompressor):
        def compress_documents(self, documents, query, callbacks=None):
            return list(reversed(documents))[:1]

    snap = Snapshot()
    for docs in (CANDIDATES, []):
        retriever = ContextualCompressionRetriever(
            base_compressor=ReverseFirst(), base_retriever=ListRetriever(docs=docs)
        )
        assert chain._timed_retrieve(retriever, "q") == retriever.invoke("q")

    assert snap.delta("retrieval") == 2
    assert snap.delta("rerank") == 1


async def test_wrapper_treats_send_oserror_as_disconnect():
    from app.metrics import ChatRequestMetrics

    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"x", "more_body": True})

    async def send(message):
        if message["type"] == "http.response.body":
            raise OSError("client gone")

    snap = Snapshot()
    with pytest.raises(OSError):
        await ChatRequestMetrics(inner)({"type": "http"}, None, send)
    assert snap.changed() == {}


async def test_wrapper_counts_app_oserror_as_error():
    from app.metrics import ChatRequestMetrics

    async def inner(scope, receive, send):
        raise OSError("model file missing")

    snap = Snapshot()
    with pytest.raises(OSError):
        await ChatRequestMetrics(inner)({"type": "http"}, None, None)
    assert snap.changed() == {"error": 1}


async def test_wrapper_survives_broken_gauge(mocker):
    from app import metrics

    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def send(message):
        pass

    mocker.patch.object(metrics.REQUESTS_IN_FLIGHT, "labels", side_effect=RuntimeError("broken"))
    snap = Snapshot()
    await metrics.ChatRequestMetrics(inner)({"type": "http"}, None, send)
    assert snap.delta("ok") == 1


async def test_wrapper_does_not_count_not_found_or_unfinished_responses():
    from app.metrics import ChatRequestMetrics

    async def no_response(scope, receive, send):
        pass

    async def redirect(scope, receive, send):
        await send({"type": "http.response.start", "status": 404, "headers": []})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def send(message):
        pass

    snap = Snapshot()
    await ChatRequestMetrics(no_response)({"type": "http"}, None, send)
    await ChatRequestMetrics(redirect)({"type": "http"}, None, send)
    assert snap.changed() == {}


def test_record_later_survives_scheduling_failure(mocker):
    from app import metrics

    mocker.patch.object(metrics._recorder, "submit", side_effect=RuntimeError("shut down"))
    metrics.record_later(lambda: None)


def test_queue_acquired_without_start_records_nothing():
    from app.metrics import GenerationStats

    snap = Snapshot()
    GenerationStats().queue_acquired()
    assert snap.delta("queue") == 0
