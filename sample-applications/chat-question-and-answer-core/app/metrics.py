# SPDX-FileCopyrightText: (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Prometheus metrics of the chat service, served on `GET /metrics`.

- Series are defined once here; labels are only `model`, `device`, `precision` and
  `outcome`, all bounded.
- `/chat` requests are counted by `ChatRequestMetrics`, a pure ASGI wrapper around the
  route: once per request, `ok` on the last byte of a successful response, `error` for a
  5xx response or a failure before or after HTTP 200. Caller rejections (4xx) and client
  disconnects are not counted. `timeout` stays 0 (the service has no request timeout).
- Model timings use a per-request `GenerationStats`, so concurrent requests never share
  timers. Recording never raises into inference.
"""

import asyncio
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

from langchain_core.callbacks import BaseCallbackHandler
from prometheus_client import Counter, Gauge, Histogram

from .config import config
from .logger import logger

OUTCOMES = ("ok", "error", "timeout")

_LABELS = ("model", "device", "precision")


def _precision() -> str:
    # Weight format the backend exports: int4 for the LLM on NPU, int8 on CPU/GPU.
    if str(config.MODEL_RUNTIME).lower() != "openvino":
        return "unknown"
    return "int4" if str(config.LLM_DEVICE).upper().startswith("NPU") else "int8"


LABEL_VALUES = {
    "model": str(config.LLM_MODEL_ID or "unknown"),
    "device": str(config.LLM_DEVICE or "unknown"),
    "precision": _precision(),
}

_SHORT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

TTFT_SECONDS = Histogram(
    "chatqna_ttft_seconds",
    "LLM call start to the first generated token (retrieval and queue wait excluded).",
    _LABELS,
    buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 60.0),
)
QUEUE_WAIT_SECONDS = Histogram(
    "chatqna_queue_wait_seconds",
    "Wait for the LLM: the generation lock (RETURN_SOURCES) and, with the LLM on NPU, the NPU lock.",
    _LABELS,
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0),
)
DECODE_TOKENS_PER_SECOND = Histogram(
    "chatqna_decode_tokens_per_second",
    "(output tokens - 1) / (last token time - first token time), for answers of 2 or more tokens.",
    _LABELS,
    buckets=(1.0, 2.0, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 75.0, 100.0, 150.0, 200.0),
)
REQUEST_SECONDS = Histogram(
    "chatqna_request_seconds",
    "Successful /chat request: received to last byte sent, including retrieval and queue wait.",
    _LABELS,
    buckets=(0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 180.0, 300.0),
)
REQUESTS_TOTAL = Counter(
    "chatqna_requests",
    "/chat requests by outcome (ok, error, timeout).",
    _LABELS + ("outcome",),
)
REQUESTS_IN_FLIGHT = Gauge(
    "chatqna_requests_in_flight",
    "/chat requests being processed.",
    _LABELS,
)
RETRIEVAL_SECONDS = Histogram(
    "chatqna_retrieval_seconds",
    "Question embedding and vector search.",
    _LABELS,
    buckets=_SHORT_BUCKETS,
)
RERANK_SECONDS = Histogram(
    "chatqna_rerank_seconds",
    "Reranking of the retrieved documents (when reranking is enabled).",
    _LABELS,
    buckets=_SHORT_BUCKETS,
)
INPUT_TOKENS = Counter(
    "chatqna_input_tokens",
    "Rendered prompt tokens of streamed answers (model tokenizer).",
    _LABELS,
)
OUTPUT_TOKENS = Counter(
    "chatqna_output_tokens",
    "Generated tokens of streamed answers (model tokenizer).",
    _LABELS,
)

def _initialize() -> bool:
    # A misconfigured Prometheus backing store must not stop application import.
    try:
        for metric in (
            TTFT_SECONDS, QUEUE_WAIT_SECONDS, DECODE_TOKENS_PER_SECOND, REQUEST_SECONDS,
            REQUESTS_IN_FLIGHT, RETRIEVAL_SECONDS, RERANK_SECONDS, INPUT_TOKENS, OUTPUT_TOKENS,
        ):
            metric.labels(**LABEL_VALUES)
        for outcome in OUTCOMES:
            REQUESTS_TOTAL.labels(**LABEL_VALUES, outcome=outcome)
    except Exception:
        logger.warning("Prometheus metrics are unavailable", exc_info=True)
        return False
    return True


AVAILABLE = _initialize()


def _safe(func, *args) -> None:
    if not AVAILABLE:
        return
    try:
        func(*args)
    except Exception:  # Metrics must never break inference.
        logger.debug("Recording a metric failed.")


def observe(histogram: Histogram, value: Optional[float]) -> None:
    """Observes `value` (seconds or rate); `None` and negative values are dropped."""

    if value is not None and math.isfinite(value) and value >= 0:
        _safe(lambda: histogram.labels(**LABEL_VALUES).observe(value))


def observe_since(histogram: Histogram, start: float) -> None:
    observe(histogram, time.perf_counter() - start)


# One worker: token recounts run off the event loop, in submission order.
_recorder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chatqna-metrics")
_recorder_slots = threading.BoundedSemaphore(64)


def record_later(func: Callable[[], None]) -> None:
    """Runs `func` (a metrics recording) on the metrics thread, without waiting for it."""

    if not AVAILABLE or not _recorder_slots.acquire(blocking=False):
        return
    try:
        future = _recorder.submit(_safe, func)
    except Exception:
        _recorder_slots.release()
        logger.debug("Scheduling a metrics recording failed.")
    else:
        future.add_done_callback(lambda _: _recorder_slots.release())


def flush(timeout: float = 5.0) -> None:
    """Waits until the recordings scheduled so far are done (used by tests)."""

    _recorder.submit(lambda: None).result(timeout=timeout)


class GenerationStats:
    """
    Timings and token counts of one generation.

    A step source with `engine=True` (the generation thread or OpenVINO GenAI) owns the
    record: once it reports, steps from LangChain callbacks are ignored.
    """

    def __init__(self) -> None:
        self.started: Optional[float] = None
        self.first: Optional[float] = None
        self.last: Optional[float] = None
        self.ttft: Optional[float] = None
        self.decode_seconds: Optional[float] = None
        self.input_tokens: Optional[int] = None
        self.output_tokens: Optional[int] = None
        self.queue_started: Optional[float] = None
        self.engine = False
        self.perf = False

    def queue_acquired(self, started: Optional[float] = None) -> None:
        """Observes the wait for the LLM, from `queue_started` (or `started`) to now."""

        start = self.queue_started if self.queue_started is not None else started
        if start is not None:
            observe_since(QUEUE_WAIT_SECONDS, start)

    def start(self, engine: bool = False) -> None:
        if engine:
            self.engine = True
        elif self.engine:
            return
        self.started = time.perf_counter()
        self.first = self.last = None

    def step(self, tokens: int = 0, engine: bool = False) -> None:
        if self.engine and not engine:
            return
        now = time.perf_counter()
        if self.first is None:
            self.first = now
        self.last = now
        if tokens:
            self.output_tokens = (self.output_tokens or 0) + tokens

    def from_perf_metrics(self, perf: Any) -> None:
        """Takes TTFT and token counts from OpenVINO GenAI `PerfMetrics` when present."""

        if perf is None:
            return
        self.perf = True
        try:
            ttft_ms = float(perf.get_ttft().mean)
            if ttft_ms > 0:
                self.ttft = ttft_ms / 1000.0
            self.output_tokens = int(perf.get_num_generated_tokens())
            self.input_tokens = int(perf.get_num_input_tokens())
        except Exception:
            logger.debug("OpenVINO GenAI perf metrics unavailable.")
        try:
            # The GenAI Python binding exposes milliseconds. Text callbacks may
            # buffer multiple tokens, so they cannot delimit the decode interval.
            times = perf.raw_metrics.m_new_token_times
            if len(times) >= 2:
                self.decode_seconds = (float(times[-1]) - float(times[0])) / 1_000.0
        except (AttributeError, TypeError, ValueError, IndexError):
            logger.debug("OpenVINO GenAI token timestamps unavailable.")

    def record(self) -> None:
        """Observes TTFT, decode rate and token totals of a completed generation."""

        try:
            self._record()
        except Exception:
            logger.debug("Recording generation metrics failed.")

    def _record(self) -> None:
        ttft = self.ttft
        if ttft is None and self.started is not None and self.first is not None:
            ttft = self.first - self.started
        if self.output_tokens != 0:
            observe(TTFT_SECONDS, ttft)

        tokens = self.output_tokens
        duration = self.decode_seconds
        if not self.perf and self.first is not None and self.last is not None:
            duration = self.last - self.first
        if tokens is not None and tokens >= 2 and duration is not None and duration > 0:
            observe(DECODE_TOKENS_PER_SECOND, (tokens - 1) / duration)
        if tokens:
            _safe(lambda: OUTPUT_TOKENS.labels(**LABEL_VALUES).inc(tokens))
        if self.input_tokens:
            _safe(lambda: INPUT_TOKENS.labels(**LABEL_VALUES).inc(self.input_tokens))


def count_tokens(tokenizer: Any, text: Optional[str]) -> Optional[int]:
    """Counts `text` with a Hugging Face tokenizer, without special tokens; None if unknown."""

    if tokenizer is None or text is None:
        return None
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        logger.debug("Token count failed.")
        return None


def count_steps(streamer, stats) -> None:
    """Count prompt IDs, then generated IDs, before the streamer buffers decoded text."""

    put = getattr(streamer, "put", None)
    if put is None:
        return
    prompt_seen = False

    def counted_put(value):
        nonlocal prompt_seen
        try:
            tokens = int(value.numel()) if hasattr(value, "numel") else int(getattr(value, "size", 1))
            if prompt_seen:
                if tokens > 0:
                    stats.step(tokens=tokens, engine=True)
            else:
                prompt_seen = True
                stats.input_tokens = tokens
        except Exception:
            logger.debug("Token step not recorded.")
        put(value)

    streamer.put = counted_put


def generation_stats(run_manager):
    """Find this request's metrics callback without depending on its concrete manager."""

    for handler in getattr(run_manager, "handlers", None) or ():
        stats = getattr(handler, "generation_stats", None)
        if stats is not None:
            return stats
    return None


class GenerationCallback(BaseCallbackHandler):
    """
    LangChain callback that times one LLM run of a chain: `on_llm_start` is the LLM call
    start, each `on_llm_new_token` a text callback. OpenVINO backends report token IDs or
    performance metrics directly into `generation_stats`, without recounting text.
    """

    run_inline = True
    raise_error = False

    def __init__(self, tokenizer: Any = None) -> None:
        self.generation_stats = GenerationStats()
        self.tokenizer = tokenizer
        self.prompt: Optional[str] = None
        self.text: Optional[str] = None

    def on_llm_start(self, serialized, prompts, **kwargs) -> None:
        self.generation_stats.start()
        self.prompt = prompts[0] if prompts else None

    def on_llm_new_token(self, token, **kwargs) -> None:
        if token:
            self.generation_stats.step()

    def on_llm_end(self, response, **kwargs) -> None:
        try:
            self.text = "".join(g.text for g in response.generations[0])
        except Exception:
            self.text = None

    def record(self) -> None:
        stats = self.generation_stats
        if not stats.engine:
            # Counted after generation, off the path to the first token.
            stats.input_tokens = count_tokens(self.tokenizer, self.prompt)
            stats.output_tokens = count_tokens(self.tokenizer, self.text)
        stats.record()


class ChatRequestMetrics:
    """
    ASGI wrapper for the `/chat` route: in-flight gauge, request outcome and duration
    (request received to the last body byte). The gauge is decremented in this wrapper,
    which the server always awaits to the end, so it cannot leak.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        state = {"status": None, "finished": None, "disconnected": False}
        disconnect_probe = None

        async def read_message():
            message = await receive()
            if message["type"] == "http.disconnect" and state["finished"] is None:
                state["disconnected"] = True
            return message

        async def tracked_receive():
            nonlocal disconnect_probe
            if disconnect_probe is not None:
                return await asyncio.shield(disconnect_probe)
            message = await read_message()
            if message["type"] == "http.request" and not message.get("more_body", False):
                # After the final request chunk, there is only a disconnect to
                # read. Share the read with SSE; JSON handlers never ask for it.
                disconnect_probe = asyncio.create_task(read_message())
            return message

        async def tracked_send(message) -> None:
            try:
                await send(message)
            except OSError:
                # ASGI 2.4 servers may raise on sends to a disconnected client.
                state["disconnected"] = True
                raise
            if message["type"] == "http.response.start":
                state["status"] = message["status"]
            elif message["type"] == "http.response.body" and not message.get("more_body", False):
                state["finished"] = time.perf_counter()

        gauge = None
        try:
            gauge = REQUESTS_IN_FLIGHT.labels(**LABEL_VALUES)
            gauge.inc()
        except Exception:
            gauge = None
            logger.debug("In-flight gauge not updated.")
        try:
            await self.app(scope, tracked_receive, tracked_send)
        except Exception as exc:
            if not (state["disconnected"] or _is_disconnect(exc)):
                _count("error")
            raise
        else:
            status = state["status"]
            if state["disconnected"] or status is None or state["finished"] is None:
                return  # Client went away before the last byte.
            if status >= 500:
                _count("error")
            elif status < 400:
                _count("ok")
                observe(REQUEST_SECONDS, state["finished"] - started)
        finally:
            if gauge is not None:
                _safe(gauge.dec)
            if disconnect_probe is not None:
                disconnect_probe.cancel()
                result, = await asyncio.gather(disconnect_probe, return_exceptions=True)
                if isinstance(result, Exception):
                    logger.debug("Chat disconnect monitoring failed", exc_info=result)


def _is_disconnect(exc: BaseException) -> bool:
    from starlette.requests import ClientDisconnect

    return isinstance(exc, ClientDisconnect)


def _count(outcome: str) -> None:
    _safe(lambda: REQUESTS_TOTAL.labels(**LABEL_VALUES, outcome=outcome).inc())


def instrument_route(app, path: str, method: str = "POST") -> None:
    """Wraps the ASGI app of the route `method path` with `ChatRequestMetrics`."""

    if not AVAILABLE:
        return
    for route in app.router.routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", ()):
            route.app = ChatRequestMetrics(route.app)
            return
    raise ValueError(f"No {method} {path} route to instrument.")
