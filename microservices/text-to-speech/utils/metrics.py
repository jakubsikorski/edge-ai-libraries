# SPDX-FileCopyrightText: (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Prometheus metrics for the speech endpoints, exported on ``GET /metrics``.

Measurements are taken in the HTTP endpoints, not in ``Pipeline``, so the
startup warm-up (which calls ``Pipeline.synthesize`` directly) is never
counted. Every update is best-effort: a metrics failure is logged and never
breaks synthesis.

Labels are bounded: ``model`` and ``precision`` come from config, ``device``
is the resolved inference device (``unknown`` if resolution never finished),
and ``outcome`` is ``ok``, ``error`` or ``timeout`` on the request counter.

Multiple uvicorn workers (``TEXT_TO_SPEECH_WORKERS > 1``): set
``PROMETHEUS_MULTIPROC_DIR`` to an empty, writable directory (e.g. a tmpfs)
before the service starts; ``/metrics`` then aggregates all workers and the
in-flight gauge reports the sum over live workers (``livesum``).
"""
import logging
import math
import os
import re
import time

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    disable_created_metrics,
    generate_latest,
)

from components.tts.kokoro.kokoro_tts import matches_model_name as is_kokoro_model
from utils.config_loader import config


logger = logging.getLogger(__name__)

# No *_created series: they carry no measurement and double the payload.
disable_created_metrics()

UNKNOWN_DEVICE = "unknown"
OUTCOMES = ("ok", "error", "timeout")
_LABELS = ("model", "device", "precision")

# Request-level latency: warm CPU replies take well under a second, a cold
# iGPU compiling a new input shape takes 40-75 s, so the buckets reach 300 s.
_LATENCY_BUCKETS = (
    0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0,
    15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 180.0, 300.0,
)
# Real-time factor (generate seconds per second of audio); < 1 is faster
# than real time.
_RTF_BUCKETS = (
    0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0,
    1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 20.0, 30.0, 50.0, 100.0,
)
_QUEUE_WAIT_BUCKETS = (
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
    10.0, 20.0, 30.0, 60.0, 120.0, 300.0,
)

TIME_TO_FIRST_AUDIO = Histogram(
    "tts_time_to_first_audio_seconds",
    "Request start to the first playable audio encoded and ready to send.",
    _LABELS,
    buckets=_LATENCY_BUCKETS,
)
GENERATE = Histogram(
    "tts_generate_seconds",
    "Request start to the final encoded audio.",
    _LABELS,
    buckets=_LATENCY_BUCKETS,
)
RTF = Histogram(
    "tts_rtf",
    "Real-time factor: tts_generate_seconds divided by the synthesized audio duration.",
    _LABELS,
    buckets=_RTF_BUCKETS,
)
QUEUE_WAIT = Histogram(
    "tts_queue_wait_seconds",
    "Time spent waiting for the backend inference lock (summed over phrases).",
    _LABELS,
    buckets=_QUEUE_WAIT_BUCKETS,
)
REQUESTS = Counter(
    "tts_requests",
    "Speech requests by outcome. Caller-input rejections and client disconnects are not counted.",
    _LABELS + ("outcome",),
)
IN_FLIGHT = Gauge(
    "tts_requests_in_flight",
    "Speech requests currently being synthesized.",
    _LABELS,
    multiprocess_mode="livesum",
)


def _labels(device: str | None) -> dict:
    tts_cfg = config.models.tts
    model = str(getattr(tts_cfg, "name", "unknown"))
    return {
        "model": model,
        "device": str(device) if device else UNKNOWN_DEVICE,
        "precision": "default" if is_kokoro_model(model) else str(getattr(tts_cfg, "dtype", "unknown")),
    }


def _preinitialise() -> None:
    """Expose zero-valued series for the configured device before any traffic."""
    try:
        labels = _labels(str(config.models.tts.device).strip().upper())
        for outcome in OUTCOMES:
            REQUESTS.labels(outcome=outcome, **labels)
        IN_FLIGHT.labels(**labels)
    except Exception:
        logger.warning("Failed to pre-initialise TTS metrics", exc_info=True)


_preinitialise()


def _warn_if_unaggregated() -> None:
    try:
        workers = int(os.environ.get("TEXT_TO_SPEECH_WORKERS", "1") or 1)
    except ValueError:
        return
    if workers > 1 and not os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        logger.warning(
            "TEXT_TO_SPEECH_WORKERS=%d but PROMETHEUS_MULTIPROC_DIR is unset: "
            "/metrics reports only the worker that answers the scrape",
            workers,
        )


_warn_if_unaggregated()

_LIVE_GAUGE_FILE = re.compile(r"^gauge_live\w*_(\d+)\.db$")


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _mark_dead_workers(multiproc_dir: str) -> None:
    """Drop live-gauge files of exited workers so their in-flight is not kept."""
    from prometheus_client import multiprocess

    try:
        names = os.listdir(multiproc_dir)
    except OSError:
        logger.warning("Cannot list PROMETHEUS_MULTIPROC_DIR %s", multiproc_dir, exc_info=True)
        return
    dead = set()
    for name in names:
        match = _LIVE_GAUGE_FILE.match(name)
        if match and not _process_alive(int(match.group(1))):
            dead.add(int(match.group(1)))
    for pid in dead:
        try:
            multiprocess.mark_process_dead(pid, multiproc_dir)
        except Exception:
            logger.warning("Failed to clean up metrics of exited worker %d", pid, exc_info=True)


def render() -> tuple[bytes, str]:
    """Return the Prometheus exposition payload and its content type."""
    multiproc_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if multiproc_dir:
        from prometheus_client import multiprocess

        _mark_dead_workers(multiproc_dir)
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        return generate_latest(registry), CONTENT_TYPE_LATEST
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST


def audio_duration_seconds(audio, sampling_rate) -> float:
    """Duration from the raw samples (not the rounded ``duration`` field)."""
    try:
        rate = float(sampling_rate or 0)
        return len(audio) / rate if math.isfinite(rate) and rate > 0 else 0.0
    except Exception:
        logger.warning("Failed to compute TTS audio duration for metrics", exc_info=True)
        return 0.0


class SpeechRequestMetrics:
    """Per-request recorder. One outcome per request; never observes twice.

    ``ok()`` / ``error()`` set the outcome (first call wins); ``reject()``
    marks a caller-input rejection that is not counted. A request that ends
    without any of them (client disconnect) is counted neither ok nor error.
    ``close()`` must run in a ``finally`` and releases the in-flight gauge.
    """

    def __init__(self, device: str | None = None):
        self.start = time.perf_counter()
        self.device = device or UNKNOWN_DEVICE
        self._in_flight_labels = None
        self._first_audio_seen = False
        self._last_audio_elapsed_s = None
        self._finished = False

    def set_device(self, device: str | None) -> None:
        if device:
            self.device = device

    def begin(self) -> None:
        """Mark the request in flight (labelled with the current device)."""
        if self._in_flight_labels is not None or self._finished:
            return
        try:
            labels = _labels(self.device)
            IN_FLIGHT.labels(**labels).inc()
            self._in_flight_labels = labels
        except Exception:
            logger.warning("Failed to update TTS in-flight gauge", exc_info=True)

    def audio_ready(self) -> None:
        """Timestamp each encoded chunk, observing first-audio latency once."""
        if self._finished:
            return
        elapsed_s = time.perf_counter() - self.start
        self._last_audio_elapsed_s = elapsed_s
        if self._first_audio_seen:
            return
        self._first_audio_seen = True
        try:
            TIME_TO_FIRST_AUDIO.labels(**_labels(self.device)).observe(elapsed_s)
        except Exception:
            logger.warning("Failed to record TTS time to first audio", exc_info=True)

    @staticmethod
    def _observe(histogram, labels, value):
        try:
            histogram.labels(**labels).observe(value)
        except Exception:
            logger.warning("Failed to record TTS histogram", exc_info=True)

    def ok(self, audio_duration_s: float, queue_wait_s: float | None = None) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            generate_s = self._last_audio_elapsed_s
            if generate_s is None:
                generate_s = time.perf_counter() - self.start
            labels = _labels(self.device)
            if not self._first_audio_seen:
                # Single-chunk response: the first audio is the final audio.
                self._first_audio_seen = True
                self._observe(TIME_TO_FIRST_AUDIO, labels, generate_s)
            self._observe(GENERATE, labels, generate_s)
            if math.isfinite(audio_duration_s) and audio_duration_s > 0:
                self._observe(RTF, labels, generate_s / audio_duration_s)
            if _valid_queue_wait(queue_wait_s):
                self._observe(QUEUE_WAIT, labels, float(queue_wait_s))
            REQUESTS.labels(outcome="ok", **labels).inc()
        except Exception:
            logger.warning("Failed to record TTS request metrics", exc_info=True)

    def error(self) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            REQUESTS.labels(outcome="error", **_labels(self.device)).inc()
        except Exception:
            logger.warning("Failed to record TTS request error", exc_info=True)

    def reject(self) -> None:
        """Caller-input rejection (HTTP 400 or its in-stream equivalent): not counted."""
        self._finished = True

    def close(self) -> None:
        labels, self._in_flight_labels = self._in_flight_labels, None
        if labels is None:
            return
        try:
            IN_FLIGHT.labels(**labels).dec()
        except Exception:
            logger.warning("Failed to update TTS in-flight gauge", exc_info=True)


def queue_wait_from(result) -> float | None:
    try:
        value = result.get("queue_wait_s")
    except Exception:
        return None
    return value if _valid_queue_wait(value) else None


def _valid_queue_wait(value) -> bool:
    try:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
        )
    except (OverflowError, TypeError, ValueError):
        return False
