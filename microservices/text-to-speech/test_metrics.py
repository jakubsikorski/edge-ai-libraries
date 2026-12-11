# SPDX-FileCopyrightText: (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Prometheus metrics on the speech endpoints and ``/metrics``."""
import asyncio
import base64
import os
import select
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import anyio
import numpy as np
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from prometheus_client.parser import text_string_to_metric_families
from starlette.requests import ClientDisconnect

import main
from api import streaming_endpoints
from components.tts.base import TTSServiceConfig
from components.tts.kokoro.kokoro_tts import KokoroTTSService
from dto.speech_dto import SpeechRequest
from utils import metrics

SERVICE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_RATE = 16000


def _labels(device="CPU"):
    return metrics._labels(device)


def _value(name, device="CPU", **extra):
    value = REGISTRY.get_sample_value(name, {**_labels(device), **extra})
    return 0.0 if value is None else value


class _Snapshot:
    """Reads every series once so tests can assert deltas."""

    SERIES = (
        ("ttfa_count", "tts_time_to_first_audio_seconds_count", {}),
        ("ttfa_sum", "tts_time_to_first_audio_seconds_sum", {}),
        ("generate_count", "tts_generate_seconds_count", {}),
        ("generate_sum", "tts_generate_seconds_sum", {}),
        ("rtf_count", "tts_rtf_count", {}),
        ("rtf_sum", "tts_rtf_sum", {}),
        ("queue_count", "tts_queue_wait_seconds_count", {}),
        ("queue_sum", "tts_queue_wait_seconds_sum", {}),
        ("ok", "tts_requests_total", {"outcome": "ok"}),
        ("error", "tts_requests_total", {"outcome": "error"}),
        ("timeout", "tts_requests_total", {"outcome": "timeout"}),
        ("in_flight", "tts_requests_in_flight", {}),
    )

    def __init__(self, device="CPU"):
        self.device = device
        self.values = self._read()

    def _read(self):
        return {key: _value(name, self.device, **extra) for key, name, extra in self.SERIES}

    def delta(self):
        now = self._read()
        return {key: now[key] - self.values[key] for key in now}


def _result(seconds=1.0, queue_wait_s=None, sampling_rate=SAMPLE_RATE):
    return {
        "audio": [0.0] * int(seconds * sampling_rate),
        "sampling_rate": sampling_rate,
        "duration": round(seconds, 3),
        "model": "test-model",
        "variant": "default",
        "speaker": "af_heart",
        "language": "English",
        "instructions": None,
        "session_id": "test-session",
        "output_path": None,
        "queue_wait_s": queue_wait_s,
    }


def _chunk(index, seconds=0.5, queue_wait_s=None):
    return {**_result(seconds, queue_wait_s), "index": index}


class _Patched:
    """Starts the app with model download, preload and warm-up patched out."""

    def __init__(self, test, device="CPU", resolve_error=None):
        self.device = device
        self.resolve_error = resolve_error
        self._stack = ExitStack()

    def __enter__(self):
        stack = self._stack
        resolve = {"side_effect": self.resolve_error} if self.resolve_error else {"return_value": self.device}
        stack.enter_context(patch("main.ensure_model"))
        stack.enter_context(patch("main.preload_models"))
        warmup = stack.enter_context(patch("main.Pipeline"))
        warmup.return_value.synthesize.return_value = _result(1.0)
        stack.enter_context(patch("api.openai_endpoints.resolve_tts_device", **resolve))
        stack.enter_context(patch("api.streaming_endpoints.resolve_tts_device", **resolve))
        self.speech = stack.enter_context(patch("api.openai_endpoints.Pipeline"))
        self.stream = stack.enter_context(patch("api.streaming_endpoints.Pipeline"))
        self.client = stack.enter_context(TestClient(main.app, raise_server_exceptions=False))
        return self

    def __exit__(self, *exc_info):
        return self._stack.__exit__(*exc_info)


class SpeechEndpointMetricsTests(unittest.TestCase):
    def test_kokoro_stream_reports_phrase_audio_across_runtime_selectors(self):
        sample_rate = 24000
        audio = np.zeros(sample_rate // 2, dtype=np.float32)
        synthesizer = SimpleNamespace(
            create=lambda *args, **kwargs: (audio, sample_rate),
            get_voices=lambda: ["af_heart"],
        )
        tts_cfg = metrics.config.models.tts
        for runtime in ("openvino", "pytorch", "kokoro"):
            with (
                self.subTest(runtime=runtime),
                patch.object(tts_cfg, "name", "kokoro"),
                patch.object(tts_cfg, "runtime", runtime),
                patch.object(tts_cfg, "dtype", "int8"),
                patch.object(tts_cfg, "device", "CPU"),
                patch.object(KokoroTTSService, "_models", {}),
                patch.object(KokoroTTSService, "_load_model", return_value=synthesizer),
                patch("main.ensure_model"),
                patch("main.preload_models"),
                TestClient(main.app) as client,
            ):
                before = _Snapshot()
                response = client.post("/v1/audio/speech/stream", json={"input": "Hello. Goodbye."})
                exposition = client.get("/metrics").text
                delta = before.delta()

            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.text.count("audio_base64"), 2)
            self.assertIn('device="CPU",model="kokoro",precision="default"', exposition)
            self.assertNotIn('model="kokoro",precision="int8"', exposition)
            self.assertEqual(delta["ok"], 1)
            self.assertEqual(delta["queue_count"], 1)
            self.assertEqual(delta["rtf_count"], 1)
            self.assertAlmostEqual(delta["rtf_sum"], delta["generate_sum"])  # two 0.5 s phrases
            self.assertEqual(delta["in_flight"], 0)

    def test_wav_success_records_every_series_once(self):
        with _Patched(self) as app:
            app.speech.return_value.synthesize.return_value = _result(2.0, queue_wait_s=0.25)
            before = _Snapshot()
            response = app.client.post("/v1/audio/speech", json={"input": "hello"})
        self.assertEqual(response.status_code, 200)
        delta = before.delta()
        self.assertEqual(delta["ok"], 1)
        self.assertEqual(delta["error"], 0)
        self.assertEqual(delta["timeout"], 0)
        self.assertEqual(delta["ttfa_count"], 1)
        self.assertEqual(delta["generate_count"], 1)
        self.assertEqual(delta["rtf_count"], 1)
        self.assertEqual(delta["queue_count"], 1)
        self.assertAlmostEqual(delta["queue_sum"], 0.25)
        self.assertGreater(delta["generate_sum"], 0)
        # One chunk: the first audio is the final audio.
        self.assertAlmostEqual(delta["ttfa_sum"], delta["generate_sum"])
        # RTF uses the 2 s of raw samples.
        self.assertAlmostEqual(delta["rtf_sum"], delta["generate_sum"] / 2.0)
        self.assertEqual(delta["in_flight"], 0)

    def test_json_success_times_base64_encoding(self):
        with _Patched(self) as app:
            app.speech.return_value.synthesize.return_value = _result(1.0)
            before = _Snapshot()
            def _slow_b64encode(data):
                time.sleep(0.05)
                return base64.b64encode(data)

            with patch("api.openai_endpoints.base64", SimpleNamespace(b64encode=_slow_b64encode)):
                response = app.client.post("/v1/audio/speech", json={"input": "hello", "response_format": "json"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("audio_base64", response.json())
        self.assertNotIn("queue_wait_s", response.json())
        delta = before.delta()
        self.assertEqual(delta["ok"], 1)
        self.assertGreaterEqual(delta["generate_sum"], 0.05)
        self.assertEqual(delta["queue_count"], 0)  # backend reported no lock wait

    def test_rtf_uses_raw_samples_not_rounded_duration(self):
        with _Patched(self) as app:
            result = _result(1.0)
            result["audio"] = [0.0] * 8  # 0.5 ms; rounded "duration" would be 0.001
            result["duration"] = 0.001
            app.speech.return_value.synthesize.return_value = result
            before = _Snapshot()
            app.client.post("/v1/audio/speech", json={"input": "hello"})
        delta = before.delta()
        self.assertAlmostEqual(delta["rtf_sum"], delta["generate_sum"] / (8 / SAMPLE_RATE), places=3)

    def test_zero_duration_audio_skips_rtf(self):
        with _Patched(self) as app:
            app.speech.return_value.synthesize.return_value = {**_result(1.0), "audio": []}
            before = _Snapshot()
            response = app.client.post("/v1/audio/speech", json={"input": "hello"})
        self.assertEqual(response.status_code, 200)
        delta = before.delta()
        self.assertEqual(delta["ok"], 1)
        self.assertEqual(delta["generate_count"], 1)
        self.assertEqual(delta["rtf_count"], 0)

    def test_value_error_is_not_counted(self):
        with _Patched(self) as app:
            app.speech.return_value.synthesize.side_effect = ValueError("bad voice")
            before = _Snapshot()
            response = app.client.post("/v1/audio/speech", json={"input": "hello"})
        self.assertEqual(response.status_code, 400)
        self.assertTrue(all(v == 0 for v in before.delta().values()), before.delta())

    def test_request_validation_422_is_not_counted(self):
        with _Patched(self) as app:
            before = _Snapshot()
            unknown = _Snapshot(device=metrics.UNKNOWN_DEVICE)
            response = app.client.post("/v1/audio/speech", json={"input": "hello", "response_format": "mp3"})
        self.assertEqual(response.status_code, 422)
        self.assertTrue(all(v == 0 for v in before.delta().values()))
        self.assertTrue(all(v == 0 for v in unknown.delta().values()))

    def test_runtime_and_unexpected_errors_count_error_without_samples(self):
        for exc, status in ((RuntimeError("boom"), 503), (KeyError("boom"), 500)):
            with self.subTest(status=status), _Patched(self) as app:
                app.speech.return_value.synthesize.side_effect = exc
                before = _Snapshot()
                response = app.client.post("/v1/audio/speech", json={"input": "hello"})
                self.assertEqual(response.status_code, status)
                delta = before.delta()
                self.assertEqual(delta["error"], 1)
                self.assertEqual(delta["ok"], 0)
                for key in ("ttfa_count", "generate_count", "rtf_count", "queue_count", "in_flight"):
                    self.assertEqual(delta[key], 0, key)

    def test_encoding_failure_counts_error(self):
        with _Patched(self) as app:
            app.speech.return_value.synthesize.return_value = {**_result(1.0), "audio": "not audio"}
            before = _Snapshot()
            response = app.client.post("/v1/audio/speech", json={"input": "hello"})
        self.assertEqual(response.status_code, 500)
        delta = before.delta()
        self.assertEqual(delta["error"], 1)
        self.assertEqual(delta["ok"], 0)
        self.assertEqual(delta["generate_count"], 0)
        self.assertEqual(delta["in_flight"], 0)

    def test_in_flight_is_raised_during_synthesis(self):
        seen = []

        def _synthesize(**_kwargs):
            seen.append(_value("tts_requests_in_flight"))
            return _result(1.0)

        with _Patched(self) as app:
            app.speech.return_value.synthesize.side_effect = _synthesize
            baseline = _value("tts_requests_in_flight")
            app.client.post("/v1/audio/speech", json={"input": "hello"})
        self.assertEqual(seen, [baseline + 1])
        self.assertEqual(_value("tts_requests_in_flight"), baseline)

    def test_device_label_is_the_resolved_device(self):
        with _Patched(self, device="GPU") as app:
            app.speech.return_value.synthesize.return_value = _result(1.0)
            before = _Snapshot(device="GPU")
            app.client.post("/v1/audio/speech", json={"input": "hello", "device": "GPU"})
        self.assertEqual(before.delta()["ok"], 1)

    def test_metrics_failure_never_breaks_synthesis(self):
        with _Patched(self) as app, patch.object(metrics, "GENERATE") as broken:
            broken.labels.side_effect = RuntimeError("registry broken")
            app.speech.return_value.synthesize.return_value = _result(1.0)
            before = _Snapshot()
            response = app.client.post("/v1/audio/speech", json={"input": "hello"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "audio/wav")
        self.assertEqual(before.delta()["ok"], 1)
        self.assertEqual(before.delta()["rtf_count"], 1)


class StreamEndpointMetricsTests(unittest.TestCase):
    def test_stream_success_records_ttfa_at_first_chunk(self):
        def _chunks(**_kwargs):
            yield _chunk(0, 0.5, queue_wait_s=0.1)
            time.sleep(0.05)
            yield _chunk(1, 1.5, queue_wait_s=0.2)

        with _Patched(self) as app:
            app.stream.return_value.synthesize_stream.side_effect = _chunks
            before = _Snapshot()
            response = app.client.post("/v1/audio/speech/stream", json={"input": "hello"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.text.rstrip().endswith("data: [DONE]"))
        delta = before.delta()
        self.assertEqual(delta["ok"], 1)
        self.assertEqual(delta["error"], 0)
        self.assertEqual(delta["ttfa_count"], 1)
        self.assertEqual(delta["generate_count"], 1)
        self.assertGreaterEqual(delta["generate_sum"] - delta["ttfa_sum"], 0.05)
        self.assertAlmostEqual(delta["rtf_sum"], delta["generate_sum"] / 2.0)
        self.assertEqual(delta["queue_count"], 1)
        self.assertAlmostEqual(delta["queue_sum"], 0.3)
        self.assertEqual(delta["in_flight"], 0)

    def test_stream_failure_after_200_counts_error(self):
        def _chunks(**_kwargs):
            yield _chunk(0)
            raise RuntimeError("device lost")

        with _Patched(self) as app:
            app.stream.return_value.synthesize_stream.side_effect = _chunks
            before = _Snapshot()
            response = app.client.post("/v1/audio/speech/stream", json={"input": "hello"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("Speech synthesis failed", response.text)
        delta = before.delta()
        self.assertEqual(delta["error"], 1)
        self.assertEqual(delta["ok"], 0)
        self.assertEqual(delta["ttfa_count"], 1)  # audio was sent before the failure
        self.assertEqual(delta["generate_count"], 0)
        self.assertEqual(delta["rtf_count"], 0)
        self.assertEqual(delta["in_flight"], 0)

    def test_stream_encoding_failure_counts_error(self):
        for error in (ValueError("invalid WAV data"), IndexError("invalid sample shape")):
            with self.subTest(error=error), _Patched(self) as app:
                app.stream.return_value.synthesize_stream.return_value = [_chunk(0)]
                before = _Snapshot()
                with patch("api.streaming_endpoints._wav_bytes", side_effect=error):
                    response = app.client.post("/v1/audio/speech/stream", json={"input": "hello"})
                self.assertEqual(response.status_code, 200)
                self.assertIn("Speech synthesis failed", response.text)
                delta = before.delta()
                self.assertEqual(delta["error"], 1)
                self.assertEqual(delta["ok"], 0)
                self.assertEqual(delta["ttfa_count"], 0)
                self.assertEqual(delta["in_flight"], 0)

    def test_stream_input_rejections_are_not_counted(self):
        cases = {
            "pre-stream 400": dict(resolve_error=ValueError("bad device")),
            "in-stream ValueError before audio": dict(stream=ValueError("bad voice")),
            "no pronounceable text": dict(chunks=[]),
        }
        for name, case in cases.items():
            with self.subTest(name), _Patched(self, resolve_error=case.get("resolve_error")) as app:
                if "stream" in case:
                    app.stream.return_value.synthesize_stream.side_effect = case["stream"]
                if "chunks" in case:
                    app.stream.return_value.synthesize_stream.return_value = case["chunks"]
                before = _Snapshot()
                unknown = _Snapshot(device=metrics.UNKNOWN_DEVICE)
                response = app.client.post("/v1/audio/speech/stream", json={"input": "hello"})
                self.assertEqual(response.status_code, 400 if "resolve_error" in case else 200)
                self.assertTrue(all(v == 0 for v in before.delta().values()), before.delta())
                self.assertTrue(all(v == 0 for v in unknown.delta().values()))

    def test_value_error_after_audio_counts_error(self):
        def _chunks(**_kwargs):
            yield _chunk(0)
            raise ValueError("late")

        with _Patched(self) as app:
            app.stream.return_value.synthesize_stream.side_effect = _chunks
            before = _Snapshot()
            app.client.post("/v1/audio/speech/stream", json={"input": "hello"})
        self.assertEqual(before.delta()["error"], 1)

    def _direct_stream(self, chunks):
        """Call the endpoint directly and return the raw SSE generator."""
        patches = [
            patch("api.streaming_endpoints.resolve_tts_device", return_value="CPU"),
            patch("api.streaming_endpoints.Pipeline"),
            patch("api.streaming_endpoints._ClosingStreamingResponse", side_effect=lambda content, **_kw: content),
        ]
        mocks = [p.start() for p in patches]
        for p in patches:
            self.addCleanup(p.stop)
        mocks[1].return_value.synthesize_stream.return_value = iter(chunks)
        return streaming_endpoints.stream_speech(SpeechRequest(input="hello"))

    def test_client_disconnect_counts_neither_and_releases_gauge(self):
        before = _Snapshot()
        events = self._direct_stream([_chunk(0), _chunk(1)])
        first = next(events)
        self.assertIn("audio_base64", first)
        self.assertEqual(before.delta()["in_flight"], 1)
        self.assertEqual(before.delta()["ttfa_count"], 1)
        events.close()  # GeneratorExit at the yield, as on client disconnect
        delta = before.delta()
        self.assertEqual(delta["in_flight"], 0)
        self.assertEqual(delta["ok"], 0)
        self.assertEqual(delta["error"], 0)
        self.assertEqual(delta["generate_count"], 0)

    def test_unstarted_stream_does_not_touch_gauge(self):
        before = _Snapshot()
        events = self._direct_stream([_chunk(0)])
        self.assertEqual(before.delta()["in_flight"], 0)
        events.close()
        del events
        self.assertTrue(all(v == 0 for v in before.delta().values()))

    def test_single_chunk_timing_stops_when_audio_is_encoded(self):
        clock = SimpleNamespace(now=0.0)
        with patch.object(metrics, "time", SimpleNamespace(perf_counter=lambda: clock.now)):
            before = _Snapshot()
            events = self._direct_stream([_chunk(0, seconds=2.0)])
            clock.now = 1.0
            next(events)
            clock.now = 10.0  # Sending the final audio is not generation.
            list(events)
        delta = before.delta()
        self.assertAlmostEqual(delta["ttfa_sum"], 1.0)
        self.assertAlmostEqual(delta["generate_sum"], 1.0)
        self.assertAlmostEqual(delta["rtf_sum"], 0.5)

    def test_asgi_disconnect_closes_retained_response(self):
        async def _run(spec_version, failure):
            body_started = anyio.Event()

            async def receive():
                await body_started.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                if message["type"] == "http.response.body" and message.get("body"):
                    body_started.set()
                    if spec_version == "2.4":
                        raise OSError("client disconnected")
                    await anyio.sleep_forever()

            with patch("api.streaming_endpoints.resolve_tts_device", return_value="CPU"), \
                    patch("api.streaming_endpoints.Pipeline") as pipeline:
                pipeline.return_value.synthesize_stream.return_value = iter([_chunk(0), _chunk(1)])
                if failure:
                    pipeline.return_value.synthesize_stream.side_effect = RuntimeError("device lost")
                response = streaming_endpoints.stream_speech(SpeechRequest(input="hello"))
                before = _Snapshot()
                try:
                    await response({"type": "http", "asgi": {"spec_version": spec_version}}, receive, send)
                except ClientDisconnect:
                    pass
                # Keep the response alive: cleanup must not depend on garbage collection.
                delta = before.delta()
                try:
                    self.assertEqual(delta["in_flight"], 0)
                    self.assertEqual(delta["ok"], 0)
                    self.assertEqual(delta["error"], int(failure))
                    self.assertEqual(delta["generate_count"], 0)
                finally:
                    await response.body_iterator.aclose()

        for spec_version in ("2.0", "2.4"):
            for failure in (False, True):
                with self.subTest(spec_version=spec_version, failure=failure):
                    anyio.run(_run, spec_version, failure)

    def test_task_cancel_during_synthesis_waits_for_worker_cleanup(self):
        started = threading.Event()
        release = threading.Event()

        def _chunks(**_kwargs):
            started.set()
            if not release.wait(5):
                raise RuntimeError("test worker was not released")
            yield _chunk(0)

        async def _run():
            async def receive():
                await anyio.sleep_forever()

            async def send(message):
                pass

            with patch("api.streaming_endpoints.resolve_tts_device", return_value="CPU"), \
                    patch("api.streaming_endpoints.Pipeline") as pipeline:
                pipeline.return_value.synthesize_stream.side_effect = _chunks
                response = streaming_endpoints.stream_speech(SpeechRequest(input="hello"))
                before = _Snapshot()
                task = asyncio.create_task(
                    response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
                )
                try:
                    self.assertTrue(await anyio.to_thread.run_sync(started.wait, 5))
                    self.assertEqual(before.delta()["in_flight"], 1)
                    task.cancel()
                    asyncio.get_running_loop().call_later(0.05, release.set)
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    delta = before.delta()
                    self.assertEqual(delta["in_flight"], 0)
                    self.assertEqual(delta["ok"], 0)
                    self.assertEqual(delta["error"], 0)
                    self.assertEqual(delta["generate_count"], 0)
                finally:
                    release.set()
                    await response.body_iterator.aclose()

        anyio.run(_run)

    def test_disconnect_sending_done_is_not_a_success(self):
        async def _run():
            async def receive():
                await anyio.sleep_forever()

            async def send(message):
                if message.get("body") == b"data: [DONE]\n\n":
                    raise OSError("client disconnected")

            with patch("api.streaming_endpoints.resolve_tts_device", return_value="CPU"), \
                    patch("api.streaming_endpoints.Pipeline") as pipeline:
                pipeline.return_value.synthesize_stream.return_value = iter([_chunk(0)])
                response = streaming_endpoints.stream_speech(SpeechRequest(input="hello"))
                before = _Snapshot()
                with self.assertRaises(ClientDisconnect):
                    await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
                delta = before.delta()
                self.assertEqual(delta["in_flight"], 0)
                self.assertEqual(delta["ok"], 0)
                self.assertEqual(delta["error"], 0)
                self.assertEqual(delta["generate_count"], 0)
                self.assertEqual(delta["ttfa_count"], 1)

        anyio.run(_run)


class RequestRecorderTests(unittest.TestCase):
    def test_overlapping_requests_keep_their_own_timers_and_gauges(self):
        clock = SimpleNamespace(now=0.0)
        before = _Snapshot()
        with patch.object(metrics, "time", SimpleNamespace(perf_counter=lambda: clock.now)):
            first = metrics.SpeechRequestMetrics("CPU")
            first.begin()
            clock.now = 2.0
            second = metrics.SpeechRequestMetrics("CPU")
            second.begin()
            self.assertEqual(before.delta()["in_flight"], 2)
            clock.now = 3.0
            second.ok(0.5)
            second.close()
            self.assertEqual(before.delta()["in_flight"], 1)
            clock.now = 4.0
            first.ok(2.0)
            first.close()
            first.ok(2.0)
            first.error()
            first.close()
        delta = before.delta()
        self.assertEqual(delta["ok"], 2)
        self.assertEqual(delta["error"], 0)
        self.assertEqual(delta["generate_count"], 2)
        self.assertAlmostEqual(delta["generate_sum"], 5.0)
        self.assertAlmostEqual(delta["rtf_sum"], 4.0)
        self.assertEqual(delta["in_flight"], 0)

    def test_nonfinite_or_invalid_backend_stats_do_not_poison_histograms(self):
        for invalid in (float("nan"), float("inf"), -1.0, True, 10 ** 400):
            with self.subTest(queue_wait_s=invalid):
                self.assertIsNone(metrics.queue_wait_from({"queue_wait_s": invalid}))
                before = _Snapshot()
                request = metrics.SpeechRequestMetrics("CPU")
                request.ok(float("inf"), invalid)
                self.assertEqual(before.delta()["rtf_count"], 0)
                self.assertEqual(before.delta()["queue_count"], 0)


class WarmupAndExportTests(unittest.TestCase):
    def test_warmup_is_not_counted(self):
        async def _run_lifespan():
            with patch("main.ensure_model"), patch("main.preload_models"), patch("main.Pipeline") as warmup, \
                    patch.object(main.config, "warmup", SimpleNamespace(sentences=["One.", "Two."]), create=True):
                warmup.return_value.synthesize.return_value = _result(1.0, queue_wait_s=0.5)
                async with main.lifespan(main.app):
                    pass
                self.assertEqual(warmup.return_value.synthesize.call_count, 2)

        before = _Snapshot()
        asyncio.run(_run_lifespan())
        self.assertTrue(all(v == 0 for v in before.delta().values()))

    def test_metrics_endpoint_exposes_contract_names(self):
        with _Patched(self) as app:
            app.speech.return_value.synthesize.return_value = _result(1.0)
            app.client.post("/v1/audio/speech", json={"input": "hello"})
            response = app.client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/plain"))
        body = response.text
        for name in (
            "tts_time_to_first_audio_seconds_bucket",
            "tts_generate_seconds_bucket",
            "tts_rtf_bucket",
            "tts_queue_wait_seconds",
            "tts_requests_total",
            "tts_requests_in_flight",
        ):
            self.assertIn(name, body)
        self.assertIn('le="120.0"', body)
        for outcome in metrics.OUTCOMES:
            self.assertIn(f'outcome="{outcome}"', body)
        # Only the bounded label set is used.
        for line in body.splitlines():
            if line.startswith("tts_") and "{" in line:
                keys = {kv.split("=")[0] for kv in line[line.index("{") + 1:line.index("}")].split(",")}
                self.assertTrue(keys <= {"model", "device", "precision", "outcome", "le"}, line)

    def test_timeout_is_preinitialised_at_zero(self):
        configured = str(main.config.models.tts.device).strip().upper()
        self.assertEqual(
            REGISTRY.get_sample_value("tts_requests_total", {**_labels(configured), "outcome": "timeout"}),
            0.0,
        )

    def test_multiprocess_collector_aggregates_workers(self):
        script = textwrap.dedent(
            """
            import sys
            from utils import metrics
            r = metrics.SpeechRequestMetrics("CPU")
            r.begin()
            r.ok(1.0, 0.0)
            r.close()
            if sys.argv[1] == "hold":
                r2 = metrics.SpeechRequestMetrics("CPU")
                r2.begin()
                sys.stdout.write(metrics.render()[0].decode())
            """
        )
        with tempfile.TemporaryDirectory() as multiproc_dir:
            env = {**os.environ, "PROMETHEUS_MULTIPROC_DIR": multiproc_dir}
            for mode in ("done", "hold"):
                proc = subprocess.run(
                    [sys.executable, "-c", script, mode],
                    cwd=SERVICE_DIR, env=env, capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
        samples = {
            (sample.name, tuple(sorted(sample.labels.items()))): sample.value
            for family in text_string_to_metric_families(proc.stdout)
            for sample in family.samples
        }
        labels = tuple(sorted(metrics._labels("CPU").items()))
        ok_labels = tuple(sorted({**dict(labels), "outcome": "ok"}.items()))
        timeout_labels = tuple(sorted({**dict(labels), "outcome": "timeout"}.items()))
        self.assertEqual(samples[("tts_requests_total", ok_labels)], 2.0)
        self.assertEqual(samples[("tts_requests_total", timeout_labels)], 0.0)
        self.assertEqual(samples[("tts_generate_seconds_count", labels)], 2.0)
        self.assertIn(("tts_generate_seconds_bucket", tuple(sorted({**dict(labels), "le": "120.0"}.items()))), samples)
        # livesum: the first process finished its request (0), the second
        # still holds one (1).
        self.assertEqual(samples[("tts_requests_in_flight", labels)], 1.0)


class MultiprocessDeadWorkerTests(unittest.TestCase):
    def _run(self, multiproc_dir, script):
        proc = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(script)],
            cwd=SERVICE_DIR, env={**os.environ, "PROMETHEUS_MULTIPROC_DIR": multiproc_dir},
            capture_output=True, text=True, timeout=120,
        )
        return proc

    def test_live_workers_sum_in_flight(self):
        worker_script = textwrap.dedent("""
            import sys
            from utils import metrics
            request = metrics.SpeechRequestMetrics("CPU")
            request.begin()
            print("ready", flush=True)
            sys.stdin.read(1)
            request.close()
        """)
        with tempfile.TemporaryDirectory() as multiproc_dir, ExitStack() as stack:
            for _ in range(2):
                worker = subprocess.Popen(
                    [sys.executable, "-c", worker_script],
                    cwd=SERVICE_DIR, env={**os.environ, "PROMETHEUS_MULTIPROC_DIR": multiproc_dir},
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )

                def _close_worker(worker=worker):
                    try:
                        worker.communicate(input="x", timeout=30)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.communicate(timeout=30)

                stack.callback(_close_worker)
                ready, _, _ = select.select([worker.stdout], [], [], 30)
                self.assertTrue(ready, "worker did not initialise metrics")
                self.assertEqual(worker.stdout.readline().strip(), "ready")

            scrape = self._run(multiproc_dir, """
                import sys
                from utils import metrics
                sys.stdout.write(metrics.render()[0].decode())
            """)
            self.assertEqual(scrape.returncode, 0, scrape.stderr)
            values = [
                sample.value
                for family in text_string_to_metric_families(scrape.stdout)
                for sample in family.samples
                if sample.name == "tts_requests_in_flight" and sample.labels == metrics._labels("CPU")
            ]
            self.assertEqual(values, [2.0])

    def test_dead_worker_in_flight_is_dropped(self):
        with tempfile.TemporaryDirectory() as multiproc_dir:
            crashed = self._run(multiproc_dir, """
                import os
                from utils import metrics
                metrics.SpeechRequestMetrics("CPU").begin()
                os._exit(1)
            """)
            self.assertEqual(crashed.returncode, 1, crashed.stderr)
            self.assertTrue(any(n.startswith("gauge_livesum_") for n in os.listdir(multiproc_dir)))
            scrape = self._run(multiproc_dir, """
                import sys
                from utils import metrics
                sys.stdout.write(metrics.render()[0].decode())
            """)
            self.assertEqual(scrape.returncode, 0, scrape.stderr)
        labels = metrics._labels("CPU")
        values = [
            sample.value
            for family in text_string_to_metric_families(scrape.stdout)
            for sample in family.samples
            if sample.name == "tts_requests_in_flight" and sample.labels == labels
        ]
        self.assertEqual(values, [0.0])

    def test_no_created_series(self):
        with _Patched(self) as app:
            body = app.client.get("/metrics").text
        self.assertNotIn("_created", body)

    def test_warns_when_workers_are_not_aggregated(self):
        with patch.dict(os.environ, {"TEXT_TO_SPEECH_WORKERS": "2"}), \
                patch.dict(os.environ, {}, clear=False) as env:
            env.pop("PROMETHEUS_MULTIPROC_DIR", None)
            with self.assertLogs("utils.metrics", level="WARNING"):
                metrics._warn_if_unaggregated()
        with patch.dict(os.environ, {"TEXT_TO_SPEECH_WORKERS": "1"}), self.assertNoLogs("utils.metrics", level="WARNING"):
            metrics._warn_if_unaggregated()


class SpeechT5QueueWaitTests(unittest.TestCase):
    def test_speecht5_reports_wait_at_inference_lock(self):
        from components.tts.openvino import speecht5

        service = object.__new__(speecht5.OpenVinoSpeechT5Service)
        service.config = TTSServiceConfig(
            session_id="s", model_name="microsoft/speecht5_tts", runtime="openvino", device="CPU",
            dtype="fp32", model_variant="default", default_speaker="Ryan", default_language="English",
        )
        service.model = SimpleNamespace(generate=lambda text, emb: SimpleNamespace(speeches=[[0.0] * 160]))
        service._inference_lock = threading.Lock()
        service.sample_rate = SAMPLE_RATE

        with patch.object(service, "_speaker_embedding_tensor", return_value=None), \
                patch.object(speecht5, "_speech_tensor_to_numpy", side_effect=lambda t: t):
            uncontended = service.synthesize("hello")
            service._inference_lock.acquire()
            releaser = threading.Timer(0.2, service._inference_lock.release)
            releaser.start()
            contended = service.synthesize("hello")
            releaser.join()

        self.assertGreaterEqual(uncontended["queue_wait_s"], 0.0)
        self.assertLess(uncontended["queue_wait_s"], 0.1)
        self.assertGreaterEqual(contended["queue_wait_s"], 0.15)
        self.assertEqual(contended["duration"], 0.01)


if __name__ == "__main__":
    unittest.main()
