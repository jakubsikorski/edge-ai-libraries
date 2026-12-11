# SPDX-FileCopyrightText: (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Prometheus metrics on GET /metrics (utils/metrics.py)."""
import asyncio
import importlib
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack, contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from starlette.requests import ClientDisconnect

import main
from api import openai_endpoints
from components.asr_component import ASRComponent
from utils import app_paths, metrics

SERIES = (
    "audio_analyzer_inference_seconds",
    "audio_analyzer_audio_duration_seconds",
    "audio_analyzer_queue_wait_seconds",
    "audio_analyzer_requests_total",
    "audio_analyzer_requests_in_flight",
)
HISTOGRAMS = SERIES[:3]
ALLOWED_LABELS = {"model", "device", "precision", "outcome", "le"}

# Two chunks of one recording, as a backend reports them.
CHUNK_TIMINGS = (
    {"inference_s": 0.5, "queue_wait_s": 0.1, "audio_duration_s": 2.0},
    {"inference_s": 0.25, "queue_wait_s": 0.2, "audio_duration_s": 3.0},
)


def _labels(device="CPU"):
    return metrics.default_labels(device)


def _value(name, labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def _snapshot(labels):
    snap = {}
    for hist in HISTOGRAMS:
        snap[f"{hist}_count"] = _value(f"{hist}_count", labels)
        snap[f"{hist}_sum"] = _value(f"{hist}_sum", labels)
    for outcome in metrics.OUTCOMES:
        snap[outcome] = _value("audio_analyzer_requests_total", {**labels, "outcome": outcome})
    snap["in_flight"] = _value("audio_analyzer_requests_in_flight", labels)
    return snap


def _delta(before, after):
    return {key: round(after[key] - before[key], 6) for key in before}


def _zero_delta(**changes):
    delta = {f"{hist}_{part}": 0.0 for hist in HISTOGRAMS for part in ("count", "sum")}
    delta.update({outcome: 0.0 for outcome in metrics.OUTCOMES})
    delta["in_flight"] = 0.0
    delta.update(changes)
    return delta


class FakePipeline:
    """Stands in for Pipeline; feeds request_stats like ASRComponent does."""

    POOL_FINAL = "final"
    POOL_PREVIEW = "preview"
    chunk_timings = CHUNK_TIMINGS
    fail_after_chunks = None
    text = "hello world"
    instances: list = []

    def __init__(self, *args, request_stats=None, **kwargs):
        del args
        self.kwargs = kwargs
        self.request_stats = request_stats
        self.session_id = "sess-metrics-secret"
        self.asr_model_name = "whisper-base"
        FakePipeline.instances.append(self)

    def _chunks(self):
        for index, timings in enumerate(self.chunk_timings):
            if self.fail_after_chunks is not None and index >= self.fail_after_chunks:
                raise RuntimeError("inference failed")
            if self.request_stats is not None:
                self.request_stats.add_chunk(dict(timings), 99.0, 0.0, 1.0)
            yield index

    def transcribe(self, request, language=None):
        del request, language
        for _ in self._chunks():
            pass
        return {"task": "transcribe", "language": "en", "duration": 123.0, "text": self.text, "segments": []}

    def stream_transcribe(self, request, language=None):
        del request, language
        for index in self._chunks():
            yield {"event": "transcription.chunk", "chunk_index": index, "text": f"part {index}", "segments": []}
        yield {
            "event": "transcription.completed",
            "text": self.text,
            "language": "en",
            "duration": 123.0,
            "segments": [],
        }


@contextmanager
def _service(pipeline_cls=FakePipeline, raise_server_exceptions=True):
    """TestClient with model startup and the upload patched out."""
    FakePipeline.instances = []
    with tempfile.TemporaryDirectory() as tmpdir:
        saved = os.path.join(tmpdir, "clip-secret-name.wav")
        with open(saved, "wb") as handle:
            handle.write(b"fake-audio")
        with (
            patch("main.ensure_model"),
            patch("main.preload_models"),
            patch("main.provision_at_startup"),
            patch("api.openai_endpoints.save_audio_file", return_value=("clip-secret-name.wav", saved)),
            patch("api.openai_endpoints.resolve_asr_device", side_effect=lambda p, m, d: str(d).upper()),
            patch("api.openai_endpoints.Pipeline", pipeline_cls),
        ):
            with TestClient(main.app, raise_server_exceptions=raise_server_exceptions) as client:
                yield client


def _post(client, **data):
    return client.post(
        "/v1/audio/transcriptions",
        data=data,
        files={"file": ("clip-secret-name.wav", b"fake-audio", "audio/wav")},
    )


class MetricsEndpointTests(unittest.TestCase):
    def test_metrics_endpoint_lists_every_series(self):
        with _service() as client:
            response = client.get("/metrics")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/plain"))
        body = response.text
        type_lines = [line for line in body.splitlines() if line.startswith("# TYPE audio_analyzer_")]
        exported = {line.split()[2] for line in type_lines}
        self.assertEqual(
            exported,
            {
                "audio_analyzer_inference_seconds",
                "audio_analyzer_audio_duration_seconds",
                "audio_analyzer_queue_wait_seconds",
                "audio_analyzer_requests_in_flight",
            }
            | ({"audio_analyzer_requests_total"} & exported or {"audio_analyzer_requests"}),
        )
        self.assertIn("audio_analyzer_requests_total{", body)
        self.assertNotIn("_created", body)

    def test_outcomes_are_preinitialised_at_zero(self):
        labels = _labels()
        for outcome in metrics.OUTCOMES:
            self.assertIsNotNone(
                REGISTRY.get_sample_value("audio_analyzer_requests_total", {**labels, "outcome": outcome}),
                outcome,
            )
        self.assertIsNotNone(REGISTRY.get_sample_value("audio_analyzer_requests_in_flight", labels))

    def test_metrics_route_is_not_under_vss_prefix(self):
        with _service() as client:
            self.assertEqual(client.get("/api/v1/metrics").status_code, 404)


class TranscriptionMetricsTests(unittest.TestCase):
    def setUp(self):
        FakePipeline.chunk_timings = CHUNK_TIMINGS
        FakePipeline.fail_after_chunks = None
        FakePipeline.text = "hello world"
        self.labels = _labels()
        self.before = _snapshot(self.labels)

    def _delta(self):
        return _delta(self.before, _snapshot(self.labels))

    def _ok_delta(self):
        return _zero_delta(
            audio_analyzer_inference_seconds_count=1.0,
            audio_analyzer_inference_seconds_sum=0.75,
            audio_analyzer_audio_duration_seconds_count=1.0,
            audio_analyzer_audio_duration_seconds_sum=5.0,
            audio_analyzer_queue_wait_seconds_count=1.0,
            audio_analyzer_queue_wait_seconds_sum=0.3,
            ok=1.0,
        )

    def test_non_stream_ok_observes_once_with_chunks_summed(self):
        with _service() as client:
            response = _post(client)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self._delta(), self._ok_delta())
        # Audio duration comes from the decoded chunks, not result["duration"].
        self.assertNotEqual(self._delta()["audio_analyzer_audio_duration_seconds_sum"], 123.0)
        self.assertIsInstance(FakePipeline.instances[0].request_stats, metrics.RequestStats)

    def test_every_response_format_counts_ok(self):
        with _service() as client:
            for response_format in ("json", "text", "srt", "vtt", "verbose_json"):
                self.assertEqual(_post(client, response_format=response_format).status_code, 200)

        delta = self._delta()
        self.assertEqual(delta["ok"], 5.0)
        self.assertEqual(delta["audio_analyzer_inference_seconds_count"], 5.0)
        self.assertEqual(delta["in_flight"], 0.0)

    def test_stream_ok_counts_once_and_observes(self):
        with _service() as client:
            response = _post(client, stream="true")

        self.assertEqual(response.status_code, 200)
        self.assertIn("data: [DONE]", response.text)
        self.assertEqual(self._delta(), self._ok_delta())

    def test_empty_transcript_counts_ok(self):
        FakePipeline.text = ""
        with _service() as client:
            self.assertEqual(_post(client).status_code, 200)
            self.assertEqual(_post(client, stream="true").status_code, 200)

        delta = self._delta()
        self.assertEqual(delta["ok"], 2.0)
        self.assertEqual(delta["error"], 0.0)

    def test_inference_failure_counts_error_without_samples(self):
        FakePipeline.fail_after_chunks = 1
        with _service(raise_server_exceptions=False) as client:
            response = _post(client)

        self.assertEqual(response.status_code, 500)
        self.assertEqual(self._delta(), _zero_delta(error=1.0))

    def test_pipeline_construction_failure_counts_error(self):
        class BrokenPipeline(FakePipeline):
            def __init__(self, *args, **kwargs):
                raise RuntimeError("model load failed")

        with _service(pipeline_cls=BrokenPipeline, raise_server_exceptions=False) as client:
            self.assertEqual(_post(client).status_code, 500)
            self.assertEqual(_post(client, stream="true").status_code, 500)

        self.assertEqual(self._delta(), _zero_delta(error=2.0))

    def test_non_stream_gauge_includes_pipeline_initialisation(self):
        labels = self.labels
        initial = self.before["in_flight"]

        class CheckedPipeline(FakePipeline):
            def __init__(self, *args, **kwargs):
                assert _value("audio_analyzer_requests_in_flight", labels) == initial + 1
                super().__init__(*args, **kwargs)

        with _service(pipeline_cls=CheckedPipeline) as client:
            self.assertEqual(_post(client).status_code, 200)

        self.assertEqual(self._delta(), self._ok_delta())

    def test_stream_failure_after_200_counts_error(self):
        FakePipeline.fail_after_chunks = 1
        with _service(raise_server_exceptions=False) as client:
            response = _post(client, stream="true")

        # Headers were already sent: the client sees a 200 with a cut-off stream.
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("[DONE]", response.text)

        self.assertEqual(self._delta(), _zero_delta(error=1.0))

    def test_caller_rejections_are_not_counted(self):
        rejected = (
            {"model": "not-a-model"},
            {"response_format": "xml"},
            {"temperature": "5"},
            {"stream": "true", "response_format": "srt"},
            {"session_id": "../escape"},
        )
        with _service() as client:
            for data in rejected:
                with self.subTest(data=data):
                    self.assertEqual(_post(client, **data).status_code, 400)
            self.assertEqual(client.post("/v1/audio/transcriptions", data={}).status_code, 422)

        self.assertEqual(self._delta(), _zero_delta())

    def test_upload_rejection_is_not_counted(self):
        from fastapi import HTTPException

        with (
            _service() as client,
            patch(
                "api.openai_endpoints.save_audio_file", side_effect=HTTPException(status_code=400, detail="bad upload")
            ),
        ):
            self.assertEqual(_post(client).status_code, 400)

        self.assertEqual(self._delta(), _zero_delta())

    def test_metric_failure_never_breaks_transcription(self):
        with (
            _service() as client,
            patch.object(metrics.REQUESTS_TOTAL, "labels", side_effect=RuntimeError("registry broken")),
            patch.object(metrics.REQUESTS_IN_FLIGHT, "labels", side_effect=RuntimeError("registry broken")),
        ):
            self.assertEqual(_post(client).status_code, 200)
            self.assertEqual(_post(client, stream="true").status_code, 200)

    def test_audio_histogram_failure_leaves_the_pair_unchanged(self):
        update = metrics._updated_histogram

        def fail_audio(bounds, value, current):
            if bounds == metrics.AUDIO_BUCKETS:
                raise RuntimeError("audio histogram unavailable")
            return update(bounds, value, current)

        with (
            _service() as client,
            patch.object(metrics, "_updated_histogram", side_effect=fail_audio),
        ):
            self.assertEqual(_post(client).status_code, 200)

        self.assertEqual(self._delta(), _zero_delta(
            ok=1.0, audio_analyzer_queue_wait_seconds_count=1.0,
            audio_analyzer_queue_wait_seconds_sum=0.3,
        ))

    def test_device_label_is_resolved_device_uppercased(self):
        gpu_labels = _labels("GPU")
        before = _value("audio_analyzer_requests_total", {**gpu_labels, "outcome": "ok"})
        with _service() as client:
            self.assertEqual(_post(client, device="gpu").status_code, 200)

        self.assertEqual(gpu_labels["device"], "GPU")
        self.assertEqual(_value("audio_analyzer_requests_total", {**gpu_labels, "outcome": "ok"}) - before, 1.0)
        self.assertEqual(self._delta()["ok"], 0.0)

    def test_labels_are_bounded(self):
        with _service() as client:
            _post(client, session_id="session-secret-123", speaker_scope_id="scope-secret")
            body = client.get("/metrics").text

        for family in REGISTRY.collect():
            if not family.name.startswith("audio_analyzer_"):
                continue
            for sample in family.samples:
                self.assertLessEqual(set(sample.labels), ALLOWED_LABELS, sample)
                if "outcome" in sample.labels:
                    self.assertIn(sample.labels["outcome"], metrics.OUTCOMES)
        for secret in ("secret", "sess-metrics", "clip-"):
            self.assertNotIn(secret, body)


class StreamLifecycleTests(unittest.TestCase):
    """The SSE generator owns the gauge and the outcome."""

    def setUp(self):
        FakePipeline.chunk_timings = CHUNK_TIMINGS
        FakePipeline.fail_after_chunks = None
        self.labels = _labels()
        self.before = _snapshot(self.labels)

    def _generator(self):
        tracker = metrics.TranscriptionMetrics(self.labels)
        pipeline = FakePipeline(request_stats=tracker.stats)
        return openai_endpoints._sse_transcription_events(pipeline, "/tmp/clip.wav", "en", tracker)

    def test_unstarted_stream_does_not_touch_the_gauge(self):
        generator = self._generator()
        self.assertEqual(_delta(self.before, _snapshot(self.labels)), _zero_delta())
        generator.close()
        del generator
        self.assertEqual(_delta(self.before, _snapshot(self.labels)), _zero_delta())

    def test_client_disconnect_counts_nothing_and_releases_the_gauge(self):
        async def disconnect(response, spec):
            sent = asyncio.Event()

            async def receive():
                await sent.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                if message["type"] == "http.response.body":
                    self.assertEqual(_delta(self.before, _snapshot(self.labels))["in_flight"], 1.0)
                    sent.set()
                    if spec == "2.4":
                        raise OSError("client went away")
                    await asyncio.Event().wait()

            await asyncio.wait_for(
                response({"type": "http", "asgi": {"spec_version": spec}}, receive, send), 3,
            )

        for spec in ("2.3", "2.4"):
            with self.subTest(spec=spec):
                response = openai_endpoints._ClosingStreamingResponse(self._generator())
                if spec == "2.4":
                    with self.assertRaises(ClientDisconnect):
                        asyncio.run(disconnect(response, spec))
                else:
                    asyncio.run(disconnect(response, spec))
                # Check while the response still owns the underlying generator.
                self.assertEqual(_delta(self.before, _snapshot(self.labels)), _zero_delta())

    def test_finish_is_idempotent(self):
        tracker = metrics.TranscriptionMetrics(self.labels)
        tracker.start()
        tracker.start()
        tracker.finish(metrics.OUTCOME_OK)
        tracker.finish(metrics.OUTCOME_ERROR)

        delta = _delta(self.before, _snapshot(self.labels))
        self.assertEqual(delta["in_flight"], 0.0)
        self.assertEqual(delta["ok"], 1.0)
        self.assertEqual(delta["error"], 0.0)
        # No chunk was transcribed: an ok request with nothing measured adds no sample.
        self.assertEqual(delta["audio_analyzer_inference_seconds_count"], 0.0)

    def test_concurrent_requests_keep_their_own_timings(self):
        trackers = [metrics.TranscriptionMetrics(self.labels) for _ in range(8)]

        def run(index, tracker):
            tracker.start()
            tracker.stats.add_chunk({"inference_s": index + 1.0, "audio_duration_s": 1.0}, 0.0)
            time.sleep(0.01)
            tracker.finish(metrics.OUTCOME_OK)

        threads = [threading.Thread(target=run, args=(i, t)) for i, t in enumerate(trackers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        delta = _delta(self.before, _snapshot(self.labels))
        self.assertEqual(delta["ok"], 8.0)
        self.assertEqual(delta["in_flight"], 0.0)
        self.assertEqual(delta["audio_analyzer_inference_seconds_sum"], sum(range(1, 9)))
        self.assertEqual(delta["audio_analyzer_queue_wait_seconds_count"], 0.0)

    def test_failed_gauge_increment_is_not_decremented(self):
        tracker = metrics.TranscriptionMetrics(self.labels)
        gauge = metrics.REQUESTS_IN_FLIGHT.labels(**self.labels)
        with patch.object(gauge, "inc", side_effect=RuntimeError("metric unavailable")):
            tracker.start()
        tracker.finish(metrics.OUTCOME_OK)

        self.assertEqual(_delta(self.before, _snapshot(self.labels)), _zero_delta(ok=1.0))

    def test_missing_chunk_timings_do_not_publish_partial_recording(self):
        for missing in ("inference_s", "audio_duration_s"):
            with self.subTest(missing=missing):
                tracker = metrics.TranscriptionMetrics(self.labels)
                tracker.start()
                tracker.stats.add_chunk(CHUNK_TIMINGS[0], 0.0)
                incomplete = dict(CHUNK_TIMINGS[1])
                incomplete[missing] = None
                tracker.stats.add_chunk(incomplete, None)
                tracker.finish(metrics.OUTCOME_OK)

        self.assertEqual(_delta(self.before, _snapshot(self.labels)), _zero_delta(ok=2.0))

    def test_partial_queue_wait_is_not_published(self):
        tracker = metrics.TranscriptionMetrics(self.labels)
        tracker.start()
        tracker.stats.add_chunk(CHUNK_TIMINGS[0], 0.0)
        tracker.stats.add_chunk({"inference_s": 0.25, "audio_duration_s": 3.0}, 0.0)
        tracker.finish(metrics.OUTCOME_OK)

        delta = _delta(self.before, _snapshot(self.labels))
        self.assertEqual(delta["audio_analyzer_inference_seconds_count"], 1.0)
        self.assertEqual(delta["audio_analyzer_audio_duration_seconds_sum"], 5.0)
        self.assertEqual(delta["audio_analyzer_queue_wait_seconds_count"], 0.0)

    def test_invalid_chunk_bounds_do_not_publish_partial_recording(self):
        tracker = metrics.TranscriptionMetrics(self.labels)
        tracker.start()
        tracker.stats.add_chunk(CHUNK_TIMINGS[0], 0.0)
        tracker.stats.add_chunk({}, 0.25, "invalid", 5.0)
        tracker.finish(metrics.OUTCOME_OK)

        self.assertEqual(_delta(self.before, _snapshot(self.labels)), _zero_delta(ok=1.0))


class FakeBackend:
    """ASR backend double. ``timings`` None mimics whispercpp/funasr."""

    timings = None
    includes_segments = True
    calls = 0

    def __init__(self, model_name, device, revision):
        del model_name, device, revision

    def transcribe(self, audio_path, temperature=0.0, language=None):
        del audio_path, temperature, language
        segments = [{"start": 0.0, "end": 1.0, "text": "hello"}] if self.includes_segments else []
        result = {"text": "hello", "segments": segments, "language": "en"}
        if FakeBackend.timings is not None:
            result["timings"] = dict(FakeBackend.timings[FakeBackend.calls % len(FakeBackend.timings)])
        FakeBackend.calls += 1
        return result

    def clean_text(self, text):
        return text


@contextmanager
def _fake_backend(timings, *, includes_segments=True):
    FakeBackend.timings = timings
    FakeBackend.calls = 0
    key = ("fake-metrics-backend", timings is None)
    with tempfile.TemporaryDirectory() as tmpdir, ExitStack() as stack:
        stack.enter_context(patch.object(app_paths, "STORAGE_ROOT", tmpdir))
        stack.enter_context(patch.object(FakeBackend, "includes_segments", includes_segments))
        stack.enter_context(
            patch.object(ASRComponent, "_resolve_backend", staticmethod(lambda p, m, d: (FakeBackend, key, "CPU")))
        )
        try:
            yield tmpdir
        finally:
            ASRComponent._models.pop(("final", key), None)


def _chunks(*bounds):
    return [
        {"chunk_path": f"/tmp/chunk-{i}.wav", "start_time": start, "end_time": end, "passthrough": True}
        for i, (start, end) in enumerate(bounds)
    ]


class ASRComponentStatsTests(unittest.TestCase):
    def test_backend_timings_are_summed_and_removed_from_output(self):
        stats = metrics.RequestStats()
        with _fake_backend(CHUNK_TIMINGS):
            component = ASRComponent("sess", provider="openvino", model_name="whisper-base", request_stats=stats)
            outputs = list(component.process(iter(_chunks((0.0, 2.0), (2.0, 5.0))), language="en"))

        self.assertEqual(len(outputs), 2)
        self.assertTrue(all("timings" not in output for output in outputs))
        self.assertEqual(stats.chunks, 2)
        self.assertAlmostEqual(stats.inference_s, 0.75)
        self.assertAlmostEqual(stats.queue_wait_s, 0.3)
        self.assertAlmostEqual(stats.audio_duration_s, 5.0)
        self.assertTrue(stats.has_queue_wait)

    def test_backend_without_timings_falls_back_to_wall_time_and_chunk_length(self):
        stats = metrics.RequestStats()
        with _fake_backend(None):
            component = ASRComponent("sess", provider="whispercpp", model_name="whisper-base", request_stats=stats)
            list(component.process(iter(_chunks((0.0, 1.5), (1.5, 4.0))), language="en"))

        self.assertEqual(stats.chunks, 2)
        self.assertAlmostEqual(stats.audio_duration_s, 4.0)
        self.assertGreaterEqual(stats.inference_s, 0.0)
        self.assertLess(stats.inference_s, 1.0)
        self.assertFalse(stats.has_queue_wait)

    def test_component_without_stats_records_nothing(self):
        before = _snapshot(_labels())
        with _fake_backend(CHUNK_TIMINGS):
            component = ASRComponent("sess", provider="openvino", model_name="whisper-base")
            outputs = list(component.process(iter(_chunks((0.0, 2.0))), language="en"))

        self.assertEqual(outputs[0]["text"].strip(), "hello")
        self.assertEqual(_delta(before, _snapshot(_labels())), _zero_delta())

    def test_full_chain_endpoint_to_backend(self):
        """Endpoint -> real Pipeline -> real ASRComponent -> backend timings."""
        labels = _labels()
        before = _snapshot(labels)
        with (
            _fake_backend(CHUNK_TIMINGS) as tmpdir,
            patch("pipeline.resolve_asr_device", side_effect=lambda p, m, d: str(d).upper()),
            patch("pipeline.chunk_by_silence", side_effect=lambda *a, **k: iter(_chunks((0.0, 2.0), (2.0, 5.0)))),
        ):
            saved = os.path.join(tmpdir, "clip.wav")
            with open(saved, "wb") as handle:
                handle.write(b"fake-audio")
            with (
                patch("main.ensure_model"),
                patch("main.preload_models"),
                patch("main.provision_at_startup"),
                patch("api.openai_endpoints.save_audio_file", return_value=("clip.wav", saved)),
                patch("api.openai_endpoints.resolve_asr_device", side_effect=lambda p, m, d: str(d).upper()),
            ):
                with TestClient(main.app) as client:
                    self.assertEqual(_post(client).status_code, 200)
                    stream = _post(client, stream="true")
                    self.assertEqual(stream.status_code, 200)
                    # Not counted: VSS routes and the custom NDJSON stream.
                    with patch("api.custom_endpoints.save_audio_file", return_value=("clip.wav", saved)):
                        custom = client.post(
                            "/v1/audio/transcriptions/stream", files={"file": ("clip.wav", b"fake-audio", "audio/wav")}
                        )
                        self.assertEqual(custom.status_code, 200, custom.text)
                        for path in ("/transcriptions", "/api/v1/transcriptions"):
                            vss = client.post(path, files={"file": ("clip.wav", b"fake-audio", "audio/wav")})
                            self.assertEqual(vss.status_code, 200, vss.text)

        delta = _delta(before, _snapshot(labels))
        self.assertEqual(FakeBackend.calls, 10)  # 5 requests x 2 chunks reached the backend
        self.assertEqual(
            delta,
            _zero_delta(
                audio_analyzer_inference_seconds_count=2.0,
                audio_analyzer_inference_seconds_sum=1.5,
                audio_analyzer_audio_duration_seconds_count=2.0,
                audio_analyzer_audio_duration_seconds_sum=10.0,
                audio_analyzer_queue_wait_seconds_count=2.0,
                audio_analyzer_queue_wait_seconds_sum=0.6,
                ok=2.0,
            ),
        )

    def test_inference_only_backends_export_rtfx_inputs_without_queue_wait(self):
        from utils.config_loader import config

        for provider, model, dtype in (
            ("whispercpp", "whisper-tiny", "q5_1"),
            ("funasr", "paraformer-en", "default"),
        ):
            labels = {"model": model, "device": "CPU", "precision": dtype}
            asr = config.models.asr
            with (
                self.subTest(provider=provider),
                patch.object(asr, "provider", provider),
                patch.object(asr, "name", model),
                patch.object(asr, "weight_format", "q5_1"),
                _fake_backend(({"inference_s": 0.5},), includes_segments=provider != "funasr") as tmpdir,
                patch("pipeline.resolve_asr_device", return_value="CPU"),
                patch("pipeline.chunk_by_silence", side_effect=lambda *a, **k: iter(_chunks((0.0, 2.0)))),
                patch("main.ensure_model"),
                patch("main.preload_models"),
                patch("main.provision_at_startup"),
                patch("api.openai_endpoints.resolve_asr_device", return_value="CPU"),
            ):
                saved = os.path.join(tmpdir, "clip.wav")
                with open(saved, "wb") as handle:
                    handle.write(b"fake-audio")
                with (
                    patch("api.openai_endpoints.save_audio_file", return_value=("clip.wav", saved)),
                    TestClient(main.app) as client,
                ):
                    before = _snapshot(labels)
                    for stream in ("false", "true"):
                        response = _post(client, stream=stream)
                        self.assertEqual(response.status_code, 200, response.text)
                        self.assertNotIn("timings", response.text)
                        if stream == "false":
                            self.assertEqual(response.json()["text"], "hello")
                        else:
                            self.assertIn('"type": "transcript.text.done", "text": "hello"', response.text)
                    self.assertEqual(
                        _delta(before, _snapshot(labels)),
                        _zero_delta(
                            ok=2.0,
                            audio_analyzer_inference_seconds_count=2.0,
                            audio_analyzer_inference_seconds_sum=1.0,
                            audio_analyzer_audio_duration_seconds_count=2.0,
                            audio_analyzer_audio_duration_seconds_sum=4.0,
                        ),
                    )

    def test_warmup_is_not_recorded(self):
        from utils import preload_models

        before = _snapshot(_labels())
        with _fake_backend(CHUNK_TIMINGS):
            preload_models.preload_models()

        self.assertEqual(FakeBackend.calls, 1)
        self.assertEqual(_delta(before, _snapshot(_labels())), _zero_delta())


class OpenVINOGenAIBackendTimingTests(unittest.TestCase):
    def test_reports_generate_time_lock_wait_and_decoded_duration(self):
        class FakeWhisperPipeline:
            def __init__(self, model_path, device):
                del model_path, device

            def generate(self, audio, **kwargs):
                del audio, kwargs
                time.sleep(0.05)
                return SimpleNamespace(texts=[" hello"], chunks=None)

        fake_ov_genai = ModuleType("openvino_genai")
        fake_ov_genai.WhisperPipeline = FakeWhisperPipeline
        two_and_a_half_seconds = ([0.0] * 40000, 16000)

        with patch.dict(sys.modules, {"openvino_genai": fake_ov_genai}):
            sys.modules.pop("components.asr.openvino_genai.whisper", None)
            backend = importlib.import_module("components.asr.openvino_genai.whisper")
            with (
                patch.object(backend, "get_asr_model_path", return_value="/tmp/models"),
                patch.object(backend.Whisper, "_load_wav_mono_16k", return_value=two_and_a_half_seconds),
            ):
                asr = backend.Whisper(model_name="whisper-base", device="CPU")
                holder = threading.Thread(
                    target=lambda: (
                        backend._TRANSCRIBE_LOCK.acquire(),
                        time.sleep(0.2),
                        backend._TRANSCRIBE_LOCK.release(),
                    )
                )
                holder.start()
                time.sleep(0.02)
                result = asr.transcribe("/tmp/audio.wav")
                holder.join()
            sys.modules.pop("components.asr.openvino_genai.whisper", None)

        timings = result["timings"]
        self.assertAlmostEqual(timings["audio_duration_s"], 2.5)
        self.assertGreaterEqual(timings["inference_s"], 0.04)
        self.assertLess(timings["inference_s"], 0.2)
        self.assertGreaterEqual(timings["queue_wait_s"], 0.1)
        self.assertEqual(result["text"], " hello")


if __name__ == "__main__":
    unittest.main()
