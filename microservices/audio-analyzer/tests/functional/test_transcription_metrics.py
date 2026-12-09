# SPDX-FileCopyrightText: (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""
Tier 1 — Prometheus metrics on GET /metrics.

Exercises the counting rules of POST /v1/audio/transcriptions (non-stream and
SSE) with the pipeline replaced by a fake that reports chunk timings. No model
weights, GPU or network needed.

Run:
    pytest tests/functional/test_transcription_metrics.py -m tier1 -v
"""
import os
import tempfile
import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

import main
from utils import metrics

CHUNKS = (
    {"inference_s": 1.0, "queue_wait_s": 0.5, "audio_duration_s": 4.0},
    {"inference_s": 2.0, "queue_wait_s": 0.0, "audio_duration_s": 6.0},
)


def _value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


class _Pipeline:
    POOL_FINAL = "final"
    fail = False

    def __init__(self, *args, request_stats=None, **kwargs):
        del args, kwargs
        self.request_stats = request_stats
        self.session_id = "sess"
        self.asr_model_name = "whisper-base"

    def _run(self):
        for timings in CHUNKS:
            if _Pipeline.fail:
                raise RuntimeError("inference failed")
            if self.request_stats is not None:
                self.request_stats.add_chunk(dict(timings), 0.0)

    def transcribe(self, request, language=None):
        del request, language
        self._run()
        return {"text": "", "segments": []}

    def stream_transcribe(self, request, language=None):
        del request, language
        self._run()
        yield {"event": "transcription.completed", "text": ""}


@contextmanager
def _client():
    with tempfile.TemporaryDirectory() as tmpdir:
        saved = os.path.join(tmpdir, "clip.wav")
        with open(saved, "wb") as handle:
            handle.write(b"fake-audio")
        with (
            patch("main.ensure_model"),
            patch("main.preload_models"),
            patch("main.provision_at_startup"),
            patch("api.openai_endpoints.save_audio_file", return_value=("clip.wav", saved)),
            patch("api.openai_endpoints.resolve_asr_device", return_value="CPU"),
            patch("api.openai_endpoints.Pipeline", _Pipeline),
        ):
            with TestClient(main.app, raise_server_exceptions=False) as client:
                yield client


def _post(client, **data):
    return client.post("/v1/audio/transcriptions", data=data, files={"file": ("clip.wav", b"fake-audio", "audio/wav")})


@pytest.mark.tier1
class MetricsTests(unittest.TestCase):
    def setUp(self):
        _Pipeline.fail = False
        self.labels = metrics.default_labels("CPU")

    def _count(self, outcome):
        return _value("audio_analyzer_requests_total", **self.labels, outcome=outcome)

    def test_metrics_endpoint_exports_contract_series(self):
        with _client() as client:
            body = client.get("/metrics").text

        for name in (
            "audio_analyzer_inference_seconds",
            "audio_analyzer_audio_duration_seconds",
            "audio_analyzer_queue_wait_seconds",
            "audio_analyzer_requests_total",
            "audio_analyzer_requests_in_flight",
        ):
            self.assertIn(name, body)
        for outcome in metrics.OUTCOMES:
            self.assertIn(f'outcome="{outcome}"', body)

    def test_ok_requests_observe_summed_chunks_once(self):
        ok = self._count("ok")
        inference = _value("audio_analyzer_inference_seconds_sum", **self.labels)
        audio = _value("audio_analyzer_audio_duration_seconds_sum", **self.labels)
        queue = _value("audio_analyzer_queue_wait_seconds_count", **self.labels)
        with _client() as client:
            self.assertEqual(_post(client).status_code, 200)
            self.assertEqual(_post(client, stream="true").status_code, 200)

        self.assertEqual(self._count("ok") - ok, 2.0)
        self.assertAlmostEqual(_value("audio_analyzer_inference_seconds_sum", **self.labels) - inference, 6.0)
        self.assertAlmostEqual(_value("audio_analyzer_audio_duration_seconds_sum", **self.labels) - audio, 20.0)
        self.assertEqual(_value("audio_analyzer_queue_wait_seconds_count", **self.labels) - queue, 2.0)
        self.assertEqual(_value("audio_analyzer_requests_in_flight", **self.labels), 0.0)

    def test_failures_are_errors_without_samples(self):
        _Pipeline.fail = True
        error = self._count("error")
        observed = _value("audio_analyzer_inference_seconds_count", **self.labels)
        with _client() as client:
            self.assertEqual(_post(client).status_code, 500)
            _post(client, stream="true")

        self.assertEqual(self._count("error") - error, 2.0)
        self.assertEqual(_value("audio_analyzer_inference_seconds_count", **self.labels), observed)
        self.assertEqual(_value("audio_analyzer_requests_in_flight", **self.labels), 0.0)

    def test_rejections_are_not_counted(self):
        totals = [self._count(outcome) for outcome in metrics.OUTCOMES]
        with _client() as client:
            self.assertEqual(_post(client, temperature="9").status_code, 400)
            self.assertEqual(_post(client, stream="true", response_format="vtt").status_code, 400)

        self.assertEqual([self._count(outcome) for outcome in metrics.OUTCOMES], totals)

    def test_warmup_is_not_counted(self):
        from utils import preload_models

        component = MagicMock()
        component.asr.transcribe.return_value = {"text": "", "segments": [], "timings": dict(CHUNKS[0])}
        totals = [self._count(outcome) for outcome in metrics.OUTCOMES]
        observed = _value("audio_analyzer_inference_seconds_count", **self.labels)
        with patch.object(preload_models, "ASRComponent", return_value=component):
            preload_models.preload_models()

        component.asr.transcribe.assert_called_once()
        self.assertEqual([self._count(outcome) for outcome in metrics.OUTCOMES], totals)
        self.assertEqual(_value("audio_analyzer_inference_seconds_count", **self.labels), observed)
