# SPDX-FileCopyrightText: (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-generation token instrumentation for LangChain's Hugging Face stream."""

import threading

from langchain_huggingface import HuggingFacePipeline as BaseHuggingFacePipeline

from . import metrics


class _MeasuredPipeline:
    def __init__(self, pipeline, stats):
        self.pipeline = pipeline
        self.stats = stats
        self.cancel = threading.Event()
        self.errors = []

    def __getattr__(self, name):
        return getattr(self.pipeline, name)

    def __call__(self, *, streamer, stopping_criteria, **kwargs):
        from transformers import StoppingCriteria, StoppingCriteriaList

        cancel = self.cancel

        class Cancelled(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return cancel.is_set()

        # generate() ends its streamer before pipeline postprocessing can fail.
        end = streamer.end
        streamer.end = lambda: None
        metrics.count_steps(streamer, self.stats)
        try:
            if cancel.is_set():
                return
            self.stats.start(engine=True)
            self.pipeline(
                streamer=streamer,
                stopping_criteria=StoppingCriteriaList([*stopping_criteria, Cancelled()]),
                **kwargs,
            )
        except Exception as exc:
            self.errors.append(exc)
        finally:
            end()


class HuggingFacePipeline(BaseHuggingFacePipeline):
    """Keep upstream text streaming, but measure actual IDs before detokenization."""

    def _stream(self, prompt, stop=None, run_manager=None, **kwargs):
        stats = metrics.generation_stats(run_manager)
        if stats is None:
            yield from super()._stream(prompt, stop=stop, run_manager=run_manager, **kwargs)
            return

        pipeline = _MeasuredPipeline(self.pipeline, stats)
        # Never replace the shared pipeline: concurrent requests have distinct streamers,
        # statistics, errors and cancellation signals.
        local = self.model_copy(update={"pipeline": pipeline})
        try:
            yield from BaseHuggingFacePipeline._stream(
                local, prompt, stop=stop, run_manager=run_manager, **kwargs
            )
            if pipeline.errors:
                raise pipeline.errors[0]
        finally:
            pipeline.cancel.set()
