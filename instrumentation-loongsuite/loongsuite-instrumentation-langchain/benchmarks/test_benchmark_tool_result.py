# Copyright The OpenTelemetry Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Benchmark LangChain tool calls with a prebuilt million-element result."""

import json

import pytest
from langchain_core.tools import tool

from opentelemetry.instrumentation.langchain import LangChainInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.util.genai import content, utils

pytest.importorskip("pytest_benchmark")


@pytest.mark.parametrize("case", ["unset", "repeated", "sequential"])
def test_large_json_tool_result(benchmark, monkeypatch, case):
    monkeypatch.setenv(
        "OTEL_SEMCONV_STABILITY_OPT_IN", "gen_ai_latest_experimental"
    )
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY"
    )
    limit = "OTEL_INSTRUMENTATION_GENAI_MESSAGE_CONTENT_MAX_LENGTH"
    if case == "unset":
        monkeypatch.delenv(limit, raising=False)
    else:
        monkeypatch.setenv(limit, "4096")
    utils.is_experimental_mode.cache_clear()
    content.get_content_length_limit.cache_clear()

    payload = json.dumps(
        list(range(1_000_000)) if case == "sequential" else [12345] * 1_000_000
    )

    @tool
    def lookup() -> str:
        """Return the prebuilt array."""
        return payload

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    instrumentor = LangChainInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    try:
        result = benchmark.pedantic(
            lookup.invoke, args=({},), rounds=7, warmup_rounds=1
        )
        assert result == payload
        attrs = exporter.get_finished_spans()[-1].attributes
        if case == "unset":
            assert attrs["gen_ai.tool.call.result"] == payload
            assert "loongsuite.tool.call.result.limit_action" not in attrs
        else:
            assert "gen_ai.tool.call.result" not in attrs
            assert (
                attrs["loongsuite.tool.call.result.limit_action"] == "omitted"
            )
    finally:
        instrumentor.uninstrument()
        provider.shutdown()
        content.get_content_length_limit.cache_clear()
        utils.is_experimental_mode.cache_clear()
