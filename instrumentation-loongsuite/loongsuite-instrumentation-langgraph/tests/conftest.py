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

"""Test configuration for LangGraph Instrumentation."""

import os

import pytest

from opentelemetry._logs import set_logger_provider
from opentelemetry.instrumentation.langchain import LangChainInstrumentor
from opentelemetry.instrumentation.langgraph import LangGraphInstrumentor
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT,
)

try:
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
except ImportError:
    # The oldest test environment uses OpenTelemetry SDK 1.37.
    from opentelemetry.sdk._logs.export import (
        InMemoryLogExporter as InMemoryLogRecordExporter,
    )


def pytest_configure(config: pytest.Config):
    os.environ["OTEL_SEMCONV_STABILITY_OPT_IN"] = "gen_ai_latest_experimental"
    # LangGraph 1.0 deprecates create_react_agent in favor of
    # langchain.agents.create_agent, which the LangChain instrumentation
    # covers. The LangGraph instrumentation still patches
    # create_react_agent, and these tests call it on purpose.
    config.addinivalue_line(
        "filterwarnings",
        "ignore:create_react_agent has been moved:DeprecationWarning",
    )
    # langgraph-prebuilt 1.0.1, the last release that supports
    # langchain-core 0.3, warns about its own AgentStatePydantic
    # subclass when it is imported. The oldest environment installs it.
    config.addinivalue_line(
        "filterwarnings",
        "ignore:AgentStatePydantic has been moved:DeprecationWarning",
    )


@pytest.fixture(scope="function", name="span_exporter")
def fixture_span_exporter():
    exporter = InMemorySpanExporter()
    yield exporter


@pytest.fixture(scope="function", name="metric_reader")
def fixture_metric_reader():
    reader = InMemoryMetricReader()
    yield reader


@pytest.fixture(scope="function", name="log_exporter")
def fixture_log_exporter():
    exporter = InMemoryLogRecordExporter()
    yield exporter


@pytest.fixture(scope="function", name="tracer_provider")
def fixture_tracer_provider(span_exporter):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    return provider


@pytest.fixture(scope="function", name="meter_provider")
def fixture_meter_provider(metric_reader):
    provider = MeterProvider(metric_readers=[metric_reader])
    return provider


@pytest.fixture(scope="function", name="logger_provider")
def fixture_logger_provider(log_exporter):
    provider = LoggerProvider()
    provider.add_log_record_processor(SimpleLogRecordProcessor(log_exporter))
    set_logger_provider(provider)
    return provider


@pytest.fixture(scope="function")
def instrument(
    tracer_provider, meter_provider, logger_provider, span_exporter
):
    """Instrument both LangGraph and LangChain, then clean up."""
    os.environ[OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT] = (
        "SPAN_ONLY"
    )

    langgraph_instrumentor = LangGraphInstrumentor()
    langgraph_instrumentor.instrument()

    langchain_instrumentor = LangChainInstrumentor()
    langchain_instrumentor.instrument(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
        logger_provider=logger_provider,
    )

    yield langgraph_instrumentor

    langchain_instrumentor.uninstrument()
    langgraph_instrumentor.uninstrument()
    span_exporter.clear()
    os.environ.pop(OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, None)
