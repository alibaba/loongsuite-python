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

"""Measure model span capture with prebuilt inputs."""

from typing import Any

import pytest

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.util.genai import content, utils
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.types import InputMessage, LLMInvocation, Text

pytest.importorskip("pytest_benchmark")


@pytest.mark.parametrize("limit", ["", "4096"])
@pytest.mark.parametrize(
    "turns,chars", [(1, 4096), (1, 131072), (1, 1048576), (5000, 16)]
)
def test_model_messages(
    benchmark: Any,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    turns: int,
    chars: int,
    limit: str,
) -> None:
    monkeypatch.setenv(
        "OTEL_SEMCONV_STABILITY_OPT_IN", "gen_ai_latest_experimental"
    )
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY"
    )
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_MESSAGE_CONTENT_MAX_LENGTH", limit
    )
    for setting in (
        utils.is_experimental_mode,
        content.get_content_length_limit,
    ):
        setting.cache_clear()
        request.addfinalizer(setting.cache_clear)

    provider = TracerProvider(shutdown_on_exit=False)
    request.addfinalizer(provider.shutdown)
    handler = TelemetryHandler(tracer_provider=provider)
    invocation = LLMInvocation(
        input_messages=[
            InputMessage("user", [Text("x" * chars)]) for _ in range(turns)
        ]
    )

    def record() -> None:
        handler.start_llm(invocation)
        handler.stop_llm(invocation)

    benchmark.pedantic(record, rounds=11, warmup_rounds=1)
    assert isinstance(invocation.span, ReadableSpan)
    attrs = invocation.span.attributes
    assert attrs is not None
    value = attrs["gen_ai.input.messages"]
    assert isinstance(value, str)
    if limit:
        assert len(value) <= int(limit)
    else:
        assert len(value) > turns * chars
