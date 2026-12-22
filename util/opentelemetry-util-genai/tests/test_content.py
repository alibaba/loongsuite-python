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

import pytest

from opentelemetry.util.genai import utils
from opentelemetry.util.genai.content import (
    content_attributes,
    get_content_length_limit,
    limit_content_attributes,
)
from opentelemetry.util.genai.extended_environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_MESSAGE_CONTENT_MAX_LENGTH as LENGTH,
)
from opentelemetry.util.genai.extended_span_utils import (
    _get_tool_call_data_attributes,
)
from opentelemetry.util.genai.span_utils import (
    _get_llm_messages_attributes_for_span,
)
from opentelemetry.util.genai.types import (
    ContentCapturingMode,
    InputMessage,
    Text,
)
from opentelemetry.util.genai.utils import is_experimental_mode


@pytest.fixture(autouse=True)
def reset_configuration(monkeypatch):
    monkeypatch.setenv(
        "OTEL_SEMCONV_STABILITY_OPT_IN", "gen_ai_latest_experimental"
    )
    is_experimental_mode.cache_clear()
    get_content_length_limit.cache_clear()
    yield
    get_content_length_limit.cache_clear()
    is_experimental_mode.cache_clear()


@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
def test_invalid_limit_warns_once(monkeypatch, caplog, value):
    monkeypatch.setenv(LENGTH, value)
    assert get_content_length_limit() is None
    assert get_content_length_limit() is None
    assert caplog.text.count(LENGTH) == 1


@pytest.mark.parametrize("mode", ["NO_CONTENT", "EVENT_ONLY"])
def test_length_does_not_enable_capture(monkeypatch, mode):
    monkeypatch.setenv(LENGTH, "1")
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", mode
    )
    assert not _get_tool_call_data_attributes({"a": 1}, "result")


@pytest.mark.parametrize("enabled", [True, False])
def test_runtime_capture_policy_overrides_environment(monkeypatch, enabled):
    monkeypatch.delenv(LENGTH, raising=False)
    capture = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"
    if enabled:
        monkeypatch.delenv("OTEL_SEMCONV_STABILITY_OPT_IN")
        monkeypatch.delenv(capture, raising=False)
        mode = ContentCapturingMode.SPAN_ONLY
    else:
        monkeypatch.setenv(capture, "SPAN_ONLY")
        mode = ContentCapturingMode.NO_CONTENT

    # SDKs may install their capture policy after importing the span helpers.
    monkeypatch.setattr(utils, "is_experimental_mode", lambda: True)
    monkeypatch.setattr(utils, "get_content_capturing_mode", lambda: mode)

    messages = _get_llm_messages_attributes_for_span(
        [InputMessage(role="user", parts=[Text("hi")])], []
    )
    tool = _get_tool_call_data_attributes("args", "result")
    assert ("gen_ai.input.messages" in messages) is enabled
    assert ("gen_ai.tool.call.arguments" in tool) is enabled
    assert ("gen_ai.tool.call.result" in tool) is enabled


def test_independent_limits_and_json_overhead(monkeypatch):
    monkeypatch.setenv(LENGTH, "7")
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY"
    )
    assert _get_tool_call_data_attributes({"a": 1}, '{"b": 2}') == {
        "gen_ai.tool.call.arguments": '{"a":1}',
        "gen_ai.tool.call.result": '{"b":2}',
    }
    assert _get_tool_call_data_attributes({"a": 10}, "abcdef") == {
        "loongsuite.tool.call.arguments.limit_action": "omitted",
        "loongsuite.tool.call.arguments.original_length": 8,
        "gen_ai.tool.call.result": "abcdef",
    }


def test_cyclic_tool_argument_does_not_drop_result(monkeypatch):
    monkeypatch.setenv(LENGTH, "8")
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY"
    )
    args = {}
    args["self"] = args
    assert _get_tool_call_data_attributes(args, "ok") == {
        "loongsuite.tool.call.arguments.limit_action": "omitted",
        "gen_ai.tool.call.result": "ok",
    }


def test_character_limit_only_applies_to_content(monkeypatch):
    monkeypatch.setenv(LENGTH, "3")
    text = "工具🐍"
    assert content_attributes("input.value", text) == {"input.value": text}
    assert limit_content_attributes(
        {"input.value": text + "!", "gen_ai.tool.name": "long_name"}
    ) == {
        "input.value": text,
        "loongsuite.input.value.limit_action": "truncated",
        "loongsuite.input.value.original_length": 4,
        "gen_ai.tool.name": "long_name",
    }


def test_compaction_preserves_json_tokens(monkeypatch):
    monkeypatch.setenv(LENGTH, "29")
    value = '{"price": 123456789012345.6789}'
    assert content_attributes("output.value", value) == {
        "loongsuite.output.value.limit_action": "omitted",
        "loongsuite.output.value.original_length": len(value),
    }
    compact = r'{"a":"a  \" b","a":1.20e+30}'
    assert content_attributes("output.value", "   " + compact + "   ") == {
        "output.value": compact
    }
