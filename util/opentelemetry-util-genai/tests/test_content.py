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

import json
import random
import re

import pytest

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.util.genai import content, utils
from opentelemetry.util.genai.content import (
    content_attributes,
    content_updates,
    get_content_length_limit,
)
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT as CAPTURE,
)
from opentelemetry.util.genai.extended_environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_MESSAGE_CONTENT_MAX_LENGTH as LENGTH,
)
from opentelemetry.util.genai.extended_handler import ExtendedTelemetryHandler
from opentelemetry.util.genai.extended_span_utils import (
    _get_tool_call_data_attributes,
)
from opentelemetry.util.genai.types import ContentCapturingMode
from opentelemetry.util.genai.utils import is_experimental_mode


@pytest.fixture(autouse=True)
def reset_configuration(monkeypatch):
    monkeypatch.setenv(
        "OTEL_SEMCONV_STABILITY_OPT_IN", "gen_ai_latest_experimental"
    )
    monkeypatch.setenv(CAPTURE, "SPAN_ONLY")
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
    monkeypatch.setenv(CAPTURE, mode)
    assert not _get_tool_call_data_attributes({"a": 1}, "result")


@pytest.mark.parametrize("enabled", [True, False])
def test_runtime_capture_policy_overrides_environment(monkeypatch, enabled):
    monkeypatch.delenv(LENGTH, raising=False)
    if enabled:
        monkeypatch.delenv("OTEL_SEMCONV_STABILITY_OPT_IN")
        monkeypatch.delenv(CAPTURE)
        mode = ContentCapturingMode.SPAN_ONLY
    else:
        mode = ContentCapturingMode.NO_CONTENT

    # SDKs may install their capture policy after importing the span helpers.
    monkeypatch.setattr(utils, "is_experimental_mode", lambda: True)
    monkeypatch.setattr(utils, "get_content_capturing_mode", lambda: mode)

    tool = _get_tool_call_data_attributes("args", "result")
    assert ("gen_ai.tool.call.arguments" in tool) is enabled
    assert ("gen_ai.tool.call.result" in tool) is enabled


def test_runtime_length_override(monkeypatch):
    monkeypatch.delenv(LENGTH, raising=False)
    assert content.get_content_length_limit() is None
    monkeypatch.setattr(content, "get_content_length_limit", lambda: 3)
    assert _get_tool_call_data_attributes({("a", "b"): 1}, "abcdef") == {
        "loongsuite.tool.call.arguments.limit_action": "omitted",
        "gen_ai.tool.call.result": "abc",
        "loongsuite.tool.call.result.limit_action": "truncated",
        "loongsuite.tool.call.result.original_length": 6,
    }


@pytest.mark.parametrize("limit", [None, "", "invalid", "3", "unlimited"])
@pytest.mark.parametrize("mode", ["SPAN_ONLY", "NO_CONTENT", "EVENT_ONLY"])
def test_custom_tool_fields_respect_limit(monkeypatch, limit, mode):
    monkeypatch.setenv(CAPTURE, mode)
    if limit is None:
        monkeypatch.delenv(LENGTH, raising=False)
    else:
        monkeypatch.setenv(LENGTH, limit)
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    handler = ExtendedTelemetryHandler(tracer_provider=provider)
    args, result = "gen_ai.tool.call.arguments", "gen_ai.tool.call.result"
    custom = {args: '{"x":1}', result: "abcdef", "custom": "unchanged"}
    with handler.execute_tool() as tool:
        tool.tool_call_result = {"long": True}
        tool.attributes = custom.copy()

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes
    provider.shutdown()
    assert tool.attributes == custom
    assert attrs["custom"] == "unchanged"
    if limit in ("3", "unlimited") and mode != "SPAN_ONLY":
        assert args not in attrs and result not in attrs
        assert not any(k.startswith("loongsuite.tool.call.") for k in attrs)
    elif limit == "3":
        assert args not in attrs
        assert (
            attrs["loongsuite.tool.call.arguments.limit_action"] == "omitted"
        )
        assert attrs[result] == "abc"
        assert attrs["loongsuite.tool.call.result.limit_action"] == "truncated"
        assert attrs["loongsuite.tool.call.result.original_length"] == 6
    else:
        assert attrs[args] == custom[args] and attrs[result] == custom[result]
        assert not any(k.endswith(".limit_action") for k in attrs)


def test_independent_limits_and_json_overhead(monkeypatch):
    monkeypatch.setenv(LENGTH, "7")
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
    args = {}
    args["self"] = args
    assert _get_tool_call_data_attributes(args, "ok") == {
        "loongsuite.tool.call.arguments.limit_action": "omitted",
        "gen_ai.tool.call.result": "ok",
    }


def test_only_tool_fields_are_limited(monkeypatch):
    monkeypatch.setenv(LENGTH, "3")
    key = "gen_ai.tool.call.arguments"
    text = "工具🐍"
    assert content_attributes(key, text) == {key: text}
    attrs = {
        key: text + "!",
        "gen_ai.tool.name": "long_name",
        "gen_ai.input.messages": "long input",
        "gen_ai.output.messages": "long output",
        "gen_ai.system_instructions": "instructions",
        "input.value": "query",
        "output.value": "reply",
    }
    assert content_attributes("input.value", "query") == {
        "input.value": "query"
    }
    assert dict(content_updates(attrs)) == {
        key: {
            key: text,
            "loongsuite.tool.call.arguments.limit_action": "truncated",
            "loongsuite.tool.call.arguments.original_length": 4,
        }
    }


@pytest.fixture(name="oversized_json", params=["array", "string"])
def fixture_oversized_json(monkeypatch, request):
    monkeypatch.setenv(LENGTH, "4096")
    return json.dumps(
        [12345] * 100_000 if request.param == "array" else "x" * 700_000
    )


def test_oversized_json_is_omitted(oversized_json):
    assert content_attributes("gen_ai.tool.call.result", oversized_json) == {
        "loongsuite.tool.call.result.limit_action": "omitted",
        "loongsuite.tool.call.result.original_length": len(oversized_json),
    }


def test_oversized_json_bounds_allocations(oversized_json):
    tracemalloc = pytest.importorskip("tracemalloc")
    if tracemalloc.is_tracing():
        pytest.skip("Requires isolated tracing")
    tracemalloc.start()
    try:
        content_attributes("gen_ai.tool.call.result", oversized_json)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Neither a decoded tree nor a full compact copy should be allocated.
    assert peak < len(oversized_json) // 2


@pytest.mark.parametrize(
    "value", ["[INFO] status", "[123] status", "12345 items", "{'a': 1}"]
)
def test_json_like_text_is_truncated(monkeypatch, value):
    monkeypatch.setenv(LENGTH, "4")
    key = "gen_ai.tool.call.result"
    assert content_attributes(key, value)[key] == value[:4]


def _json_samples():
    # A matching run can end before extra whitespace or a malformed suffix.
    for separator in (", ", ","):
        block = ("12345" + separator) * 128
        prefix = "[" + block * 4
        yield prefix + '\n-1, 0, 1.5, ["x"]]'
        yield prefix + "01]"
        yield prefix + "]"
        yield prefix + "12345] completed [ok]"
        yield prefix + block + block.replace("12345", "1234x", 1) + "0]"
        # A scan window can end in the middle of an integer.
        yield "[" + ("1234567890" + separator) * 100 + "1]"
    yield from (
        "[0, -2, 3, 4, 5, 6, 7, 8, 9]",
        json.dumps(list(range(512))),
        r'{"a": "a  \" b", "a": 1.20e+30}',
        "[123] completed [ok]",
        '{"a": 1} {"b": 2}',
        "[1 2]",
        "[true,]",
        '{"a":}',
        r'["\u123x"]',
        '"abc" and "def"',
        "  -0.50e+2  ",
        "true",
        "null",
        json.dumps(["\\\n" * 100, "😀"]),
        "[" + "123, " * 100 + "oops]",
        "{" + '"k": 1, ' * 80 + '"k": 2}',
        "{" + '"k": 1, ' * 80 + '"k" 2}',
        '["unterminated]',
        '"unescaped\tcontrol"',
        "[null, 01]",
        "[1, 2, 3",
        "NaN",
        "  [ -Infinity, Infinity ]  ",
    )
    rng = random.Random(312)
    for _ in range(40):
        items = rng.choices([None, False, 1.5, '值 "\\', [1, {}]], k=8)
        text = json.dumps(
            {"items": items}, ensure_ascii=rng.choice([True, False])
        )
        yield text
        cut = rng.randrange(len(text))
        yield text[:cut] + text[cut + 1 :]


@pytest.mark.parametrize("limit", [1, 16, 64])
def test_limits_match_json_decoder(monkeypatch, limit):
    """Compare against full decoding followed by token-preserving compaction."""
    monkeypatch.setenv(LENGTH, str(limit))
    tokens = re.compile(r'("(?:[^"\\]|\\.)*")|[ \t\r\n]+')
    key = "gen_ai.tool.call.result"
    action = "loongsuite.tool.call.result.limit_action"
    for text in _json_samples():
        attrs = content_attributes(key, text)
        if len(text) <= limit:
            assert attrs == {key: text}
            continue
        try:
            json.loads(text)
        except ValueError:
            assert attrs.get(key) == text[:limit], text
            assert attrs[action] == "truncated"
        else:
            compact = tokens.sub(r"\1", text)
            if len(compact) <= limit:
                assert attrs == {key: compact}
            else:
                assert key not in attrs and attrs[action] == "omitted", text


def test_compaction_preserves_json_tokens(monkeypatch):
    monkeypatch.setenv(LENGTH, "29")
    value = '{"price": 123456789012345.6789}'
    assert content_attributes("gen_ai.tool.call.result", value) == {
        "loongsuite.tool.call.result.limit_action": "omitted",
        "loongsuite.tool.call.result.original_length": len(value),
    }
    compact = r'{"a":"a  \" b","a":1.20e+30}'
    assert content_attributes(
        "gen_ai.tool.call.result", "   " + compact + "   "
    ) == {"gen_ai.tool.call.result": compact}
