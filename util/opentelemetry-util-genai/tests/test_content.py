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
from dataclasses import asdict
from unittest.mock import Mock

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
from opentelemetry.util.genai.types import (
    Base64Blob,
    ContentCapturingMode,
    InputMessage,
    OutputMessage,
    Reasoning,
    Text,
    ToolCallResponse,
)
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


@pytest.mark.parametrize("key", ["input.value", "output.value"])
def test_chain_limits_require_explicit_opt_in(monkeypatch, key):
    monkeypatch.setenv(LENGTH, "3")
    value = '{"key": 1}'
    assert content_attributes(key, value) == {key: value}
    assert content_attributes(key, value, is_chain=True) == {
        f"loongsuite.{key}.limit_action": "omitted",
        f"loongsuite.{key}.original_length": len(value),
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


@pytest.mark.parametrize("model_input", [False, True])
def test_oversized_json_bounds_allocations(oversized_json, model_input):
    tracemalloc = pytest.importorskip("tracemalloc")
    if tracemalloc.is_tracing():
        pytest.skip("Requires isolated tracing")
    message = InputMessage("tool", [ToolCallResponse(oversized_json, "call")])
    tracemalloc.start()
    try:
        if model_input:
            content.message_attributes(
                "gen_ai.input.messages", [message], convert=asdict
            )
        else:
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


@pytest.fixture(name="model_spans")
def fixture_model_spans():
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    handler = ExtendedTelemetryHandler(tracer_provider=provider)
    logger = Mock()
    handler._logger = logger
    yield handler, exporter, logger
    provider.shutdown()


def _check_lengths(attrs, fields):
    for key, messages in zip(content.MESSAGE_KEYS, fields):
        prefix = key.replace("gen_ai.", "loongsuite.")
        assert attrs[prefix + ".limit_action"] == "truncated"
        assert attrs[prefix + ".original_length"] == len(
            utils.gen_ai_json_dumps([asdict(m) for m in messages])
        )


@pytest.mark.parametrize("mode", list(ContentCapturingMode))
def test_model_capture_and_limits(monkeypatch, model_spans, mode):
    monkeypatch.setenv(CAPTURE, mode.name)
    monkeypatch.setenv(LENGTH, "128")
    handler, exporter, logger = model_spans
    history = [
        InputMessage("user", [Text(s)])
        for s in ('问"\n\\\x00😀' * 2000, "old" * 100, "a", "b")
    ]
    reply = OutputMessage(
        "assistant", [Reasoning("r" * 500), Text("one"), Text("two")], "stop"
    )
    system = Text("问" * 300)
    with handler.llm() as llm:
        llm.input_messages = history
        llm.output_messages = [reply]
        llm.system_instruction = [system]
    attrs = exporter.get_finished_spans()[0].attributes
    inputs, outputs, instructions = content.MESSAGE_KEYS
    if mode in (
        ContentCapturingMode.SPAN_ONLY,
        ContentCapturingMode.SPAN_AND_EVENT,
    ):
        assert json.loads(attrs[inputs]) == [asdict(m) for m in history[-2:]]
        assert json.loads(attrs[outputs]) == [
            {**asdict(reply), "parts": [asdict(p) for p in reply.parts[1:]]}
        ]
        assert len(attrs[instructions]) == 128
        assert system.content.startswith(
            json.loads(attrs[instructions])[0]["content"]
        )
        _check_lengths(attrs, (history, [reply], [system]))
    else:
        assert not set(content.MESSAGE_KEYS).intersection(attrs)
        assert not any(k.endswith(".limit_action") for k in attrs)
    assert len(reply.parts) == 3 and len(system.content) == 300
    if mode in (
        ContentCapturingMode.EVENT_ONLY,
        ContentCapturingMode.SPAN_AND_EVENT,
    ):
        event = logger.emit.call_args.args[0].attributes
        assert event[inputs] == [asdict(m) for m in history]
        assert event[outputs] == [asdict(reply)]
        assert event[instructions] == [asdict(system)]


@pytest.mark.parametrize("limit", [None, "", "invalid", "unlimited", "1"])
def test_model_default_and_error_path(monkeypatch, model_spans, limit):
    if limit is None:
        monkeypatch.delenv(LENGTH, raising=False)
    else:
        monkeypatch.setenv(LENGTH, limit)
    handler, exporter, _ = model_spans
    text = "x" * 5000
    with pytest.raises(ValueError, match="provider"):
        with handler.llm() as llm:
            llm.output_messages = [
                OutputMessage("assistant", [Text(text)], None)
            ]
            raise ValueError("provider")
    attrs = exporter.get_finished_spans()[0].attributes
    key = "gen_ai.output.messages"
    if limit == "1":
        assert key not in attrs
        assert attrs["loongsuite.output.messages.limit_action"] == "omitted"
    else:
        assert attrs[key] == utils.gen_ai_json_dumps(
            [{"role": "assistant", "parts": [asdict(Text(text))]}]
        )
        assert "loongsuite.output.messages.limit_action" not in attrs


def test_model_text_budget_includes_escapes(monkeypatch):
    key = "gen_ai.input.messages"
    text = '问"\n\\\x00😀'
    message = asdict(InputMessage("user", [Text(text * 2000)]))
    for end in range(len(text) + 1):
        expected = utils.gen_ai_json_dumps(
            [asdict(InputMessage("user", [Text(text[:end])]))]
        )
        monkeypatch.setattr(
            content, "get_content_length_limit", lambda n=len(expected): n
        )
        attrs = content.message_attributes(key, [message])
        assert attrs.get(key) == (expected if end else None)
        assert attrs["loongsuite.input.messages.original_length"] == len(
            utils.gen_ai_json_dumps([message])
        )


def test_structured_messages_and_overrides(monkeypatch, model_spans):
    monkeypatch.setattr(content, "get_content_length_limit", lambda: 100)
    handler, exporter, _ = model_spans
    inputs, outputs, instructions = content.MESSAGE_KEYS
    override = utils.gen_ai_json_dumps([asdict(Text("x" * 500))])
    with handler.llm() as llm:
        llm.input_messages = [
            InputMessage("user", [Base64Blob("image/png", "image", "a" * 500)])
        ]
        llm.output_messages = [
            OutputMessage("assistant", [Text("first")], "stop"),
            OutputMessage("assistant", [Text("second")], "stop"),
        ]
        llm.system_instruction = [Text("short")]
        llm.attributes = {instructions: override, "custom": "ok"}
    attrs = exporter.get_finished_spans()[0].attributes
    assert inputs not in attrs and instructions not in attrs
    assert attrs["loongsuite.input.messages.limit_action"] == "omitted"
    assert attrs["loongsuite.system_instructions.original_length"] == len(
        override
    )
    assert llm.attributes[instructions] == override and attrs["custom"] == "ok"
    assert json.loads(attrs[outputs]) == [asdict(llm.output_messages[0])]


def test_large_tool_response_in_model_input(monkeypatch):
    monkeypatch.setenv(LENGTH, "4096")
    key = "gen_ai.input.messages"
    response = ToolCallResponse("x" * 1_000_000, "call")
    message = asdict(InputMessage("tool", [response]))
    size = len(utils.gen_ai_json_dumps([message]))
    attrs = content.message_attributes(key, [message])
    assert attrs == {
        "loongsuite.input.messages.limit_action": "omitted",
        "loongsuite.input.messages.original_length": size,
    }


@pytest.mark.parametrize("kind", ["invoke_agent", "entry"])
def test_model_limit_excludes_non_model_spans(monkeypatch, model_spans, kind):
    monkeypatch.setenv(LENGTH, "1")
    handler, exporter, _ = model_spans
    with getattr(handler, kind)() as invocation:
        invocation.input_messages = [InputMessage("user", [Text("ok")])]
    attrs = exporter.get_finished_spans()[0].attributes
    assert json.loads(attrs["gen_ai.input.messages"]) == [
        asdict(invocation.input_messages[0])
    ]
