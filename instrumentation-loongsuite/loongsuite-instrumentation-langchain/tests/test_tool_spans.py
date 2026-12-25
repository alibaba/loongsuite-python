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

"""Tests for Tool span creation and attributes."""

import asyncio
import json
from datetime import date

import pytest
from langchain_core.tools import tool

from opentelemetry.instrumentation.langchain.internal.semconv import (
    GEN_AI_TOOL_CALL_ARGUMENTS,
    GEN_AI_TOOL_CALL_RESULT,
)
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAIAttributes,
)
from opentelemetry.trace import StatusCode
from opentelemetry.util.genai import content


@tool
def add_numbers(a: int, b: int) -> int:
    """Add two numbers together."""
    return a + b


@tool
def echo_tool(text: str) -> str:
    """Echo the input text back."""
    return f"echo: {text}"


@tool
def failing_tool(x: str) -> str:
    """A tool that always fails."""
    raise ValueError("tool failure")


def _find_tool_spans(span_exporter):
    spans = span_exporter.get_finished_spans()
    return [s for s in spans if "execute_tool" in s.name.lower()]


class TestToolSpanCreation:
    def test_tool_creates_span(self, instrument, span_exporter):
        result = add_numbers.invoke({"a": 1, "b": 2})
        assert result == 3

        tool_spans = _find_tool_spans(span_exporter)
        assert len(tool_spans) >= 1

    def test_tool_span_has_name(self, instrument, span_exporter):
        add_numbers.invoke({"a": 3, "b": 4})

        tool_spans = _find_tool_spans(span_exporter)
        assert len(tool_spans) >= 1
        assert "add_numbers" in tool_spans[0].name

    def test_tool_span_operation_name(self, instrument, span_exporter):
        add_numbers.invoke({"a": 1, "b": 1})

        tool_spans = _find_tool_spans(span_exporter)
        assert len(tool_spans) >= 1
        attrs = dict(tool_spans[0].attributes)
        assert (
            attrs.get(GenAIAttributes.GEN_AI_OPERATION_NAME) == "execute_tool"
        )

    def test_tool_error_span(self, instrument, span_exporter):
        with pytest.raises(Exception):
            failing_tool.invoke({"x": "fail"})

        spans = span_exporter.get_finished_spans()
        error_spans = [
            s for s in spans if s.status.status_code == StatusCode.ERROR
        ]
        assert len(error_spans) >= 1


def _assert_result_omitted(attrs):
    assert GEN_AI_TOOL_CALL_RESULT not in attrs
    assert attrs["loongsuite.tool.call.result.limit_action"] == "omitted"


def test_runtime_length_override(
    instrument, span_exporter, set_content_limit, monkeypatch
):
    set_content_limit(None)
    assert content.get_content_length_limit() is None
    monkeypatch.setattr(content, "get_content_length_limit", lambda: 0)

    @tool
    def lookup(text: str):
        """Return a structured result larger than the legacy limit."""
        return {"text": text}

    result = lookup.invoke({"text": "x" * 5000})
    attrs = _find_tool_spans(span_exporter)[-1].attributes
    assert json.loads(attrs[GEN_AI_TOOL_CALL_RESULT]) == result


@pytest.mark.parametrize("limit", [None, "", "4096", "8192", "unlimited"])
def test_tool_result_limit(
    instrument, span_exporter, set_content_limit, limit
):
    set_content_limit(limit)
    value = {"items": ["x" * 5000]}
    encoded_value = json.dumps(value)

    @tool
    def lookup(encoded: bool):
        """Return the same result as a dictionary or JSON string."""
        return encoded_value if encoded else value

    for encoded, expected in ((False, value), (True, encoded_value)):
        assert lookup.invoke({"encoded": encoded}) == expected
        attrs = _find_tool_spans(span_exporter)[-1].attributes
        if not limit and not encoded:
            assert (
                attrs[GEN_AI_TOOL_CALL_RESULT]
                == encoded_value[:4096] + "...[truncated]"
            )
        elif limit == "4096":
            _assert_result_omitted(attrs)
        else:
            assert json.loads(attrs[GEN_AI_TOOL_CALL_RESULT]) == value


def test_bracketed_tool_result(instrument, span_exporter, set_content_limit):
    set_content_limit("16")
    value = "[2026-12-25 12:34:56] completed [ok]"

    @tool
    def lookup(key: str):
        """Return a log line."""
        return value

    assert lookup.invoke({"key": "x"}) == value
    attrs = _find_tool_spans(span_exporter)[-1].attributes
    assert attrs[GEN_AI_TOOL_CALL_RESULT] == value[:16]
    assert attrs["loongsuite.tool.call.result.limit_action"] == "truncated"
    assert attrs["loongsuite.tool.call.result.original_length"] == len(value)


def test_json_result_compaction(instrument, span_exporter, set_content_limit):
    set_content_limit("7")

    @tool
    def lookup(key: str):
        """Return a pre-serialized JSON result."""
        return value

    value = '{"a": 1}'
    assert lookup.invoke({"key": "x"}) == value
    attrs = _find_tool_spans(span_exporter)[-1].attributes
    assert attrs[GEN_AI_TOOL_CALL_RESULT] == '{"a":1}'

    value = json.dumps([12345] * 10_000)
    assert lookup.invoke({"key": "x"}) == value
    attrs = _find_tool_spans(span_exporter)[-1].attributes
    _assert_result_omitted(attrs)
    assert attrs["loongsuite.tool.call.result.original_length"] == len(value)


@pytest.mark.parametrize("limit", ["32", "unlimited"])
def test_non_json_tool_result_is_omitted(
    instrument, span_exporter, set_content_limit, limit
):
    set_content_limit(limit)
    value = {("USD", "EUR"): [0.95] * 20}

    @tool
    def quotes(currency: str):
        """Return quotes by currency pair."""
        return value

    assert quotes.invoke({"currency": "USD"}) == value
    attrs = _find_tool_spans(span_exporter)[-1].attributes
    assert GEN_AI_TOOL_CALL_ARGUMENTS in attrs
    _assert_result_omitted(attrs)


@pytest.mark.parametrize(
    "value, limit",
    [
        (123456, "3"),
        (1.23e20, "4"),
        ("1.23e+20", "4"),
        ("true", "3"),
        ("false", "3"),
        ("null", "3"),
    ],
)
def test_oversized_json_scalar_is_omitted(
    instrument, span_exporter, set_content_limit, value, limit
):
    set_content_limit(limit)

    @tool
    def lookup(key: str):
        """Return a scalar or its JSON representation."""
        return value

    assert lookup.invoke({"key": "x"}) == value
    attrs = _find_tool_spans(span_exporter)[-1].attributes
    _assert_result_omitted(attrs)
    assert attrs["loongsuite.tool.call.result.original_length"] == len(
        str(value)
    )


class TestToolInputOutputContent:
    """Verify tool input arguments and output result in span attributes."""

    @pytest.mark.parametrize(
        "args",
        [
            {"query": "CPU", "limit": 5},
            {"input": "abc", "uppercase": True},
            {"limit": 5},
            {"query": "CPU"},
            {"input": "abc"},
            {"query": "CPU", "input": "abc"},
            {},
            "abc",
        ],
    )
    @pytest.mark.parametrize("use_async", [False, True])
    def test_tool_call_arguments_captured(
        self, instrument, span_exporter, args, use_async
    ):
        @tool
        def lookup(
            query: str = "",
            input: str = "",  # noqa: A002
            limit: int = 0,
            uppercase: bool = False,
        ) -> str:
            """Look up a term."""
            return query or input

        if use_async:
            asyncio.run(lookup.ainvoke(args))
        else:
            lookup.invoke(args)

        (span,) = _find_tool_spans(span_exporter)
        captured = span.attributes[GEN_AI_TOOL_CALL_ARGUMENTS]
        if isinstance(args, dict):
            assert json.loads(captured) == args
        else:
            assert captured == args

    def test_non_json_argument_preserves_result(
        self, instrument, span_exporter
    ):
        @tool
        def year(query: date) -> int:
            """Return the year."""
            return query.year

        assert year.invoke({"query": date(2025, 1, 1)}) == 2025
        (span,) = _find_tool_spans(span_exporter)
        assert GEN_AI_TOOL_CALL_ARGUMENTS not in span.attributes
        assert span.attributes[GEN_AI_TOOL_CALL_RESULT] == "2025"

    def test_tool_call_result_captured(self, instrument, span_exporter):
        echo_tool.invoke({"text": "world"})

        tool_spans = _find_tool_spans(span_exporter)
        assert len(tool_spans) >= 1
        attrs = dict(tool_spans[0].attributes)

        tool_result = attrs.get(GEN_AI_TOOL_CALL_RESULT, "")
        assert "echo: world" in tool_result, (
            f"Expected 'echo: world' in tool.call.result, got: {tool_result}"
        )

    @pytest.mark.parametrize(
        "value, expected",
        [
            ([], "[]"),
            ({}, "{}"),
            (False, "false"),
            (0, "0"),
            ("", ""),
            (None, ""),
        ],
    )
    def test_falsy_tool_results(
        self, instrument, span_exporter, value, expected
    ):
        @tool
        def lookup(key: str):
            """Return the configured value."""
            return value

        assert lookup.invoke({"key": "x"}) is value
        (span,) = _find_tool_spans(span_exporter)
        assert span.attributes[GEN_AI_TOOL_CALL_RESULT] == expected

    def test_no_content_when_disabled(
        self, instrument_no_content, span_exporter
    ):
        """When content capture is disabled, tool arguments/result should NOT appear."""
        echo_tool.invoke({"text": "secret"})

        tool_spans = _find_tool_spans(span_exporter)
        assert len(tool_spans) >= 1
        attrs = dict(tool_spans[0].attributes)

        assert GEN_AI_TOOL_CALL_ARGUMENTS not in attrs, (
            "Tool arguments should NOT be captured when content capture is disabled"
        )
        assert GEN_AI_TOOL_CALL_RESULT not in attrs, (
            "Tool result should NOT be captured when content capture is disabled"
        )
        assert (
            attrs.get(GenAIAttributes.GEN_AI_OPERATION_NAME) == "execute_tool"
        )
