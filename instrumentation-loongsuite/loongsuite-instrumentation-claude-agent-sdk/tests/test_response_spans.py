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


"""Offline tests for model response boundaries in the Claude Agent SDK stream."""

import asyncio
import inspect
import json
import time
from contextlib import aclosing

import pytest
from claude_agent_sdk.types import (
    AssistantMessage,
    ResultMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from opentelemetry.instrumentation.claude_agent_sdk.patch import (
    _process_agent_invocation_stream,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.trace import get_current_span
from opentelemetry.util.genai.extended_handler import ExtendedTelemetryHandler

MODEL = "claude-sonnet-4-5"
TOTAL = {"input_tokens": 300, "output_tokens": 126}
PER_RESPONSE = {"input_tokens": 100, "output_tokens": 42}
needs_response_id = pytest.mark.skipif(
    "message_id" not in inspect.signature(AssistantMessage).parameters,
    reason="The installed Claude Agent SDK does not expose response IDs",
)


async def _instrumented(messages, provider, meter_provider=None):
    async def stream():
        for message in messages:
            yield message

    handler = ExtendedTelemetryHandler(
        tracer_provider=provider, meter_provider=meter_provider
    )
    async with aclosing(
        _process_agent_invocation_stream(
            stream(), handler=handler, model=MODEL, prompt="List files"
        )
    ) as instrumented:
        async for message in instrumented:
            yield message


def _result():
    return ResultMessage("success", 10, 10, False, 3, "s1", usage=TOTAL)


def _chat_spans(exporter):
    return [
        span
        for span in exporter.get_finished_spans()
        if span.attributes.get("gen_ai.operation.name") == "chat"
    ]


def _messages(span):
    return json.loads(span.attributes["gen_ai.output.messages"])


def _usage(span):
    return (
        span.attributes.get("gen_ai.usage.input_tokens"),
        span.attributes.get("gen_ai.usage.output_tokens"),
    )


@pytest.mark.asyncio
@needs_response_id
async def test_split_responses_keep_parts_usage_and_tool_parent(
    tracer_provider, span_exporter, monkeypatch
):
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY"
    )
    messages = []
    for response_id, blocks in (
        (
            "r1",
            [
                ThinkingBlock("Find files", "not-exported"),
                ToolUseBlock("t1", "Glob", {"pattern": "*.txt"}),
                ToolUseBlock("t2", "Glob", {"pattern": "*.md"}),
            ],
        ),
        ("r2", [ToolUseBlock("t3", "Glob", {"pattern": "*.rst"})]),
        (
            "r3",
            [ThinkingBlock("Done", "not-exported"), TextBlock("Found files")],
        ),
    ):
        messages.extend(
            AssistantMessage(
                [block], MODEL, usage=PER_RESPONSE, message_id=response_id
            )
            for block in blocks
        )
        if results := [
            ToolResultBlock(block.id, "found")
            for block in blocks
            if isinstance(block, ToolUseBlock)
        ]:
            messages.append(UserMessage(results))
    messages.append(_result())

    seen = []
    async for message in _instrumented(messages, tracer_provider):
        if isinstance(message, AssistantMessage):
            assert not get_current_span().get_span_context().is_valid or (
                get_current_span().name == "invoke_agent claude-agent"
            )
        seen.append(message)
    assert seen == messages

    spans = span_exporter.get_finished_spans()
    chats = _chat_spans(span_exporter)
    assert [span.attributes["gen_ai.response.id"] for span in chats] == [
        "r1",
        "r2",
        "r3",
    ]
    assert [_usage(span) for span in chats] == [(100, 42)] * 3
    assert [
        [part["type"] for part in _messages(span)[0]["parts"]]
        for span in chats
    ] == [
        ["reasoning", "tool_call", "tool_call"],
        ["tool_call"],
        ["reasoning", "text"],
    ]
    assert "not-exported" not in chats[0].attributes["gen_ai.output.messages"]
    assert _messages(chats[0])[0]["finish_reason"] == "tool_calls"
    (agent,) = [
        span for span in spans if span.name.startswith("invoke_agent ")
    ]
    assert _usage(agent) == (300, 126)
    tools = [span for span in spans if span.name.startswith("execute_tool ")]
    assert len(tools) == 3
    for span in [*chats, *tools]:
        assert span.parent.span_id == agent.context.span_id


@pytest.mark.asyncio
@needs_response_id
async def test_response_parent_follows_sdk_task_id_with_overlapping_tasks(
    tracer_provider, span_exporter
):
    messages = [
        AssistantMessage(
            [
                ToolUseBlock("task-a", "Task", {"subagent_type": "worker-a"}),
                ToolUseBlock("task-b", "Task", {"subagent_type": "worker-b"}),
            ],
            MODEL,
            message_id="launch",
        ),
        AssistantMessage(
            [ToolUseBlock("glob-a", "Glob", {})],
            MODEL,
            parent_tool_use_id="task-a",
            message_id="worker-a-response",
        ),
        UserMessage(
            [ToolResultBlock("glob-a", "found")], parent_tool_use_id="task-a"
        ),
        AssistantMessage(
            [TextBlock("Worker B done")],
            MODEL,
            parent_tool_use_id="task-b",
            message_id="worker-b-response",
        ),
        AssistantMessage(
            [ToolUseBlock("glob-root", "Glob", {})],
            MODEL,
            message_id="root-response",
        ),
        UserMessage(
            [
                ToolResultBlock("glob-root", "found"),
                ToolResultBlock("task-b", "done"),
                ToolResultBlock("task-a", "done"),
            ],
            tool_use_result={},
        ),
        _result(),
    ]

    async for _ in _instrumented(messages, tracer_provider):
        pass

    spans = span_exporter.get_finished_spans()
    span_names = {span.context.span_id: span.name for span in spans}
    assert {
        span.attributes["gen_ai.response.id"]: span_names[span.parent.span_id]
        for span in _chat_spans(span_exporter)
    } == {
        "launch": "invoke_agent claude-agent",
        "worker-a-response": "invoke_agent worker-a",
        "worker-b-response": "invoke_agent worker-b",
        "root-response": "invoke_agent claude-agent",
    }
    assert {
        span.attributes["gen_ai.tool.call.id"]: span_names[span.parent.span_id]
        for span in spans
        if span.name == "execute_tool Glob"
    } == {
        "glob-a": "invoke_agent worker-a",
        "glob-root": "invoke_agent claude-agent",
    }


@pytest.mark.asyncio
@needs_response_id
async def test_missing_usage_does_not_inherit_agent_total(
    tracer_provider, span_exporter
):
    messages = [
        AssistantMessage([TextBlock("a")], MODEL, message_id="no-usage"),
        AssistantMessage(
            [TextBlock("b")],
            MODEL,
            usage={"input_tokens": 2, "cache_read_input_tokens": 3},
            message_id="partial-usage",
        ),
        AssistantMessage(
            [TextBlock("c")],
            MODEL,
            usage={"output_tokens": 0},
            message_id="partial-usage",
        ),
        _result(),
    ]
    async for _ in _instrumented(messages, tracer_provider):
        pass
    assert [_usage(span) for span in _chat_spans(span_exporter)] == [
        (None, None),
        (5, 0),
    ]


@pytest.mark.asyncio
@needs_response_id
@pytest.mark.parametrize("abort", [False, True])
async def test_final_response_closes_without_a_result(
    tracer_provider, span_exporter, abort
):
    before = get_current_span()
    message = AssistantMessage([TextBlock("a")], MODEL, message_id="r1")
    stream = _instrumented([message], tracer_provider)
    if abort:
        assert await stream.__anext__() is message
        await stream.aclose()
    else:
        assert [item async for item in stream] == [message]
    (chat,) = _chat_spans(span_exporter)
    assert chat.attributes["gen_ai.response.id"] == "r1"
    assert get_current_span() is before


@pytest.mark.asyncio
async def test_no_response_id_keeps_legacy_behavior(
    tracer_provider, span_exporter
):
    messages = [
        AssistantMessage([ToolUseBlock("t1", "Glob", {})], MODEL),
        UserMessage([ToolResultBlock("t1", "found")]),
        AssistantMessage([TextBlock("done")], MODEL),
        _result(),
    ]
    if "usage" in inspect.signature(AssistantMessage).parameters:
        messages[2].usage = PER_RESPONSE
    async for _ in _instrumented(messages, tracer_provider):
        pass
    (chat,) = _chat_spans(span_exporter)
    assert "gen_ai.response.id" not in chat.attributes
    assert _usage(chat) == (300, 126)


@pytest.mark.asyncio
@needs_response_id
async def test_chat_duration_ends_before_tool_result(
    tracer_provider, span_exporter
):
    first = AssistantMessage(
        [ToolUseBlock("t1", "Glob", {})], MODEL, message_id="r1"
    )
    result = UserMessage([ToolResultBlock("t1", "found")])
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    try:
        finished_receiving = None
        async for item in _instrumented(
            [first, result, _result()], tracer_provider, meter_provider
        ):
            if item is first:
                finished_receiving = time.time_ns()
                await asyncio.sleep(0.05)
        (chat,) = _chat_spans(span_exporter)
        assert chat.start_time <= chat.end_time <= finished_receiving
        points = [
            point
            for resource in reader.get_metrics_data().resource_metrics
            for scope in resource.scope_metrics
            for metric in scope.metrics
            if metric.name == "gen_ai.client.operation.duration"
            for point in metric.data.data_points
            if point.attributes.get("gen_ai.operation.name") == "chat"
        ]
        (point,) = points
        assert point.count == 1
        assert point.sum == pytest.approx(
            (chat.end_time - chat.start_time) / 1_000_000_000, abs=0.015
        )
    finally:
        meter_provider.shutdown()
