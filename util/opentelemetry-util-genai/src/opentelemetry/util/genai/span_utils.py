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

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from opentelemetry._logs import Logger, LogRecord
from opentelemetry.context import get_current
from opentelemetry.semconv._incubating.attributes import (
    gen_ai_attributes as GenAI,
)
from opentelemetry.semconv.attributes import (
    error_attributes,
    server_attributes,
)
from opentelemetry.trace import (
    Span,
)
from opentelemetry.trace.propagation import set_span_in_context
from opentelemetry.trace.status import Status, StatusCode
from opentelemetry.util.genai.content import (
    captures_span_content,
    content_attributes,
    event_fields,
)
from opentelemetry.util.genai.extended_semconv import (
    gen_ai_extended_attributes as GenAIExtended,  # LoongSuite Extension
)
from opentelemetry.util.genai.extended_semconv.gen_ai_extended_attributes import (  # pylint: disable=no-name-in-module
    GEN_AI_RESPONSE_TIME_TO_FIRST_TOKEN,  # LoongSuite Extension
    GEN_AI_SPAN_KIND,  # LoongSuite Extension
    GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS,  # LoongSuite Extension
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,  # LoongSuite Extension
    GEN_AI_USAGE_TOTAL_TOKENS,  # LoongSuite Extension
    GenAiSpanKindValues,  # LoongSuite Extension
)
from opentelemetry.util.genai.extended_types import InvokeAgentInvocation
from opentelemetry.util.genai.types import (
    Error,
    FunctionToolDefinition,
    InputMessage,
    LLMInvocation,
    MessagePart,
    OutputMessage,
)
from opentelemetry.util.genai.utils import (
    ContentCapturingMode,
    gen_ai_json_dumps,
    get_content_capturing_mode,
    is_experimental_mode,
    should_emit_event,
)


def _get_llm_common_attributes(
    invocation: LLMInvocation,
) -> dict[str, Any]:
    """Get common LLM attributes shared by finish() and error() paths.

    Returns a dictionary of attributes.
    """
    # TODO: clean provider name to match GenAiProviderNameValues?
    optional_attrs = (
        (GenAI.GEN_AI_REQUEST_MODEL, invocation.request_model),
        (GenAI.GEN_AI_PROVIDER_NAME, invocation.provider),
        (
            GenAI.GEN_AI_CONVERSATION_ID,
            invocation.conversation_id,
        ),  # LoongSuite Extension
        (server_attributes.SERVER_ADDRESS, invocation.server_address),
        (server_attributes.SERVER_PORT, invocation.server_port),
    )

    return {
        GenAI.GEN_AI_OPERATION_NAME: invocation.operation_name,
        GEN_AI_SPAN_KIND: GenAiSpanKindValues.LLM.value,  # LoongSuite Extension: Logical span kind
        **{key: value for key, value in optional_attrs if value is not None},
    }


def _get_llm_span_name(invocation: LLMInvocation) -> str:
    """Get the span name for an LLM invocation."""
    return f"{invocation.operation_name} {invocation.request_model}".strip()


def _message_payloads(
    inputs: list[InputMessage],
    outputs: list[OutputMessage],
    system: list[MessagePart] | None,
    *,
    event: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Build independent copies for the span or event being written."""

    def serialize(message: Any) -> dict[str, Any]:
        data = asdict(message, dict_factory=event_fields if event else dict)
        if (
            isinstance(message, OutputMessage)
            and message.finish_reason is None
        ):
            # A consumer may close a stream before the provider reports a reason.
            del data["finish_reason"]
        return data

    return {
        key: [serialize(m) for m in messages]
        for key, messages in (
            (GenAI.GEN_AI_INPUT_MESSAGES, inputs),
            (GenAI.GEN_AI_OUTPUT_MESSAGES, outputs),
            (GenAI.GEN_AI_SYSTEM_INSTRUCTIONS, system),
        )
        if messages
    }


def _get_llm_messages_attributes_for_span(
    input_messages: list[InputMessage],
    output_messages: list[OutputMessage],
    system_instruction: list[MessagePart] | None = None,
) -> dict[str, Any]:
    """Serialize each captured span attribute independently."""
    if not captures_span_content():
        return {}
    payloads = _message_payloads(
        input_messages, output_messages, system_instruction
    )
    attributes: dict[str, Any] = {}
    for key, messages in payloads.items():
        attributes.update(
            content_attributes(
                key, gen_ai_json_dumps(messages), compact_json=True
            )
        )
    return attributes


def _event_messages(
    invocation: LLMInvocation | InvokeAgentInvocation,
) -> dict[str, Any]:
    """Apply the adapter's legacy text policy only to the event copy."""
    if not is_experimental_mode():
        return {}
    mode = get_content_capturing_mode()
    if mode not in (
        ContentCapturingMode.EVENT_ONLY,
        ContentCapturingMode.SPAN_AND_EVENT,
    ):
        return {}
    payloads = _message_payloads(
        invocation.input_messages,
        invocation.output_messages,
        invocation.system_instruction,
        event=True,
    )
    if isinstance(invocation, LLMInvocation) and invocation.tool_definitions:
        payloads[GenAIExtended.GEN_AI_TOOL_DEFINITIONS] = [
            asdict(tool) for tool in invocation.tool_definitions
        ]
    return payloads


def _span_content(
    invocation: LLMInvocation | InvokeAgentInvocation,
) -> dict[str, Any]:
    """LLM and agent spans share the same message and tool definition policy."""
    attrs = _get_llm_messages_attributes_for_span(
        invocation.input_messages,
        invocation.output_messages,
        invocation.system_instruction,
    )
    if invocation.tool_definitions and is_experimental_mode():
        # Function names and types remain visible when body capture is off.
        full = captures_span_content()
        tools = [
            {"name": tool.name, "type": tool.type}
            if not full and isinstance(tool, FunctionToolDefinition)
            else asdict(tool)
            for tool in invocation.tool_definitions
        ]
        attrs[GenAIExtended.GEN_AI_TOOL_DEFINITIONS] = gen_ai_json_dumps(tools)
    return attrs


def _maybe_emit_llm_event(
    logger: Logger | None,
    span: Span,
    invocation: LLMInvocation,
    error: Error | None = None,
) -> None:
    """Emit a gen_ai.client.inference.operation.details event to the logger.

    This function creates a LogRecord event following the semantic convention
    for gen_ai.client.inference.operation.details as specified in the GenAI
    event semantic conventions.

    For more details, see the semantic convention documentation:
    https://github.com/open-telemetry/semantic-conventions/blob/main/docs/gen-ai/gen-ai-events.md#event-eventgen_aiclientinferenceoperationdetails
    """
    if not is_experimental_mode() or not should_emit_event() or logger is None:
        return

    # Build event attributes by reusing the attribute getter functions
    attributes: dict[str, Any] = {}
    attributes.update(_get_llm_common_attributes(invocation))
    attributes.update(_get_llm_request_attributes(invocation))
    attributes.update(_get_llm_response_attributes(invocation))
    attributes.update(_event_messages(invocation))

    # Add error.type if operation ended in error
    if error is not None:
        attributes[error_attributes.ERROR_TYPE] = error.type.__qualname__

    # Create and emit the event
    context = set_span_in_context(span, get_current())
    event = LogRecord(
        event_name="gen_ai.client.inference.operation.details",
        attributes=attributes,
        context=context,
    )
    logger.emit(event)


def _apply_llm_finish_attributes(
    span: Span, invocation: LLMInvocation
) -> None:
    """Apply attributes/messages common to finish() paths."""
    if not span.is_recording():
        return

    # Update span name
    span.update_name(_get_llm_span_name(invocation))

    # Build all attributes by reusing the attribute getter functions
    attributes: dict[str, Any] = {}
    attributes.update(_get_llm_common_attributes(invocation))
    attributes.update(_get_llm_request_attributes(invocation))
    attributes.update(_get_llm_response_attributes(invocation))
    attributes.update(_span_content(invocation))
    attributes.update(invocation.attributes)

    # Set all attributes on the span
    if attributes:
        span.set_attributes(attributes)


def _apply_error_attributes(span: Span, error: Error) -> None:
    """Apply status and error attributes common to error() paths."""
    span.set_status(Status(StatusCode.ERROR, error.message))
    if span.is_recording():
        span.set_attribute(
            error_attributes.ERROR_TYPE, error.type.__qualname__
        )


def _get_llm_request_attributes(
    invocation: LLMInvocation,
) -> dict[str, Any]:
    """Get GenAI request semantic convention attributes."""
    optional_attrs = (
        (
            GenAI.GEN_AI_OUTPUT_TYPE,
            invocation.output_type,
        ),  # LoongSuite Extension
        (
            GenAI.GEN_AI_REQUEST_CHOICE_COUNT,
            invocation.choice_count
            if invocation.choice_count is not None
            and invocation.choice_count != 1
            else None,
        ),  # LoongSuite Extension
        (GenAI.GEN_AI_REQUEST_TEMPERATURE, invocation.temperature),
        (GenAI.GEN_AI_REQUEST_TOP_P, invocation.top_p),
        (GenAI.GEN_AI_REQUEST_TOP_K, invocation.top_k),  # LoongSuite Extension
        (GenAI.GEN_AI_REQUEST_FREQUENCY_PENALTY, invocation.frequency_penalty),
        (GenAI.GEN_AI_REQUEST_PRESENCE_PENALTY, invocation.presence_penalty),
        (GenAI.GEN_AI_REQUEST_MAX_TOKENS, invocation.max_tokens),
        (GenAI.GEN_AI_REQUEST_STOP_SEQUENCES, invocation.stop_sequences),
        (GenAI.GEN_AI_REQUEST_SEED, invocation.seed),
    )

    return {key: value for key, value in optional_attrs if value is not None}


def _get_llm_response_attributes(
    invocation: LLMInvocation,
) -> dict[str, Any]:
    """Get GenAI response semantic convention attributes."""
    finish_reasons: list[str] | None
    if invocation.finish_reasons is not None:
        finish_reasons = invocation.finish_reasons
    elif invocation.output_messages:
        finish_reasons = [
            message.finish_reason
            for message in invocation.output_messages
            if message.finish_reason
        ]
    else:
        finish_reasons = None

    # De-duplicate finish reasons
    unique_finish_reasons = (
        sorted(set(finish_reasons)) if finish_reasons else None
    )

    optional_attrs = (
        (
            GenAI.GEN_AI_RESPONSE_FINISH_REASONS,
            unique_finish_reasons if unique_finish_reasons else None,
        ),
        (GenAI.GEN_AI_RESPONSE_MODEL, invocation.response_model_name),
        (GenAI.GEN_AI_RESPONSE_ID, invocation.response_id),
        (GenAI.GEN_AI_USAGE_INPUT_TOKENS, invocation.input_tokens),
        (GenAI.GEN_AI_USAGE_OUTPUT_TOKENS, invocation.output_tokens),
        (
            GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS,  # LoongSuite Extension
            invocation.usage_cache_creation_input_tokens,
        ),
        (
            GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,  # LoongSuite Extension
            invocation.usage_cache_read_input_tokens,
        ),
    )

    result = {key: value for key, value in optional_attrs if value is not None}

    # LoongSuite Extension: Calculate total_tokens as sum of input and output tokens when both are available
    total_tokens = 0
    if invocation.input_tokens is not None:
        total_tokens += invocation.input_tokens
    if invocation.output_tokens is not None:
        total_tokens += invocation.output_tokens
    if total_tokens > 0:
        result[GEN_AI_USAGE_TOTAL_TOKENS] = total_tokens

    # LoongSuite Extension: Time to first token for streaming responses (in nanoseconds)
    if (
        invocation.monotonic_first_token_s is not None
        and invocation.monotonic_start_s is not None
        and invocation.monotonic_first_token_s >= invocation.monotonic_start_s
    ):
        ttft_ns = int(
            (invocation.monotonic_first_token_s - invocation.monotonic_start_s)
            * 1_000_000_000
        )
        result[GEN_AI_RESPONSE_TIME_TO_FIRST_TOKEN] = ttft_ns

    return result


__all__ = [
    "_apply_llm_finish_attributes",
    "_apply_error_attributes",
    "_get_llm_common_attributes",
    "_get_llm_request_attributes",
    "_get_llm_response_attributes",
    "_get_llm_span_name",
    "_maybe_emit_llm_event",
]
