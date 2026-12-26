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

"""Patch functions for Claude Agent SDK instrumentation."""

import logging
import os
import time
from timeit import default_timer
from typing import Any, Dict, List, Optional

from opentelemetry import baggage
from opentelemetry import context as otel_context
from opentelemetry.instrumentation.claude_agent_sdk.utils import (
    extract_usage_from_result_message,
    extract_usage_metadata,
    get_model_from_options_or_env,
    infer_provider_from_base_url,
)
from opentelemetry.trace import set_span_in_context
from opentelemetry.util.genai.extended_handler import (
    ExtendedTelemetryHandler,
)
from opentelemetry.util.genai.extended_semconv.gen_ai_extended_attributes import (
    GEN_AI_SESSION_ID,
    GEN_AI_USER_ID,
)
from opentelemetry.util.genai.extended_types import (
    ExecuteToolInvocation,
    InvokeAgentInvocation,
)
from opentelemetry.util.genai.types import (
    Error,
    InputMessage,
    LLMInvocation,
    MessagePart,
    OutputMessage,
    Reasoning,
    Text,
    ToolCall,
    ToolCallResponse,
)

logger = logging.getLogger(__name__)


def _current_baggage_value(key: str) -> Optional[str]:
    try:
        value = baggage.get_baggage(key)
    except Exception:
        return None
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _entry_baggage_identity_attributes() -> Dict[str, str]:
    attributes: Dict[str, str] = {}
    session_id = _current_baggage_value(GEN_AI_SESSION_ID)
    user_id = _current_baggage_value(GEN_AI_USER_ID)
    if session_id:
        attributes[GEN_AI_SESSION_ID] = session_id
    if user_id:
        attributes[GEN_AI_USER_ID] = user_id
    return attributes


def _apply_session_identity(
    invocation: Any, session_id: Optional[str]
) -> None:
    """Apply Entry baggage identity first, then Claude's own session fallback."""
    entry_attributes = _entry_baggage_identity_attributes()
    effective_session_id = (
        entry_attributes.get(GEN_AI_SESSION_ID) or session_id
    )

    if effective_session_id:
        if hasattr(invocation, "conversation_id"):
            invocation.conversation_id = effective_session_id
        invocation.attributes[GEN_AI_SESSION_ID] = effective_session_id

    for key, value in entry_attributes.items():
        invocation.attributes[key] = value


def _set_session_id(
    agent_invocation: InvokeAgentInvocation, session_id: Optional[str]
) -> None:
    """Set Entry session id or Claude session id on an agent invocation."""
    _apply_session_identity(agent_invocation, session_id)


def _set_llm_session_id(
    llm_invocation: LLMInvocation, session_id: Optional[str]
) -> None:
    """Set Entry session id or Claude session id on an LLM invocation."""
    _apply_session_identity(llm_invocation, session_id)


def _normalize_model(model: Any) -> Optional[str]:
    if model is None:
        return None
    model_text = str(model).strip()
    return model_text or None


def _is_unknown_model(model: Any) -> bool:
    model_text = _normalize_model(model)
    return model_text is None or model_text == "unknown"


def _resolve_assistant_model(msg: Any, fallback_model: str) -> str:
    """Use AssistantMessage.model when options/env did not provide a model."""
    normalized_fallback = _normalize_model(fallback_model) or "unknown"
    message_model = _normalize_model(getattr(msg, "model", None))
    if _is_unknown_model(normalized_fallback) and message_model:
        return message_model
    return normalized_fallback


def _apply_assistant_model(
    agent_invocation: InvokeAgentInvocation, model: str
) -> None:
    """Late-fill the agent request model once the SDK reveals its default."""
    if _is_unknown_model(
        agent_invocation.request_model
    ) and not _is_unknown_model(model):
        agent_invocation.request_model = model


def _extract_model_from_result_message(msg: Any) -> Optional[str]:
    model_usage = getattr(msg, "model_usage", None)
    if not isinstance(model_usage, dict) or not model_usage:
        return None
    if len(model_usage) == 1:
        return _normalize_model(next(iter(model_usage)))
    return None


def _clear_client_managed_runs(
    handler: ExtendedTelemetryHandler,
    client_managed_runs: Dict[str, ExecuteToolInvocation],
) -> None:
    """Clear all client-managed tool runs.

    This should be called when a conversation ends to avoid memory leaks
    and to clean up any orphaned tool runs.
    """
    # End any orphaned tool runs
    for tool_use_id, tool_invocation in list(client_managed_runs.items()):
        try:
            handler.fail_execute_tool(
                tool_invocation,
                Error(
                    message="Tool run not completed (conversation ended)",
                    type=RuntimeError,
                ),
            )
        except Exception:
            # Ignore errors when failing orphaned tools during cleanup.
            # If the span is already ended or invalid, we don't want to crash.
            # Best effort cleanup: continue processing remaining tools.
            pass

    client_managed_runs.clear()


# The name of the Claude Agent SDK built-in tool that loads a Skill.
_SKILL_TOOL_NAME = "Skill"

# skill id prefix for project-scoped Claude Agent SDK skills.
_SKILL_ID_PREFIX = "claude:project:"


def _read_skill_metadata(skill_md_path: str) -> Dict[str, str]:
    """Best-effort read of a Skill's SKILL.md frontmatter.

    Returns a dict with any of ``name``/``description``/``version`` keys that
    were present in the YAML frontmatter. On any error (missing file, parse
    failure, ...) returns an empty dict so telemetry never breaks the SDK call.
    """
    try:
        with open(skill_md_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception:
        # Missing or unreadable SKILL.md is expected for non-project skills.
        return {}

    return _parse_skill_frontmatter(content)


def _parse_skill_frontmatter(content: str) -> Dict[str, str]:
    """Parse selected scalar fields from SKILL.md frontmatter.

    This intentionally avoids a runtime PyYAML dependency. Claude skill
    frontmatter only needs simple top-level scalar fields for telemetry.
    """
    try:
        stripped = content.lstrip()
        if not stripped.startswith("---"):
            return {}
        # Split off the leading ``---``; the next ``---`` closes the block.
        after_open = stripped[3:]
        end_index = after_open.find("\n---")
        if end_index == -1:
            # Frontmatter never closed; treat the remainder as the block.
            frontmatter_text = after_open
        else:
            frontmatter_text = after_open[:end_index]
    except Exception:
        return {}

    metadata: Dict[str, str] = {}
    wanted_keys = {"name", "description", "version"}
    for raw_line in frontmatter_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue

        key, value = line.split(":", 1)
        key = key.strip()
        if key not in wanted_keys:
            continue

        value = value.strip()
        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0]
            in {
                '"',
                "'",
            }
        ):
            value = value[1:-1]
        if value:
            metadata[key] = value
    return metadata


def _apply_skill_metadata(
    tool_invocation: ExecuteToolInvocation,
    skill_name: str,
    cwd: Optional[str],
) -> None:
    """Attach ``gen_ai.skill.*`` attributes to a Skill load tool span.

    Reads the project-level ``SKILL.md`` frontmatter best-effort and fills in
    ``skill_name``/``skill_id``/``skill_description``/``skill_version`` on the
    invocation. Any failure is swallowed so the SDK call is never affected.
    """
    if not skill_name:
        return

    metadata: Dict[str, str] = {}
    if cwd:
        skill_md_path = os.path.join(
            cwd, ".claude", "skills", skill_name, "SKILL.md"
        )
        metadata = _read_skill_metadata(skill_md_path)

    # gen_ai.skill.name: prefer the requested tool input; frontmatter is
    # supplemental metadata for description/version.
    name = skill_name or metadata.get("name")
    if not name:
        return
    tool_invocation.skill_name = name
    tool_invocation.skill_id = f"{_SKILL_ID_PREFIX}{name}"

    description = metadata.get("description")
    if description:
        tool_invocation.skill_description = description
    version = metadata.get("version")
    if version:
        tool_invocation.skill_version = version


def _apply_skill_fallback(
    tool_invocation: ExecuteToolInvocation,
    tool_use_result: Any,
) -> None:
    """Best-effort fallback to recover skill_name before closing a Skill span.

    If ``skill_name`` was not captured at span start (e.g. cwd was unavailable
    so SKILL.md could not be read), try ``UserMessage.tool_use_result.commandName``
    per the SDK's Skill tool result format.
    """
    if tool_invocation.skill_name:
        return
    if not isinstance(tool_use_result, dict):
        return
    command_name = tool_use_result.get("commandName")
    if command_name:
        tool_invocation.skill_name = str(command_name)
        tool_invocation.skill_id = f"{_SKILL_ID_PREFIX}{command_name}"


def _extract_message_parts(
    msg: Any, *, include_reasoning: bool = False
) -> List[Any]:
    """Extract text, tool calls and, when requested, reasoning without signatures."""
    parts = []
    if not hasattr(msg, "content"):
        return parts

    for block in msg.content:
        block_type = type(block).__name__
        if block_type == "TextBlock":
            parts.append(Text(content=getattr(block, "text", "")))
        elif include_reasoning and block_type == "ThinkingBlock":
            parts.append(Reasoning(content=getattr(block, "thinking", "")))
        elif block_type == "ToolUseBlock":
            tool_call = ToolCall(
                id=getattr(block, "id", ""),
                name=getattr(block, "name", ""),
                arguments=getattr(block, "input", {}),
            )
            parts.append(tool_call)

    return parts


def _create_tool_spans_from_message(
    msg: Any,
    handler: ExtendedTelemetryHandler,
    agent_invocation: InvokeAgentInvocation,
    active_task_stack: List[Any],
    client_managed_runs: Dict[str, ExecuteToolInvocation],
    exclude_tool_names: Optional[List[str]] = None,
    cwd: Optional[str] = None,
    response_parent: Optional[InvokeAgentInvocation] = None,
) -> None:
    """Create tool execution spans from ToolUseBlocks in an AssistantMessage.

    Tool spans are children of the active SubAgent span (if any), otherwise agent span.
    When a Task tool is created, it's pushed onto active_task_stack along with a SubAgent span.

    For the built-in ``Skill`` tool, ``gen_ai.skill.*`` attributes are read
    best-effort from the project-level ``SKILL.md`` frontmatter (located via
    ``cwd``) and attached to the tool span.

    The stack structure is: [{"task": ExecuteToolInvocation, "subagent": InvokeAgentInvocation}, ...]
    """
    if not hasattr(msg, "content"):
        return

    exclude_tool_names = exclude_tool_names or []

    # Determine parent span: use active SubAgent span if exists, otherwise agent span
    parent_span = (
        response_parent
        or (
            active_task_stack[-1]["subagent"]
            if active_task_stack
            else agent_invocation
        )
    ).span

    parent_context_token = None
    if parent_span:
        try:
            parent_context_token = otel_context.attach(
                set_span_in_context(parent_span)
            )
        except Exception:
            # If attaching the parent context fails, continue without it.
            # Instrumentation must not break the host application.
            pass

    try:
        for block in msg.content:
            if type(block).__name__ != "ToolUseBlock":
                continue

            tool_use_id = getattr(block, "id", None)
            tool_name = getattr(block, "name", "unknown_tool")
            tool_input = getattr(block, "input", {})

            if not tool_use_id or tool_name in exclude_tool_names:
                continue

            try:
                tool_invocation = ExecuteToolInvocation(
                    tool_name=tool_name,
                    tool_type="function",
                    tool_call_id=tool_use_id,
                    tool_call_arguments=tool_input,
                    tool_description=tool_name,
                )
                _apply_session_identity(
                    tool_invocation, agent_invocation.conversation_id
                )

                # Skill load: attach gen_ai.skill.* attributes best-effort
                # from the project SKILL.md frontmatter. Failures here must
                # never propagate to break the SDK call.
                if tool_name == _SKILL_TOOL_NAME:
                    try:
                        skill_name = ""
                        if isinstance(tool_input, dict):
                            skill_name = str(tool_input.get("skill") or "")
                        _apply_skill_metadata(tool_invocation, skill_name, cwd)
                    except Exception as e:
                        logger.warning(
                            f"Failed to read Skill metadata for "
                            f"'{tool_input}': {e}"
                        )

                handler.start_execute_tool(tool_invocation)
                client_managed_runs[tool_use_id] = tool_invocation

                # If this is a Task tool, create a SubAgent span under it
                # https://platform.claude.com/docs/en/agent-sdk/python#task
                if tool_name == "Task":
                    # Extract subagent_type from tool input
                    subagent_type = tool_input.get("subagent_type", "unknown")
                    task_description = tool_input.get("description", "")
                    task_prompt = tool_input.get("prompt", "")

                    # Create SubAgent span as child of Task Tool span
                    subagent_context_token = None
                    if tool_invocation.span:
                        try:
                            subagent_context_token = otel_context.attach(
                                set_span_in_context(tool_invocation.span)
                            )
                        except Exception:
                            # Context attachment failure should not break instrumentation
                            pass

                    try:
                        # Create input message from task prompt
                        input_messages = []
                        if task_prompt:
                            input_messages.append(
                                InputMessage(
                                    role="user",
                                    parts=[Text(content=task_prompt)],
                                )
                            )

                        # Create SubAgent invocation
                        subagent_invocation = InvokeAgentInvocation(
                            provider=infer_provider_from_base_url(),
                            agent_name=subagent_type,
                            agent_description=task_description,
                            input_messages=input_messages,
                        )
                        _set_session_id(
                            subagent_invocation,
                            agent_invocation.conversation_id,
                        )

                        # Start SubAgent span
                        handler.start_invoke_agent(subagent_invocation)

                        # Push both Task and SubAgent onto stack as a dict
                        active_task_stack.append(
                            {
                                "task": tool_invocation,
                                "subagent": subagent_invocation,
                                "tool_use_id": tool_use_id,
                            }
                        )

                        logger.debug(
                            f"Task span created with SubAgent '{subagent_type}': {tool_use_id}, stack depth: {len(active_task_stack)}"
                        )
                    finally:
                        if subagent_context_token is not None:
                            try:
                                otel_context.detach(subagent_context_token)
                            except Exception:
                                # Context detachment failure should not break instrumentation
                                pass

            except Exception as e:
                logger.warning(
                    f"Failed to create tool span for {tool_name}: {e}"
                )
    finally:
        if parent_context_token is not None:
            try:
                otel_context.detach(parent_context_token)
            except Exception:
                # Context detachment failure should not break instrumentation
                pass


def _update_token_usage(
    agent_invocation: InvokeAgentInvocation,
    turn_tracker: "AssistantTurnTracker",
    msg: Any,
) -> None:
    """Update token usage from a ResultMessage."""
    usage_meta = extract_usage_from_result_message(msg)
    if not usage_meta:
        return

    # Update agent invocation token usage
    if "input_tokens" in usage_meta:
        agent_invocation.input_tokens = usage_meta["input_tokens"]
    if "output_tokens" in usage_meta:
        agent_invocation.output_tokens = usage_meta["output_tokens"]

    # Only the legacy path attributes cumulative usage to a chat span.
    if not turn_tracker.saw_response_id:
        turn_tracker.update_usage(
            usage_meta.get("input_tokens"), usage_meta.get("output_tokens")
        )


def _process_assistant_message(
    msg: Any,
    model: str,
    prompt: str,
    agent_invocation: InvokeAgentInvocation,
    turn_tracker: "AssistantTurnTracker",
    handler: ExtendedTelemetryHandler,
    collected_messages: List[Dict[str, Any]],
    active_task_stack: List[Any],
    client_managed_runs: Dict[str, ExecuteToolInvocation],
    cwd: Optional[str] = None,
) -> None:
    """Process AssistantMessage: create LLM turn, extract parts, create tool spans."""
    message_model = _resolve_assistant_model(msg, model)
    _apply_assistant_model(agent_invocation, message_model)

    response_id = getattr(msg, "message_id", None)
    if isinstance(response_id, str) and response_id:
        arrival_ns = time.time_ns()
        arrival_monotonic = default_timer()
        parts = _extract_message_parts(msg, include_reasoning=True)
        invocation = turn_tracker.current_llm_invocation
        if invocation is None or invocation.response_id != response_id:
            turn_tracker.close_llm_turn()
            parent_tool_use_id = getattr(msg, "parent_tool_use_id", None)
            response_parent = next(
                (
                    task["subagent"]
                    for task in reversed(active_task_stack)
                    if task["tool_use_id"] == parent_tool_use_id
                ),
                agent_invocation,
            )
            invocation = turn_tracker.start_llm_turn(
                msg,
                message_model,
                prompt,
                collected_messages,
                provider=infer_provider_from_base_url(),
                message_arrival_time=arrival_ns / 1_000_000_000,
                message_arrival_monotonic=arrival_monotonic,
                agent_invocation=agent_invocation,
                response_id=response_id,
                response_parent=response_parent,
            )
            turn_tracker.response_parent = response_parent
            turn_tracker.response_usage.clear()
            output = OutputMessage(
                role="assistant", parts=[], finish_reason="stop"
            )
            agent_invocation.output_messages.append(output)
            invocation.output_messages.append(output)
            if response_parent is agent_invocation:
                collected_messages.append(
                    {"role": "assistant", "parts": output.parts}
                )

        # Finalize on the next boundary, but do not charge time spent
        # waiting for a tool result or the next message to this response.
        invocation.end_time_unix_nano = arrival_ns
        invocation.monotonic_end_s = arrival_monotonic
        output = invocation.output_messages[0]
        output.parts.extend(parts)
        if any(isinstance(part, ToolCall) for part in parts):
            output.finish_reason = "tool_calls"

        turn_tracker.response_usage.update(
            extract_usage_metadata(getattr(msg, "usage", None))
        )
        usage = turn_tracker.response_usage
        input_fields = (
            "input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
        if any(field in usage for field in input_fields):
            invocation.input_tokens = sum(
                usage.get(field, 0) for field in input_fields
            )
        if "output_tokens" in usage:
            invocation.output_tokens = usage["output_tokens"]

        _create_tool_spans_from_message(
            msg,
            handler,
            agent_invocation,
            active_task_stack,
            client_managed_runs,
            cwd=cwd,
            response_parent=turn_tracker.response_parent,
        )
        return

    # Older SDKs have no response ID; retain text-anchored grouping.
    turn_tracker.close_response_turn()
    parts = _extract_message_parts(msg)
    has_text_content = any(isinstance(p, Text) for p in parts)
    has_tool_calls = any(isinstance(p, ToolCall) for p in parts)

    # Check if we're inside a Task
    is_inside_task = len(active_task_stack) > 0

    if has_text_content:
        if turn_tracker.current_llm_invocation:
            turn_tracker.close_llm_turn()

        message_arrival_time = time.time()
        finish_reason = "tool_calls" if has_tool_calls else "stop"

        turn_tracker.start_llm_turn(
            msg,
            message_model,
            prompt,
            collected_messages,
            provider=infer_provider_from_base_url(),
            message_arrival_time=message_arrival_time,
            agent_invocation=agent_invocation,
        )

        if parts:
            turn_tracker.add_assistant_output(parts, finish_reason)
            output_msg = OutputMessage(
                role="assistant",
                parts=list(parts),
                finish_reason=finish_reason,
            )
            agent_invocation.output_messages.append(output_msg)

            # Only add to collected_messages if not inside a Task
            if not is_inside_task:
                collected_messages.append(
                    {"role": "assistant", "parts": list(parts)}
                )

    elif has_tool_calls:
        if parts and turn_tracker.current_llm_invocation:
            if turn_tracker.current_llm_invocation.output_messages:
                last_output_msg = (
                    turn_tracker.current_llm_invocation.output_messages[-1]
                )
                last_output_msg.parts.extend(parts)
                last_output_msg.finish_reason = "tool_calls"
            else:
                turn_tracker.add_assistant_output(
                    parts, finish_reason="tool_calls"
                )

        # Only add to collected_messages if not inside a Task
        if not is_inside_task:
            if parts and collected_messages:
                last_msg = collected_messages[-1]
                if (
                    last_msg.get("role") == "assistant"
                    and turn_tracker.current_llm_invocation
                ):
                    last_parts = last_msg.get("parts", [])
                    last_parts.extend(parts)
                    last_msg["parts"] = last_parts
                else:
                    collected_messages.append(
                        {"role": "assistant", "parts": list(parts)}
                    )
            elif parts:
                collected_messages.append(
                    {"role": "assistant", "parts": list(parts)}
                )

    # Close an existing LLM turn before creating tool spans to keep tool spans
    # under the agent context and avoid leaking the LLM context into tools.
    if has_tool_calls and turn_tracker.current_llm_invocation:
        turn_tracker.close_llm_turn()

    _create_tool_spans_from_message(
        msg,
        handler,
        agent_invocation,
        active_task_stack,
        client_managed_runs,
        cwd=cwd,
    )


def _process_user_message(
    msg: Any,
    turn_tracker: "AssistantTurnTracker",
    handler: ExtendedTelemetryHandler,
    collected_messages: List[Dict[str, Any]],
    active_task_stack: List[Any],
    client_managed_runs: Dict[str, ExecuteToolInvocation],
) -> None:
    """Process UserMessage: close tool spans, collect message content, mark next LLM start."""
    turn_tracker.close_response_turn()
    user_parts: List[MessagePart] = []
    tool_parts: List[MessagePart] = []

    msg_tool_use_result = getattr(msg, "tool_use_result", None)

    if hasattr(msg, "content"):
        for block in msg.content:
            block_type = type(block).__name__

            if block_type == "ToolResultBlock":
                tool_use_id = getattr(block, "tool_use_id", None)
                if tool_use_id and tool_use_id in client_managed_runs:
                    tool_invocation = client_managed_runs.pop(tool_use_id)

                    # Set tool response
                    tool_content = getattr(block, "content", None)
                    # tool_use_result is on the UserMessage, not on ToolResultBlock!
                    tool_use_result = msg_tool_use_result
                    is_error_value = getattr(block, "is_error", None)
                    is_error = is_error_value is True

                    tool_invocation.tool_call_result = tool_content

                    # Check if this is a Task tool result - if so, close SubAgent FIRST
                    # BEFORE closing the Task tool span
                    # https://platform.claude.com/docs/en/agent-sdk/python#task
                    is_task_result = (
                        active_task_stack
                        and active_task_stack[-1]["tool_use_id"] == tool_use_id
                    )
                    if is_task_result:
                        task_entry = active_task_stack.pop()

                        # Extract information from tool_use_result (official Task tool output format)
                        if tool_use_result and isinstance(
                            tool_use_result, dict
                        ):
                            agent_id = tool_use_result.get("agentId")
                            if agent_id:
                                task_entry["subagent"].agent_id = agent_id

                            # Extract result for output_messages
                            content_blocks = tool_use_result.get("content")
                            if content_blocks and isinstance(
                                content_blocks, list
                            ):
                                # Convert content blocks to Text parts
                                text_parts = []
                                for content_block in content_blocks:
                                    if isinstance(content_block, dict):
                                        if content_block.get("type") == "text":
                                            text_content = content_block.get(
                                                "text"
                                            )
                                            if text_content:
                                                text_parts.append(
                                                    Text(content=text_content)
                                                )

                                if text_parts:
                                    task_entry[
                                        "subagent"
                                    ].output_messages.append(
                                        OutputMessage(
                                            role="assistant",
                                            parts=text_parts,
                                            finish_reason="stop",
                                        )
                                    )

                            # Extract usage from tool_use_result
                            # Always record usage info from official SDK, even if values are 0
                            usage = tool_use_result.get("usage")
                            if usage and isinstance(usage, dict):
                                if "input_tokens" in usage:
                                    task_entry[
                                        "subagent"
                                    ].input_tokens = usage["input_tokens"]
                                if "output_tokens" in usage:
                                    task_entry[
                                        "subagent"
                                    ].output_tokens = usage["output_tokens"]
                        else:
                            logger.warning(
                                f"[SubAgent] tool_use_result is not a dict: {type(tool_use_result)}, value: {tool_use_result}"
                            )

                        # Close SubAgent span first (detach SubAgent context)
                        # This restores context to Task Tool span level
                        try:
                            handler.stop_invoke_agent(task_entry["subagent"])
                        except Exception as e:
                            logger.warning(
                                f"Failed to close SubAgent span: {e}"
                            )

                    # Now close the tool span (Task or regular tool)
                    # For Task: this detaches Task Tool context, restoring to Agent context
                    if is_error:
                        error_msg = (
                            str(tool_content)
                            if tool_content
                            else "Tool execution error"
                        )
                        handler.fail_execute_tool(
                            tool_invocation,
                            Error(message=error_msg, type=RuntimeError),
                        )
                    else:
                        # Skill load: best-effort fallback to fill skill_name
                        # from the tool result if it wasn't captured at start.
                        if tool_invocation.tool_name == _SKILL_TOOL_NAME:
                            try:
                                _apply_skill_fallback(
                                    tool_invocation, tool_use_result
                                )
                            except Exception as e:
                                logger.warning(
                                    f"Failed to apply Skill metadata "
                                    f"fallback: {e}"
                                )
                        handler.stop_execute_tool(tool_invocation)

                if tool_use_id:
                    tool_parts.append(
                        ToolCallResponse(
                            id=tool_use_id,
                            response=tool_content if tool_content else "",
                        )
                    )

            elif block_type == "TextBlock":
                text_content = getattr(block, "text", "")
                if text_content:
                    user_parts.append(Text(content=text_content))

    # This ensures Task tool results are NOT filtered out
    is_inside_task = len(active_task_stack) > 0

    # Only add to collected_messages if not inside a Task
    if not is_inside_task:
        if user_parts:
            collected_messages.append({"role": "user", "parts": user_parts})

        if tool_parts:
            if collected_messages:
                last_msg = collected_messages[-1]
                if (
                    last_msg.get("role") == "tool"
                    and turn_tracker.current_llm_invocation
                ):
                    last_parts = last_msg.get("parts", [])
                    last_parts.extend(tool_parts)
                    last_msg["parts"] = last_parts
                else:
                    collected_messages.append(
                        {"role": "tool", "parts": tool_parts}
                    )
            else:
                collected_messages.append(
                    {"role": "tool", "parts": tool_parts}
                )
    # Always mark next LLM start when UserMessage arrives
    turn_tracker.mark_next_llm_start()


def _process_system_message(
    msg: Any,
    agent_invocation: InvokeAgentInvocation,
) -> tuple[Optional[str], Optional[str]]:
    """Process SystemMessage: extract session_id and cwd early in the stream.

    SystemMessage appears at the beginning of the message stream and contains
    the session_id and cwd in its data field. We extract them here so they are
    available for all subsequent spans (cwd is needed to locate project-level
    SKILL.md files for Skill tool telemetry).

    Returns ``(cwd, model)`` when present.
    """
    if hasattr(msg, "subtype") and msg.subtype == "init":
        if hasattr(msg, "data") and isinstance(msg.data, dict):
            session_id = msg.data.get("session_id")
            if session_id:
                _set_session_id(agent_invocation, session_id)
            cwd = msg.data.get("cwd")
            model = _normalize_model(msg.data.get("model"))
            if model:
                _apply_assistant_model(agent_invocation, model)
            return str(cwd) if cwd else None, model
    return None, None


def _process_stream_event_message(
    msg: Any,
    agent_invocation: InvokeAgentInvocation,
) -> None:
    """Process StreamEvent: extract session_id when streaming mode exposes it early."""
    session_id = getattr(msg, "session_id", None)
    if not session_id:
        event = getattr(msg, "event", None)
        if isinstance(event, dict):
            session_id = event.get("session_id")

    if not session_id:
        # Entry baggage is already applied when the agent invocation starts.
        return

    _set_session_id(agent_invocation, session_id)


def _process_result_message(
    msg: Any,
    agent_invocation: InvokeAgentInvocation,
    turn_tracker: "AssistantTurnTracker",
) -> None:
    """Process ResultMessage: update session_id (fallback), token usage, and close any open LLM turn."""

    result_model = _extract_model_from_result_message(msg)
    if result_model:
        _apply_assistant_model(agent_invocation, result_model)
        turn_tracker.apply_model(result_model)

    _set_session_id(agent_invocation, getattr(msg, "session_id", None))
    turn_tracker.set_session_id(agent_invocation.conversation_id)
    _update_token_usage(agent_invocation, turn_tracker, msg)

    if turn_tracker.current_llm_invocation:
        turn_tracker.close_llm_turn()


async def _process_agent_invocation_stream(
    wrapped_stream,
    handler: ExtendedTelemetryHandler,
    model: str,
    prompt: str,
    session_id: Optional[str] = None,
) -> Any:
    """Unified handler for processing agent invocation stream.

    Yields:
        Messages from the wrapped stream
    """
    agent_invocation = InvokeAgentInvocation(
        provider=infer_provider_from_base_url(),
        agent_name="claude-agent",
        request_model=model,
        conversation_id=None,
        input_messages=[
            InputMessage(role="user", parts=[Text(content=prompt)])
        ]
        if prompt
        else [],
    )
    _set_session_id(agent_invocation, session_id)

    handler.start_invoke_agent(agent_invocation)

    query_start_time = time.time()
    turn_tracker = AssistantTurnTracker(
        handler, query_start_time=query_start_time
    )

    collected_messages: List[Dict[str, Any]] = []

    # Stack to track active Task tool invocations
    # When a Task tool is created, it's pushed here
    # When its ToolResultBlock is received, it's popped
    active_task_stack: List[Any] = []
    client_managed_runs: Dict[str, ExecuteToolInvocation] = {}

    # cwd captured from SystemMessage.data.cwd, used to locate project-level
    # SKILL.md files for Skill tool telemetry.
    session_cwd: Optional[str] = None
    current_model = model
    agent_closed = False

    def close_agent_successfully() -> None:
        nonlocal agent_closed
        if not agent_closed:
            handler.stop_invoke_agent(agent_invocation)
            agent_closed = True

    def fail_agent(error: Error) -> None:
        nonlocal agent_closed
        if not agent_closed:
            handler.fail_invoke_agent(agent_invocation, error=error)
            agent_closed = True

    try:
        async for msg in wrapped_stream:
            msg_type = type(msg).__name__

            if msg_type == "SystemMessage":
                cwd, system_model = _process_system_message(
                    msg, agent_invocation
                )
                if cwd:
                    session_cwd = cwd
                if system_model and _is_unknown_model(current_model):
                    current_model = system_model
            elif msg_type == "StreamEvent":
                _process_stream_event_message(msg, agent_invocation)
            elif msg_type == "AssistantMessage":
                _process_assistant_message(
                    msg,
                    current_model,
                    prompt,
                    agent_invocation,
                    turn_tracker,
                    handler,
                    collected_messages,
                    active_task_stack,
                    client_managed_runs,
                    cwd=session_cwd,
                )
            elif msg_type == "UserMessage":
                _process_user_message(
                    msg,
                    turn_tracker,
                    handler,
                    collected_messages,
                    active_task_stack,
                    client_managed_runs,
                )
            elif msg_type == "ResultMessage":
                _process_result_message(msg, agent_invocation, turn_tracker)
                close_agent_successfully()

            yield msg

        close_agent_successfully()

    except BaseException as e:
        error_msg = str(e)
        error = Error(message=error_msg, type=type(e))
        if not agent_closed:
            turn_tracker.fail_llm_turn(error)
            if agent_invocation.span:
                agent_invocation.span.set_attribute(
                    "error.type", type(e).__name__
                )
                agent_invocation.span.set_attribute("error.message", error_msg)
            fail_agent(error)

        raise
    finally:
        turn_tracker.close()

        # Clean up any remaining Task spans in stack (shouldn't happen in normal flow)
        while active_task_stack:
            task_entry = active_task_stack.pop()
            logger.warning(
                f"Unclosed Task span at end of invocation: {task_entry['tool_use_id']}"
            )
            # Close SubAgent span if it exists
            try:
                handler.stop_invoke_agent(task_entry["subagent"])
            except Exception:
                # Span closure failure should not break the application
                pass

        _clear_client_managed_runs(handler, client_managed_runs)


class AssistantTurnTracker:
    """Track LLM invocations (assistant turns) in a Claude Agent conversation."""

    def __init__(
        self,
        handler: ExtendedTelemetryHandler,
        query_start_time: Optional[float] = None,
    ):
        self.handler = handler
        self.current_llm_invocation: Optional[LLMInvocation] = None
        self.last_closed_llm_invocation: Optional[LLMInvocation] = None
        self.next_llm_start_time: Optional[float] = query_start_time
        self.next_llm_start_monotonic = (
            default_timer() if query_start_time is not None else None
        )
        self.saw_response_id = False
        self.response_parent: Optional[InvokeAgentInvocation] = None
        self.response_usage: Dict[str, int] = {}

    def start_llm_turn(
        self,
        msg: Any,
        model: str,
        prompt: str,
        collected_messages: List[Dict[str, Any]],
        provider: str = "anthropic",
        message_arrival_time: Optional[float] = None,
        agent_invocation: Optional[InvokeAgentInvocation] = None,
        response_id: Optional[str] = None,
        message_arrival_monotonic: Optional[float] = None,
        response_parent: Optional[InvokeAgentInvocation] = None,
    ) -> LLMInvocation:
        """Start a new LLM invocation span with pre-recorded start time.

        Args:
            message_arrival_time: The time when the AssistantMessage arrived.
                If next_llm_start_time is set (from previous UserMessage), use that.
                Otherwise, use message_arrival_time or fall back to current time.
            agent_invocation: The parent agent invocation, used to extract conversation_id.
        """
        # Priority: next_llm_start_time > message_arrival_time > current time
        start_time = (
            self.next_llm_start_time or message_arrival_time or time.time()
        )

        self.close_llm_turn()
        start_monotonic = (
            self.next_llm_start_monotonic or message_arrival_monotonic
        )
        self.next_llm_start_time = None
        self.next_llm_start_monotonic = None

        input_messages = []

        if prompt:
            input_messages.append(
                InputMessage(role="user", parts=[Text(content=prompt)])
            )

        for hist_msg in collected_messages:
            role = hist_msg.get("role", "user")

            if "parts" in hist_msg:
                parts = hist_msg["parts"]
                if parts:
                    input_messages.append(
                        InputMessage(
                            role=role,
                            parts=list(parts) if response_id else parts,
                        )
                    )
            elif "content" in hist_msg:
                content = hist_msg["content"]
                if isinstance(content, str) and content:
                    input_messages.append(
                        InputMessage(role=role, parts=[Text(content=content)])
                    )

        llm_invocation = LLMInvocation(
            provider=provider,
            request_model=model,
            input_messages=input_messages,
            response_id=response_id,
        )

        # Add conversation_id (session_id) to LLM span attributes
        # This is a custom extension beyond standard GenAI semantic conventions
        if agent_invocation and agent_invocation.conversation_id:
            _set_llm_session_id(
                llm_invocation, agent_invocation.conversation_id
            )

        if response_id:
            self.saw_response_id = True
            parent_context = (
                set_span_in_context(response_parent.span)
                if response_parent and response_parent.span
                else None
            )
            self.handler.start_llm(llm_invocation, context=parent_context)
            if start_monotonic is not None:
                llm_invocation.monotonic_start_s = start_monotonic
            # Keep collecting fragments without making the chat span current
            # for SDK consumers or tool execution.
            self.handler.detach_llm_context(llm_invocation)
        else:
            self.handler.start_llm(llm_invocation)
        # TODO(telemetry): Use public API for setting span start time
        if llm_invocation.span and start_time:
            start_time_ns = int(start_time * 1_000_000_000)
            try:
                if hasattr(llm_invocation.span, "_start_time"):
                    setattr(llm_invocation.span, "_start_time", start_time_ns)
            except Exception as e:
                logger.warning(f"Failed to set span start time: {e}")

        self.current_llm_invocation = llm_invocation
        return llm_invocation

    def add_assistant_output(
        self, parts: List[Any], finish_reason: str = "stop"
    ) -> None:
        """Add output message parts to current LLM invocation."""
        if not self.current_llm_invocation or not parts:
            return

        output_msg = OutputMessage(
            role="assistant", parts=list(parts), finish_reason=finish_reason
        )
        self.current_llm_invocation.output_messages.append(output_msg)

    def mark_next_llm_start(self) -> None:
        """Mark the start time for the next LLM invocation."""
        self.next_llm_start_time = time.time()
        self.next_llm_start_monotonic = default_timer()

    def update_usage(
        self, input_tokens: Optional[int], output_tokens: Optional[int]
    ) -> None:
        """Update token usage for current or last closed LLM invocation."""
        target_invocation = (
            self.current_llm_invocation or self.last_closed_llm_invocation
        )
        if not target_invocation:
            return

        if input_tokens is not None:
            target_invocation.input_tokens = input_tokens
        if output_tokens is not None:
            target_invocation.output_tokens = output_tokens

    def set_session_id(self, session_id: Optional[str]) -> None:
        """Update the open LLM invocation with a late session id."""
        target_invocation = self.current_llm_invocation
        if target_invocation:
            _set_llm_session_id(target_invocation, session_id)

    def apply_model(self, model: str) -> None:
        """Update an open or recently closed LLM invocation model if unknown."""
        target_invocation = (
            self.current_llm_invocation or self.last_closed_llm_invocation
        )
        if (
            target_invocation
            and _is_unknown_model(target_invocation.request_model)
            and not _is_unknown_model(model)
        ):
            target_invocation.request_model = model

    def close_response_turn(self) -> None:
        """Finalize an identified response before processing a non-fragment."""
        if (
            self.current_llm_invocation
            and self.current_llm_invocation.response_id
        ):
            self.close_llm_turn()

    def close_llm_turn(self) -> None:
        """Close the current LLM invocation span."""
        if self.current_llm_invocation:
            self.handler.stop_llm(self.current_llm_invocation)
            self.last_closed_llm_invocation = self.current_llm_invocation
            self.current_llm_invocation = None

    def fail_llm_turn(self, error: Error) -> None:
        """Fail the current LLM invocation span."""
        if self.current_llm_invocation:
            self.handler.fail_llm(self.current_llm_invocation, error)
            self.last_closed_llm_invocation = self.current_llm_invocation
            self.current_llm_invocation = None

    def close(self) -> None:
        """Close any open LLM invocation (cleanup fallback)."""
        if self.current_llm_invocation:
            self.handler.stop_llm(self.current_llm_invocation)
            self.current_llm_invocation = None


def wrap_claude_client_init(wrapped, instance, args, kwargs, handler=None):
    """Wrapper for ClaudeSDKClient.__init__ to inject tracing hooks."""
    if handler is None:
        logger.warning("Handler not provided, skipping instrumentation")
        return wrapped(*args, **kwargs)

    result = wrapped(*args, **kwargs)

    instance._otel_handler = handler
    instance._otel_prompt = None
    instance._otel_session_id = None

    return result


def wrap_claude_client_query(wrapped, instance, args, kwargs, handler=None):
    """Wrapper for ClaudeSDKClient.query to capture prompt."""
    if hasattr(instance, "_otel_prompt"):
        instance._otel_prompt = str(
            kwargs.get("prompt") or (args[0] if args else "")
        )
        session_id = kwargs.get("session_id")
        if session_id is None and len(args) > 1:
            session_id = args[1]
        instance._otel_session_id = session_id

    return wrapped(*args, **kwargs)


async def wrap_claude_client_receive_response(
    wrapped, instance, args, kwargs, handler=None
):
    """Wrapper for ClaudeSDKClient.receive_response to trace agent invocation."""
    if handler is None:
        handler = getattr(instance, "_otel_handler", None)

    if handler is None:
        logger.warning("Handler not available, skipping instrumentation")
        async for msg in wrapped(*args, **kwargs):
            yield msg
        return

    prompt = getattr(instance, "_otel_prompt", "") or ""
    model = "unknown"
    if hasattr(instance, "options") and instance.options:
        model = get_model_from_options_or_env(instance.options)

    async for msg in _process_agent_invocation_stream(
        wrapped(*args, **kwargs),
        handler=handler,
        model=model,
        prompt=prompt,
        session_id=getattr(instance, "_otel_session_id", None),
    ):
        yield msg


async def wrap_query(wrapped, instance, args, kwargs, handler=None):
    """Wrapper for claude_agent_sdk.query() standalone function."""
    if handler is None:
        logger.warning("Handler not provided, skipping instrumentation")
        async for message in wrapped(*args, **kwargs):
            yield message
        return

    prompt = kwargs.get("prompt") or (args[0] if args else "")
    options = kwargs.get("options")

    model = get_model_from_options_or_env(options)
    prompt_str = str(prompt) if isinstance(prompt, str) else ""
    session_id = getattr(options, "resume", None) if options else None

    async for message in _process_agent_invocation_stream(
        wrapped(*args, **kwargs),
        handler=handler,
        model=model,
        prompt=prompt_str,
        session_id=session_id,
    ):
        yield message
