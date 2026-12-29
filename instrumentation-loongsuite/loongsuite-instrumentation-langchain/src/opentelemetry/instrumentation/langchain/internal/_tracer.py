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

"""
LoongSuite LangChain Tracer — data extraction phase.

Extends ``langchain_core.tracers.base.BaseTracer`` and overrides the
fine-grained ``_on_*`` hooks to extract telemetry data from LangChain
``Run`` objects and emit OpenTelemetry spans via ``util-genai``.

Context propagation follows the Robin/OpenLLMetry pattern: parent-child
span relationships are established by passing ``context`` explicitly to
``start_span`` / ``handler.start_*``, rather than using hazardous
``context_api.attach`` / ``detach`` in a callback system.

The only exception is Chain spans: they use ``attach``/``detach`` so that
non-LangChain child operations (e.g. HTTP calls) nest correctly.

Run type → handler mapping
--------------------------
* **LLM / chat_model** → ``handler.start_llm`` / ``stop_llm`` / ``fail_llm``
* **Chain (Agent)**     → ``handler.start_invoke_agent`` / …
* **Chain (generic)**   → direct span creation (no ``util-genai``)
* **Tool**              → ``handler.start_execute_tool`` / …
* **Retriever**         → ``handler.start_retrieval`` / …
"""

from __future__ import annotations

import logging
import timeit
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Literal, Optional
from uuid import UUID

from langchain_core.tracers.base import BaseTracer
from langchain_core.tracers.schemas import Run

from opentelemetry import baggage
from opentelemetry import context as otel_context
from opentelemetry.context import Context
from opentelemetry.instrumentation.langchain.internal._agent_semantics import (
    DEERFLOW_FRAMEWORK,
    get_agent_semantics,
)
from opentelemetry.instrumentation.langchain.internal._utils import (
    DEEPAGENTS_REACT_STEP_NODE,
    LANGGRAPH_REACT_STEP_NODE,
    _documents_to_retrieval_documents,
    _extract_finish_reasons,
    _extract_invocation_params,
    _extract_llm_input_messages,
    _extract_llm_output_messages,
    _extract_model_name,
    _extract_provider,
    _extract_response_model,
    _extract_token_usage,
    _extract_tool_definitions,
    _has_deepagents_metadata,
    _has_langgraph_react_metadata,
    _is_agent_run,
    _safe_json,
)
from opentelemetry.instrumentation.langchain.internal.semconv import (
    GEN_AI_OPERATION_NAME,
    GEN_AI_SPAN_KIND,
    INPUT_VALUE,
    OUTPUT_VALUE,
)
from opentelemetry.instrumentation.langchain.version import __version__
from opentelemetry.trace import (
    Span,
    SpanKind,
    StatusCode,
    get_tracer,
    set_span_in_context,
)
from opentelemetry.util.genai import content, utils
from opentelemetry.util.genai.extended_handler import ExtendedTelemetryHandler
from opentelemetry.util.genai.extended_types import (
    ExecuteToolInvocation,
    InvokeAgentInvocation,
    ReactStepInvocation,
    RetrievalInvocation,
)
from opentelemetry.util.genai.handler import _safe_detach
from opentelemetry.util.genai.types import (
    Error,
    InputMessage,
    LLMInvocation,
    OutputMessage,
    Text,
    ToolCall,
)
from opentelemetry.util.genai.utils import (
    ContentCapturingMode,
    get_content_capturing_mode,
    is_experimental_mode,
)

logger = logging.getLogger(__name__)

_SPAN_CAPTURE_MODES = (
    ContentCapturingMode.SPAN_ONLY,
    ContentCapturingMode.SPAN_AND_EVENT,
)
_tool_inputs: ContextVar[dict[str, Any] | None] = ContextVar(
    "langchain_tool_inputs", default=None
)

# ---------------------------------------------------------------------------
# _RunData — per-run bookkeeping
# ---------------------------------------------------------------------------
RunKind = Literal["llm", "agent", "chain", "tool", "retriever", "react_step"]


@dataclass
class _RunData:
    run_kind: RunKind
    span: Span | None = None
    context: Context | None = None
    invocation: Any = None
    context_token: object | None = None  # only used for Chain attach/detach
    # Agent run only: ReAct Step state
    react_round: int = 0
    active_step: "_RunData | None" = None
    original_context: Context | None = None
    is_langgraph_react: bool = False
    inside_langgraph_react: bool = False
    is_deepagents_react: bool = False
    inside_deepagents_react: bool = False
    agent_framework: str | None = None
    agent_step_node: str | None = None
    inside_agent_framework: str | None = None
    inside_agent_step_node: str | None = None
    deepagents_skills_by_path: dict[str, dict[str, Any]] = field(
        default_factory=dict
    )


def _should_capture_chain_content() -> bool:
    """Check if chain input/output content should be recorded."""
    try:
        if not is_experimental_mode():
            return False
        return get_content_capturing_mode() in _SPAN_CAPTURE_MODES
    except ValueError:
        logger.debug(
            "Content capturing mode check failed (experimental mode or mode value)",
            exc_info=True,
        )
        return False


def _extract_tool_call_arguments(
    inputs: Any, callback_inputs: dict[str, Any] | None = None
) -> Any:
    """Prefer structured callback arguments over a possibly wrapped run input."""
    if isinstance(callback_inputs, dict):
        if not utils.is_experimental_mode():
            return None
        try:
            if utils.get_content_capturing_mode() not in _SPAN_CAPTURE_MODES:
                return None
            return utils.gen_ai_json_dumps(callback_inputs)
        except (TypeError, ValueError, RecursionError):
            # An unsupported argument must not prevent recording the result.
            return None

    if not isinstance(inputs, dict):
        return inputs if inputs is not None else ""
    if len(inputs) == 1 and "input" in inputs:
        return inputs["input"]
    if len(inputs) == 1 and "query" in inputs:
        return inputs["query"]
    return dict(inputs) if inputs else ""


def _extract_deepagents_skills_metadata(
    outputs: Any,
) -> list[dict[str, Any]] | None:
    """Extract SkillsMiddleware output across observed LangChain shapes."""
    if not isinstance(outputs, dict):
        return None

    candidates = [outputs.get("skills_metadata")]
    output = outputs.get("output")
    if isinstance(output, dict):
        candidates.append(output.get("skills_metadata"))

    for candidate in candidates:
        if isinstance(candidate, list):
            return [dict(item) for item in candidate if isinstance(item, dict)]
    return None


# ---------------------------------------------------------------------------
# LoongsuiteTracer
# ---------------------------------------------------------------------------


class LoongsuiteTracer(BaseTracer):
    """LangChain tracer that emits OpenTelemetry spans via util-genai.

    Context propagation is done explicitly — parent-child relationships
    are established by passing the stored ``Context`` of the parent run
    to ``handler.start_*(…, context=parent_ctx)`` or to
    ``tracer.start_span(…, context=parent_ctx)``.

    Chain spans are the sole exception: they ``attach``/``detach`` the
    context so that non-LangChain child operations nest correctly.

    All access to ``self._runs`` is protected by an ``RLock`` because
    LangChain callbacks may be fired from different threads.
    """

    def __init__(
        self,
        handler: ExtendedTelemetryHandler,
        tracer_provider: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(_schema_format="original+chat", **kwargs)
        # We need run callback inline so that propagate the context correctly.
        self.run_inline = True
        self._handler = handler
        self._tracer = get_tracer(
            __name__,
            __version__,
            tracer_provider=tracer_provider,
        )
        self._runs: dict[UUID, _RunData] = {}
        self._lock = RLock()
        # Don't use super().run_map because it will lead to unexpected behavior when multiple tracers are used.
        self.run_map = dict(self.run_map)
        self.run_map_lock = RLock()

    def _persist_run(self, run: Run) -> None:
        pass

    # ------------------------------------------------------------------
    # Context helper
    # ------------------------------------------------------------------

    def _get_parent_context(self, run: Run) -> Context | None:
        """Return the stored context of the parent run, or *None*."""
        parent_id = getattr(run, "parent_run_id", None)
        if parent_id:
            with self._lock:
                rd = self._runs.get(parent_id)
            if rd is not None:
                return rd.context
        return None

    # ------------------------------------------------------------------
    # _start_trace / _end_trace
    # ------------------------------------------------------------------
    # We maintain only run_map (required for _complete_* / _errored_* to find
    # the run). We do NOT call super() to avoid parent's order_map accumulation
    # and unexpected behavior when multiple tracers are used.

    def _start_trace(self, run: Run) -> None:
        with self.run_map_lock:
            self.run_map[str(run.id)] = run

    def _end_trace(self, run: Run) -> None:
        with self.run_map_lock:
            self.run_map.pop(str(run.id), None)

    # ------------------------------------------------------------------
    # TTFT (Time To First Token) — streaming support
    # ------------------------------------------------------------------

    def on_llm_new_token(  # type: ignore[override]
        self,
        token: str,
        *,
        chunk: Optional[Any] = None,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        **kwargs: Any,
    ) -> Run | None:
        """Record the first-token timestamp for TTFT calculation."""
        with self._lock:
            rd = self._runs.get(run_id)
        if (
            rd is not None
            and rd.run_kind == "llm"
            and rd.invocation is not None
        ):
            inv: LLMInvocation = rd.invocation
            if inv.monotonic_first_token_s is None:
                inv.monotonic_first_token_s = timeit.default_timer()
        return None

    # ------------------------------------------------------------------
    # LLM hooks
    # ------------------------------------------------------------------

    def _on_llm_start(self, run: Run) -> None:
        self._handle_llm_start(run)

    def _on_chat_model_start(self, run: Run) -> None:
        self._handle_llm_start(run)

    def _handle_llm_start(self, run: Run) -> None:
        try:
            parent_ctx = self._get_parent_context(run)
            params = _extract_invocation_params(run)
            invocation = LLMInvocation(
                request_model=_extract_model_name(run) or run.name or "",
                provider=_extract_provider(run),
                input_messages=_extract_llm_input_messages(run),
                temperature=params.get("temperature"),
                top_p=params.get("top_p"),
                max_tokens=params.get("max_tokens")
                or params.get("max_output_tokens"),
            )
            tool_defs = _extract_tool_definitions(run)
            if tool_defs:
                invocation.tool_definitions = tool_defs
            self._handler.start_llm(invocation, context=parent_ctx)
            rd = _RunData(
                run_kind="llm",
                span=invocation.span,
                context=otel_context.get_current()
                if invocation.span
                else None,
                invocation=invocation,
            )
            with self._lock:
                self._runs[run.id] = rd
        except Exception:
            logger.debug("Failed to start LLM span", exc_info=True)

    def _on_llm_end(self, run: Run) -> None:
        with self._lock:
            rd = self._runs.pop(run.id, None)
        if rd is None or rd.run_kind != "llm":
            return
        try:
            inv: LLMInvocation = rd.invocation
            inv.output_messages = _extract_llm_output_messages(run)
            (
                inv.input_tokens,
                inv.output_tokens,
                inv.usage_cache_read_input_tokens,
                inv.usage_cache_creation_input_tokens,
            ) = _extract_token_usage(run)
            inv.finish_reasons = _extract_finish_reasons(run)
            inv.response_model_name = _extract_response_model(run)
            self._handler.stop_llm(inv)
        except Exception:
            logger.debug("Failed to stop LLM span", exc_info=True)

    def _on_llm_error(self, run: Run) -> None:
        with self._lock:
            rd = self._runs.pop(run.id, None)
        if rd is None or rd.run_kind != "llm":
            return
        try:
            err_str = getattr(run, "error", None) or "Unknown error"
            self._handler.fail_llm(
                rd.invocation,
                Error(message=str(err_str), type=Exception),
            )
        except Exception:
            logger.debug("Failed to fail LLM span", exc_info=True)

    # ------------------------------------------------------------------
    # Chain / Agent hooks
    # ------------------------------------------------------------------

    def _on_chain_start(self, run: Run) -> None:
        try:
            if _is_agent_run(run):
                self._start_agent(run)
            elif get_agent_semantics(run) is not None:
                self._handle_semantic_agent_chain_start(run)
            elif _has_langgraph_react_metadata(
                run
            ) or _has_deepagents_metadata(run):
                self._handle_react_chain_start(run)
            else:
                self._start_chain(run)
        except Exception:
            logger.debug("Failed to start Chain/Agent span", exc_info=True)

    def _handle_semantic_agent_chain_start(self, run: Run) -> None:
        """Route an opt-in graph carrying explicit agent semantics."""

        parent_id = getattr(run, "parent_run_id", None)
        with self._lock:
            parent_rd = self._runs.get(parent_id) if parent_id else None

        inside = parent_rd is not None and (
            parent_rd.agent_framework is not None
            or parent_rd.inside_agent_framework is not None
        )
        if inside:
            if parent_rd is not None and parent_rd.agent_framework is not None:
                self._maybe_enter_semantic_agent_step(run)
            self._start_chain(run)
        else:
            self._start_agent(run)

    def _handle_react_chain_start(self, run: Run) -> None:
        """Route a chain start that carries LoongSuite ReAct metadata.

        Because ``config["metadata"]`` propagates to child callbacks,
        both the graph-level run and its child nodes carry the flag.
        We disambiguate by checking whether any ancestor is a marked
        ReAct-style agent or inside one:

        * **Inside marked agent** → child node (chain span, with possible
          ReAct step transition).
        * **Otherwise** → top-level graph → create Agent span.
        """
        parent_id = getattr(run, "parent_run_id", None)
        with self._lock:
            parent_rd = self._runs.get(parent_id) if parent_id else None

        inside = parent_rd is not None and (
            parent_rd.is_langgraph_react
            or parent_rd.inside_langgraph_react
            or parent_rd.is_deepagents_react
            or parent_rd.inside_deepagents_react
        )

        if inside:
            if parent_rd is not None and parent_rd.is_deepagents_react:
                self._maybe_enter_deepagents_react_step(run)
            elif parent_rd is not None and parent_rd.is_langgraph_react:
                self._maybe_enter_langgraph_react_step(run)
            self._start_chain(run)
        else:
            self._start_agent(run)

    def _resolve_agent_name(self, run: Run) -> str:
        """Pick a meaningful name for a LangGraph-based agent.

        When the inner graph uses the default name ``"LangGraph"`` and is
        invoked as a node inside an outer graph, the parent node's name
        (e.g. ``"product_agent"``) is far more descriptive.  We prefer it
        over the generic default.
        """
        name = run.name or ""
        agent_semantics = get_agent_semantics(run)
        if (
            agent_semantics is not None
            and agent_semantics[0] == DEERFLOW_FRAMEWORK
        ):
            if name not in {"", "LangGraph", "default"}:
                return "lead-agent" if name == "lead_agent" else name

            metadata = getattr(run, "metadata", None) or {}
            for key in ("_loongsuite_agent_name", "agent_name"):
                value = metadata.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

            tags = getattr(run, "tags", None) or []
            for tag in tags:
                if isinstance(tag, str) and tag.startswith("subagent:"):
                    return tag

            trace_name = metadata.get("langfuse_trace_name")
            if isinstance(trace_name, str) and trace_name.strip():
                return trace_name.strip()

            baggage_name = baggage.get_baggage("gen_ai.agent.name")
            if isinstance(baggage_name, str) and baggage_name.strip():
                return baggage_name.strip()
            return "lead-agent"

        if not _has_langgraph_react_metadata(run) or name != "LangGraph":
            return name

        parent_id = getattr(run, "parent_run_id", None)
        if not parent_id:
            return name

        with self._lock:
            parent_rd = self._runs.get(parent_id)
        if parent_rd is None or parent_rd.run_kind != "chain":
            return name

        span = parent_rd.span
        if span is None:
            return name

        parent_span_name: str = span.name
        if parent_span_name.startswith("chain "):
            return parent_span_name[len("chain ") :]
        return name

    def _start_agent(self, run: Run) -> None:
        parent_ctx = self._get_parent_context(run)
        inputs = getattr(run, "inputs", None) or {}
        input_messages: list[InputMessage] = []

        # AgentExecutor format: {"input": "...", "query": "..."}
        input_val = inputs.get("input") or inputs.get("query") or ""
        if isinstance(input_val, str) and input_val:
            input_messages.append(
                InputMessage(role="user", parts=[Text(content=input_val)])
            )

        # LangGraph format: {"messages": [...]}
        if not input_messages:
            raw_messages = inputs.get("messages")
            if raw_messages and isinstance(raw_messages, list):
                for msg in raw_messages:
                    converted = _extract_langgraph_input_message(msg)
                    if converted:
                        input_messages.append(converted)

        agent_name = self._resolve_agent_name(run)

        invocation = InvokeAgentInvocation(
            provider="langchain",
            agent_name=agent_name,
            input_messages=input_messages,
        )
        agent_semantics = get_agent_semantics(run)
        if agent_semantics is not None:
            invocation.attributes["gen_ai.framework"] = agent_semantics[0]
        self._handler.start_invoke_agent(invocation, context=parent_ctx)
        rd = _RunData(
            run_kind="agent",
            span=invocation.span,
            context=otel_context.get_current() if invocation.span else None,
            invocation=invocation,
            is_langgraph_react=_has_langgraph_react_metadata(run),
            is_deepagents_react=_has_deepagents_metadata(run),
            agent_framework=(agent_semantics[0] if agent_semantics else None),
            agent_step_node=(agent_semantics[1] if agent_semantics else None),
        )
        with self._lock:
            self._runs[run.id] = rd

    def _start_chain(self, run: Run) -> None:
        parent_ctx = self._get_parent_context(run)
        span = self._tracer.start_span(
            name=f"chain {run.name}",
            kind=SpanKind.INTERNAL,
            context=parent_ctx,
        )

        span.set_attribute(GEN_AI_OPERATION_NAME, "chain")
        span.set_attribute(GEN_AI_SPAN_KIND, "CHAIN")
        if _should_capture_chain_content():
            inputs = getattr(run, "inputs", None) or {}
            span.set_attribute(INPUT_VALUE, _safe_json(inputs))

        # Attach chain span context so non-LangChain children nest correctly.
        current_context = (
            parent_ctx
            if parent_ctx is not None
            else otel_context.get_current()
        )
        ctx = set_span_in_context(span, current_context)
        token = otel_context.attach(ctx)

        # Propagate framework-specific agent context from parent so that
        # grandchildren of the graph are also recognised as internal.
        inside_lg = False
        inside_deepagents = False
        inside_agent_framework = None
        inside_agent_step_node = None
        deepagents_skills_by_path: dict[str, dict[str, Any]] = {}
        parent_id = getattr(run, "parent_run_id", None)
        if parent_id:
            with self._lock:
                p = self._runs.get(parent_id)
            if p is not None:
                inside_lg = p.is_langgraph_react or p.inside_langgraph_react
                inside_deepagents = (
                    p.is_deepagents_react or p.inside_deepagents_react
                )
                inside_agent_framework = (
                    p.agent_framework or p.inside_agent_framework
                )
                inside_agent_step_node = (
                    p.agent_step_node or p.inside_agent_step_node
                )
                deepagents_skills_by_path = dict(p.deepagents_skills_by_path)

        rd = _RunData(
            run_kind="chain",
            span=span,
            context=ctx,
            context_token=token,
            inside_langgraph_react=inside_lg,
            inside_deepagents_react=inside_deepagents,
            inside_agent_framework=inside_agent_framework,
            inside_agent_step_node=inside_agent_step_node,
            deepagents_skills_by_path=deepagents_skills_by_path,
        )
        with self._lock:
            self._runs[run.id] = rd

    def _on_chain_end(self, run: Run) -> None:
        with self._lock:
            rd = self._runs.pop(run.id, None)
        if rd is None:
            return
        try:
            self._record_deepagents_skill_metadata(run)
            if rd.run_kind == "agent":
                self._stop_agent(run, rd)
            elif rd.run_kind == "chain":
                self._stop_chain(run, rd)
        except Exception:
            logger.debug("Failed to stop Chain/Agent span", exc_info=True)

    def _stop_agent(self, run: Run, rd: _RunData) -> None:
        # End last ReAct step if still active.
        # Cannot use _exit_react_step here because rd has already been
        # popped from self._runs by _on_chain_end.
        if rd.active_step is not None:
            step_inv: ReactStepInvocation = rd.active_step.invocation
            step_inv.finish_reason = "stop"
            self._handler.stop_react_step(step_inv)
            rd.active_step = None

        inv: InvokeAgentInvocation = rd.invocation
        outputs = getattr(run, "outputs", None) or {}

        # AgentExecutor format
        output_val = outputs.get("output") or outputs.get("result") or ""
        if isinstance(output_val, str) and output_val:
            inv.output_messages = [
                OutputMessage(
                    role="assistant",
                    parts=[Text(content=output_val)],
                    finish_reason="stop",
                )
            ]

        # LangGraph format: {"messages": [...]}
        if not inv.output_messages:
            raw_messages = outputs.get("messages")
            if raw_messages and isinstance(raw_messages, list):
                last_msg = raw_messages[-1]
                content = _extract_message_content(last_msg)
                if content:
                    inv.output_messages = [
                        OutputMessage(
                            role="assistant",
                            parts=[Text(content=content)],
                            finish_reason="stop",
                        )
                    ]

        self._handler.stop_invoke_agent(inv)

    def _stop_chain(self, run: Run, rd: _RunData) -> None:
        span = rd.span
        if span is None:
            return
        if _should_capture_chain_content():
            outputs = getattr(run, "outputs", None) or {}
            span.set_attribute(OUTPUT_VALUE, _safe_json(outputs))
        span.end()
        _safe_detach(rd.context_token)

    def _on_chain_error(self, run: Run) -> None:
        with self._lock:
            rd = self._runs.pop(run.id, None)
        if rd is None:
            return
        try:
            err_str = getattr(run, "error", None) or "Unknown error"
            if rd.run_kind == "agent":
                # Fail active step directly (rd already popped from _runs).
                if rd.active_step is not None:
                    step_inv = rd.active_step.invocation
                    self._handler.fail_react_step(
                        step_inv,
                        Error(message=str(err_str), type=Exception),
                    )
                    rd.active_step = None
                self._handler.fail_invoke_agent(
                    rd.invocation,
                    Error(message=str(err_str), type=Exception),
                )
            elif rd.run_kind == "chain":
                span = rd.span
                if span is not None:
                    span.set_status(StatusCode.ERROR, str(err_str))
                    span.record_exception(Exception(str(err_str)))
                    span.end()
                _safe_detach(rd.context_token)
        except Exception:
            logger.debug("Failed to fail Chain/Agent span", exc_info=True)

    # ------------------------------------------------------------------
    # Tool hooks
    # ------------------------------------------------------------------

    def on_tool_start(self, *args: Any, **kwargs: Any) -> Run:
        # Older tracers stringify dicts in Run.inputs. Even newer tracers wrap
        # text as {"input": text}, which can also be a real tool argument.
        token = _tool_inputs.set(kwargs.get("inputs"))
        try:
            return super().on_tool_start(*args, **kwargs)
        finally:
            _tool_inputs.reset(token)

    def _on_tool_start(self, run: Run) -> None:
        try:
            parent_ctx = self._get_parent_context(run)
            tool_call_arguments = _extract_tool_call_arguments(
                getattr(run, "inputs", None), _tool_inputs.get()
            )
            extra = getattr(run, "extra", None) or {}
            tool_call_id = extra.get("tool_call_id")
            invocation = ExecuteToolInvocation(
                tool_name=run.name or "unknown_tool",
                tool_call_arguments=tool_call_arguments,
                tool_call_id=tool_call_id,
                tool_type="function",
            )
            self._apply_deepagents_skill_attributes(run, invocation)
            self._handler.start_execute_tool(invocation, context=parent_ctx)
            rd = _RunData(
                run_kind="tool",
                span=invocation.span,
                context=otel_context.get_current()
                if invocation.span
                else None,
                invocation=invocation,
            )
            with self._lock:
                self._runs[run.id] = rd
        except Exception:
            logger.debug("Failed to start Tool span", exc_info=True)

    def _on_tool_end(self, run: Run) -> None:
        with self._lock:
            rd = self._runs.pop(run.id, None)
        if rd is None or rd.run_kind != "tool":
            return
        try:
            inv: ExecuteToolInvocation = rd.invocation
            outputs = getattr(run, "outputs", None) or {}
            legacy = content.get_content_length_limit() is None
            if legacy or content.captures_span_content():
                output = outputs.get("output")
                if legacy and output is None:
                    output = ""
                output = getattr(output, "content", output)
                if legacy and not isinstance(output, str):
                    output = _safe_json(output)
                inv.tool_call_result = output
            self._handler.stop_execute_tool(inv)
        except Exception:
            logger.debug("Failed to stop Tool span", exc_info=True)

    def _on_tool_error(self, run: Run) -> None:
        with self._lock:
            rd = self._runs.pop(run.id, None)
        if rd is None or rd.run_kind != "tool":
            return
        try:
            err_str = getattr(run, "error", None) or "Unknown error"
            self._handler.fail_execute_tool(
                rd.invocation,
                Error(message=str(err_str), type=Exception),
            )
        except Exception:
            logger.debug("Failed to fail Tool span", exc_info=True)

    # ------------------------------------------------------------------
    # Retriever hooks
    # ------------------------------------------------------------------

    def _on_retriever_start(self, run: Run) -> None:
        try:
            parent_ctx = self._get_parent_context(run)
            inputs = getattr(run, "inputs", None) or {}
            query = inputs.get("query") or ""

            invocation = RetrievalInvocation(query=query)
            self._handler.start_retrieval(invocation, context=parent_ctx)
            rd = _RunData(
                run_kind="retriever",
                span=invocation.span,
                context=otel_context.get_current()
                if invocation.span
                else None,
                invocation=invocation,
            )
            with self._lock:
                self._runs[run.id] = rd
        except Exception:
            logger.debug("Failed to start Retriever span", exc_info=True)

    def _on_retriever_end(self, run: Run) -> None:
        with self._lock:
            rd = self._runs.pop(run.id, None)
        if rd is None or rd.run_kind != "retriever":
            return
        try:
            inv: RetrievalInvocation = rd.invocation
            outputs = getattr(run, "outputs", None) or {}
            documents = outputs.get("documents") or []
            if documents:
                inv.documents = _documents_to_retrieval_documents(documents)
            self._handler.stop_retrieval(inv)
        except Exception:
            logger.debug("Failed to stop Retriever span", exc_info=True)

    def _on_retriever_error(self, run: Run) -> None:
        with self._lock:
            rd = self._runs.pop(run.id, None)
        if rd is None or rd.run_kind != "retriever":
            return
        try:
            err_str = getattr(run, "error", None) or "Unknown error"
            self._handler.fail_retrieval(
                rd.invocation,
                Error(message=str(err_str), type=Exception),
            )
        except Exception:
            logger.debug("Failed to fail Retriever span", exc_info=True)

    # ------------------------------------------------------------------
    # Agent STEP — callback-based detection
    # ------------------------------------------------------------------

    def _maybe_enter_semantic_agent_step(self, run: Run) -> None:
        """Start a STEP for the opt-in graph's direct decision node.

        Must be called **before** ``_start_chain`` so that the chain span
        is parented under the step span.
        """
        parent_id = getattr(run, "parent_run_id", None)
        if not parent_id:
            return

        with self._lock:
            parent_rd = self._runs.get(parent_id)
        if parent_rd is None or parent_rd.agent_framework is None:
            return

        chain_name = getattr(run, "name", "") or ""
        if chain_name != parent_rd.agent_step_node:
            return

        # End previous step (it had tool_calls since another round started)
        if parent_rd.active_step is not None:
            self._exit_react_step(parent_id, "tool_calls")

        self._enter_react_step(parent_id)

    def _maybe_enter_langgraph_react_step(self, run: Run) -> None:
        """Start a ReAct STEP for a direct LangGraph ``agent`` node."""
        parent_id = getattr(run, "parent_run_id", None)
        if not parent_id:
            return

        with self._lock:
            parent_rd = self._runs.get(parent_id)
        if parent_rd is None or not parent_rd.is_langgraph_react:
            return

        chain_name = getattr(run, "name", "") or ""
        if chain_name != LANGGRAPH_REACT_STEP_NODE:
            return

        if parent_rd.active_step is not None:
            self._exit_react_step(parent_id, "tool_calls")

        self._enter_react_step(parent_id)

    def _maybe_enter_deepagents_react_step(self, run: Run) -> None:
        """Start a ReAct STEP for a direct DeepAgents ``model`` node."""
        parent_id = getattr(run, "parent_run_id", None)
        if not parent_id:
            return

        with self._lock:
            parent_rd = self._runs.get(parent_id)
        if parent_rd is None or not parent_rd.is_deepagents_react:
            return

        chain_name = getattr(run, "name", "") or ""
        if chain_name != DEEPAGENTS_REACT_STEP_NODE:
            return

        if parent_rd.active_step is not None:
            self._exit_react_step(parent_id, "tool_calls")

        self._enter_react_step(parent_id)

    # ------------------------------------------------------------------
    # ReAct Step — called from patch wrapper or callback detection
    # ------------------------------------------------------------------

    def _enter_react_step(self, agent_run_id: UUID) -> None:
        """Create a ReAct Step span and redirect child spans to it."""
        with self._lock:
            agent_rd = self._runs.get(agent_run_id)
        if agent_rd is None or agent_rd.run_kind != "agent":
            return

        if agent_rd.original_context is None:
            agent_rd.original_context = agent_rd.context

        agent_rd.react_round += 1
        inv = ReactStepInvocation(round=agent_rd.react_round)
        self._handler.start_react_step(inv, context=agent_rd.original_context)

        step_ctx = (
            otel_context.get_current()
            if inv.span
            else agent_rd.original_context
        )
        agent_rd.active_step = _RunData(
            run_kind="react_step",
            span=inv.span,
            context=step_ctx,
            invocation=inv,
        )
        agent_rd.context = step_ctx

    def _exit_react_step(self, agent_run_id: UUID, finish_reason: str) -> None:
        """End the current ReAct Step span and restore Agent context."""
        with self._lock:
            agent_rd = self._runs.get(agent_run_id)
        if agent_rd is None or agent_rd.active_step is None:
            return

        step_inv: ReactStepInvocation = agent_rd.active_step.invocation
        step_inv.finish_reason = finish_reason
        self._handler.stop_react_step(step_inv)
        agent_rd.active_step = None
        if agent_rd.original_context is not None:
            agent_rd.context = agent_rd.original_context

    def _fail_react_step(self, agent_run_id: UUID, error_msg: str) -> None:
        """Fail the current ReAct Step span and restore Agent context."""
        with self._lock:
            agent_rd = self._runs.get(agent_run_id)
        if agent_rd is None or agent_rd.active_step is None:
            return

        step_inv: ReactStepInvocation = agent_rd.active_step.invocation
        self._handler.fail_react_step(
            step_inv, Error(message=error_msg, type=Exception)
        )
        agent_rd.active_step = None
        if agent_rd.original_context is not None:
            agent_rd.context = agent_rd.original_context

    # ------------------------------------------------------------------
    # DeepAgents skills
    # ------------------------------------------------------------------

    def _record_deepagents_skill_metadata(self, run: Run) -> None:
        """Cache SkillsMiddleware metadata on the parent DeepAgents run."""
        if not _has_deepagents_metadata(run):
            return
        if getattr(run, "name", "") != "SkillsMiddleware.before_agent":
            return

        outputs = getattr(run, "outputs", None) or {}
        skills = _extract_deepagents_skills_metadata(outputs)
        if skills is None:
            return

        skills_by_path = {
            str(skill["path"]): dict(skill)
            for skill in skills
            if isinstance(skill, dict) and skill.get("path")
        }
        parent_id = getattr(run, "parent_run_id", None)
        if parent_id is None:
            return

        with self._lock:
            parent_rd = self._runs.get(parent_id)
            if parent_rd is not None:
                parent_rd.deepagents_skills_by_path = skills_by_path

    def _apply_deepagents_skill_attributes(
        self,
        run: Run,
        invocation: ExecuteToolInvocation,
    ) -> None:
        skill = self._match_deepagents_loaded_skill(run)
        if skill is None:
            return

        skill_name = skill.get("name")
        if skill_name:
            invocation.skill_name = str(skill_name)

        metadata = skill.get("metadata") if isinstance(skill, dict) else None
        metadata = metadata if isinstance(metadata, dict) else {}
        skill_id = metadata.get("id") or skill.get("id") or skill_name
        if skill_id:
            invocation.skill_id = str(skill_id)

        skill_description = skill.get("description")
        if skill_description:
            invocation.skill_description = str(skill_description)

        skill_version = metadata.get("version") or skill.get("version")
        if skill_version:
            invocation.skill_version = str(skill_version)

    def _match_deepagents_loaded_skill(
        self,
        run: Run,
    ) -> dict[str, Any] | None:
        """Return skill metadata when read_file loads a registered SKILL.md."""
        if not _has_deepagents_metadata(run):
            return None
        if (getattr(run, "name", "") or "") != "read_file":
            return None

        inputs = getattr(run, "inputs", None) or {}
        if not isinstance(inputs, dict):
            return None
        file_path = inputs.get("file_path") or inputs.get("path")
        if not isinstance(file_path, str) or not file_path:
            return None

        parent_id = getattr(run, "parent_run_id", None)
        if parent_id is None:
            return None

        with self._lock:
            parent_rd = self._runs.get(parent_id)
            if parent_rd is None:
                return None
            return parent_rd.deepagents_skills_by_path.get(file_path)

    # ------------------------------------------------------------------
    # Deep copy / copy — return self (shared singleton)
    # ------------------------------------------------------------------

    def __deepcopy__(self, memo: dict) -> LoongsuiteTracer:
        return self

    def __copy__(self) -> LoongsuiteTracer:
        return self


# ---------------------------------------------------------------------------
# LangGraph message helpers (module-level, used by _start_agent / _stop_agent)
# ---------------------------------------------------------------------------


def _extract_langgraph_input_message(msg: Any) -> InputMessage | None:
    """Convert a LangGraph input message to ``InputMessage``.

    LangGraph inputs may be LangChain message objects, tuples, or dicts.
    """
    # Tuple: ("user", "hello")
    if isinstance(msg, (list, tuple)) and len(msg) == 2:
        role, content = msg
        if isinstance(content, str) and content:
            return InputMessage(role=str(role), parts=[Text(content=content)])
        return None

    # OpenAI-style message dict: {"role": "user", "content": "hello"}.
    if isinstance(msg, dict):
        content = msg.get("content")
        if content is None:
            content = msg.get("text")

        parts: list[Any] = []
        if isinstance(content, str) and content:
            parts.append(Text(content=content))
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str) and part:
                    parts.append(Text(content=part))
                elif isinstance(part, dict):
                    text = part.get("text")
                    if text is None:
                        text = part.get("content")
                    if isinstance(text, str) and text:
                        parts.append(Text(content=text))

        for tool_call in msg.get("tool_calls") or []:
            if isinstance(tool_call, dict):
                function = tool_call.get("function") or {}
                if not isinstance(function, dict):
                    function = {}
                arguments = tool_call.get("args")
                if arguments is None:
                    arguments = tool_call.get("arguments")
                if arguments is None:
                    arguments = function.get("arguments", {})
                parts.append(
                    ToolCall(
                        name=tool_call.get("name")
                        or function.get("name")
                        or "",
                        arguments=arguments,
                        id=tool_call.get("id"),
                    )
                )

        if parts:
            role = msg.get("role") or msg.get("type") or "user"
            role_name = str(role).lower()
            if role_name.endswith("_message"):
                role_name = role_name[: -len("_message")]
            elif role_name.endswith("message"):
                role_name = role_name[: -len("message")]
            role_map = {
                "human": "user",
                "ai": "assistant",
                "system": "system",
                "function": "tool",
                "tool": "tool",
                "chat": "user",
            }
            return InputMessage(
                role=role_map.get(role_name, role_name),
                parts=parts,
            )
        return None

    # LangChain message object (HumanMessage, AIMessage, etc.)
    content = getattr(msg, "content", None)
    if content and isinstance(content, str):
        role_map = {
            "HumanMessage": "user",
            "AIMessage": "assistant",
            "SystemMessage": "system",
            "ToolMessage": "tool",
        }
        cls_name = type(msg).__name__
        role = role_map.get(cls_name, "user")
        return InputMessage(role=role, parts=[Text(content=content)])

    return None


def _extract_message_content(msg: Any) -> str | None:
    """Extract text content from a LangChain message object or dict."""
    content = getattr(msg, "content", None)
    if content and isinstance(content, str):
        return content
    if isinstance(msg, dict):
        return msg.get("content") or msg.get("text")
    return None
