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

"""Tests that ``create_react_agent`` and ``Pregel.stream`` are correctly
patched by the LangGraphInstrumentor.
"""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tools import tool

from opentelemetry.instrumentation.langgraph import LangGraphInstrumentor
from opentelemetry.instrumentation.langgraph.internal.patch import (
    AGENT_FRAMEWORK_METADATA_KEY,
    AGENT_STEP_NODE_METADATA_KEY,
    REACT_AGENT_METADATA_KEY,
    _get_graph_agent_semantics,
    _inject_agent_semantics,
    _inject_react_metadata,
    _is_react_graph,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _RootMetadataCapture(BaseCallbackHandler):
    metadata = None

    def on_chain_start(
        self,
        serialized,
        inputs,
        *,
        parent_run_id=None,
        metadata=None,
        **kwargs,
    ):
        if parent_run_id is None:
            self.metadata = dict(metadata or {})


class _FakeChatModelWithTools(FakeListChatModel):
    """``FakeListChatModel`` extended with ``bind_tools`` so that
    ``create_react_agent`` can call ``model.bind_tools(tools)``.
    """

    def bind_tools(
        self,
        tools: Sequence[Any],
        **kwargs: Any,
    ) -> Any:
        return self


@tool
def _dummy_tool(query: str) -> str:
    """A no-op tool used only for testing."""
    return f"result for {query}"


def _build_react_agent(**extra_kwargs: Any):
    """Create a simple ReAct agent via ``create_react_agent``."""
    # Import inside function so each call picks up the current (possibly
    # patched) module-level attribute rather than a stale top-level reference.
    from langgraph.prebuilt import create_react_agent  # noqa: PLC0415

    llm = _FakeChatModelWithTools(responses=["Hello!"])
    return create_react_agent(llm, [_dummy_tool], **extra_kwargs)


# ---------------------------------------------------------------------------
# Tests: create_react_agent patching
# ---------------------------------------------------------------------------


class TestCreateReactAgentPatch:
    """Verify that instrumenting patches ``create_react_agent``."""

    def test_patch_recognises_react_graph(self, instrument):
        """ReAct detection does not add a graph constructor argument."""
        graph = _build_react_agent()
        assert _is_react_graph(graph)
        assert REACT_AGENT_METADATA_KEY not in vars(graph)

    def test_patch_does_not_override_default_name(self, instrument):
        """The original graph name is preserved when no explicit name
        is given.
        """
        graph = _build_react_agent()
        assert graph.name != ""
        assert _is_react_graph(graph)

    def test_patch_preserves_explicit_name(self, instrument):
        """When the caller provides an explicit *name*, it is preserved."""
        graph = _build_react_agent(name="my_custom_agent")
        assert graph.name == "my_custom_agent"
        assert _is_react_graph(graph)

    def test_uninstrument_restores_original(self):
        """Uninstrumenting forgets existing builders and stops tracking new ones."""
        instrumentor = LangGraphInstrumentor()
        instrumentor.instrument()
        graph = _build_react_agent()
        instrumentor.uninstrument()

        assert not _is_react_graph(graph)
        assert not _is_react_graph(_build_react_agent())

    def test_double_instrument_is_safe(self):
        """Calling ``instrument()`` twice does not break the wrapper."""
        instrumentor = LangGraphInstrumentor()
        instrumentor.instrument()
        try:
            instrumentor.instrument()
            graph = _build_react_agent()
            assert _is_react_graph(graph)
        finally:
            instrumentor.uninstrument()


# ---------------------------------------------------------------------------
# Tests: Pregel.stream metadata injection
# ---------------------------------------------------------------------------


class TestPregelStreamPatch:
    """Verify that ``Pregel.stream`` injects metadata for ReAct agents."""

    def test_metadata_injected_for_react_agent(
        self, instrument, span_exporter
    ):
        """Invoking a ReAct agent should inject metadata into the config.

        Metadata injection is verified indirectly: when the metadata flag is
        present, LangChain's LoongsuiteTracer creates Agent/ReAct Step spans
        instead of generic chain spans. Absence of Agent span would indicate
        the Pregel wrapper stopped injecting metadata.
        """
        graph = _build_react_agent()
        result = graph.invoke({"messages": [("user", "hello")]})
        assert result is not None

        spans = span_exporter.get_finished_spans()
        agent_spans = [
            s for s in spans if s.attributes.get("gen_ai.span.kind") == "AGENT"
        ]
        assert len(agent_spans) == 1, (
            f"Expected 1 Agent span (metadata injected), got {len(agent_spans)}: "
            f"{[s.name for s in spans]}"
        )

    def test_with_config_preserves_react_spans_and_metadata(
        self, instrument, span_exporter
    ):
        graph = _build_react_agent()
        first = graph.with_config({"metadata": {"tenant": "demo"}})
        configured = first.with_config({"metadata": {"request": "example"}})
        capture = _RootMetadataCapture()
        configured.invoke(
            {"messages": [("user", "hello")]}, {"callbacks": [capture]}
        )

        assert capture.metadata["tenant"] == "demo"
        assert capture.metadata["request"] == "example"
        assert capture.metadata[REACT_AGENT_METADATA_KEY] is True
        assert REACT_AGENT_METADATA_KEY not in configured.config["metadata"]
        assert "request" not in first.config["metadata"]
        spans = span_exporter.get_finished_spans()
        assert (
            sum(s.attributes.get("gen_ai.span.kind") == "AGENT" for s in spans)
            == 1
        )

    @pytest.mark.parametrize("method", ["invoke", "ainvoke"])
    @pytest.mark.parametrize(
        "call_config",
        [
            {"configurable": {"run_label": "example"}},
            {"configurable": {"tenant": "shadow"}, "metadata": {}},
            {
                "configurable": {"run_label": "example", "scope": "shadow"},
                "metadata": {"scope": "explicit"},
            },
        ],
        ids=["scalar", "bound-collision", "explicit-metadata"],
    )
    def test_react_metadata_matches_uninstrumented_graph(
        self, method, call_config
    ):
        def root_metadata():
            # LangGraph can update metadata in place, so each run needs
            # a fresh graph and fresh input dictionaries.
            graph = _build_react_agent().with_config(
                {"metadata": {"tenant": "demo"}}
            )
            capture = _RootMetadataCapture()
            config = {key: dict(value) for key, value in call_config.items()}
            config["callbacks"] = [capture]
            inputs = {"messages": [("user", "hello")]}
            if method == "invoke":
                graph.invoke(inputs, config)
            else:
                asyncio.run(graph.ainvoke(inputs, config))
            assert capture.metadata is not None
            return capture.metadata

        expected = root_metadata()
        instrumentor = LangGraphInstrumentor()
        instrumentor.instrument()
        try:
            actual = root_metadata()
        finally:
            instrumentor.uninstrument()

        assert actual == {**expected, REACT_AGENT_METADATA_KEY: True}

    def test_react_metadata_preserves_parent_context(self):
        parent = {"metadata": {"parent": "example"}}
        token = var_child_runnable_config.set(parent)
        try:
            rewritten = _inject_react_metadata(None)
        finally:
            var_child_runnable_config.reset(token)

        assert rewritten["metadata"] == {
            "parent": "example",
            REACT_AGENT_METADATA_KEY: True,
        }
        assert parent == {"metadata": {"parent": "example"}}

    def test_ainvoke_on_configured_react_agent(
        self, instrument, span_exporter
    ):
        graph = _build_react_agent().with_config({"tags": ["example"]})
        asyncio.run(graph.ainvoke({"messages": [("user", "hello")]}))

        spans = span_exporter.get_finished_spans()
        assert (
            sum(s.attributes.get("gen_ai.span.kind") == "AGENT" for s in spans)
            == 1
        )

    def test_no_metadata_for_plain_graph(self, instrument):
        """A plain (non-ReAct) graph should NOT have the metadata flag."""
        from langgraph.graph import StateGraph  # noqa: PLC0415

        class _State(dict):
            pass

        builder = StateGraph(_State)
        builder.add_node("node", lambda s: s)
        builder.set_entry_point("node")
        builder.set_finish_point("node")
        plain_graph = builder.compile()

        assert not _is_react_graph(plain_graph)
        setattr(plain_graph, REACT_AGENT_METADATA_KEY, True)
        assert _is_react_graph(plain_graph)

    def test_metadata_injection_is_copy_on_write(self):
        callback = object()
        original = {
            "callbacks": [callback],
            "metadata": {"customer": "kept"},
        }

        rewritten = _inject_react_metadata(original)

        assert rewritten is not original
        assert rewritten["metadata"] is not original["metadata"]
        assert original == {
            "callbacks": [callback],
            "metadata": {"customer": "kept"},
        }
        assert rewritten["callbacks"] == [callback]
        assert rewritten["metadata"]["customer"] == "kept"
        assert rewritten["metadata"][REACT_AGENT_METADATA_KEY] is True

    def test_opt_in_semantics_do_not_require_legacy_marker(self):
        graph = type("Graph", (), {})()
        setattr(graph, AGENT_FRAMEWORK_METADATA_KEY, "deerflow")
        setattr(graph, AGENT_STEP_NODE_METADATA_KEY, "model")

        assert _get_graph_agent_semantics(graph) == ("deerflow", "model")

    def test_agent_semantics_injection_is_copy_on_write(self):
        callback = object()
        original = {
            "callbacks": [callback],
            "metadata": {"customer": "kept"},
        }

        rewritten = _inject_agent_semantics(
            original,
            ("deerflow", "model"),
        )

        assert rewritten is not original
        assert rewritten["metadata"] is not original["metadata"]
        assert original["metadata"] == {"customer": "kept"}
        assert rewritten["callbacks"] == [callback]
        assert rewritten["metadata"]["customer"] == "kept"
        assert (
            rewritten["metadata"][AGENT_FRAMEWORK_METADATA_KEY] == "deerflow"
        )
        assert rewritten["metadata"][AGENT_STEP_NODE_METADATA_KEY] == "model"

    def test_uninstrument_restores_stream(self):
        """After uninstrument, Pregel.stream is no longer a wrapt wrapper."""
        from langgraph.pregel import Pregel  # noqa: PLC0415
        from wrapt import ObjectProxy  # noqa: PLC0415

        instrumentor = LangGraphInstrumentor()
        instrumentor.instrument()
        assert isinstance(Pregel.stream, ObjectProxy)

        instrumentor.uninstrument()
        assert not isinstance(Pregel.stream, ObjectProxy)

    def test_metadata_injection_omits_default_recursion_limit(self):
        """A missing caller ``recursion_limit`` must not be filled with
        LangChain's default 25, so a graph-bound limit survives the merge."""
        from langchain_core.runnables.config import (  # noqa: PLC0415
            merge_configs,
        )

        graph_config = {"recursion_limit": 9999}

        rewritten = _inject_react_metadata(None)
        assert "recursion_limit" not in rewritten
        assert rewritten["metadata"][REACT_AGENT_METADATA_KEY] is True

        merged = merge_configs(graph_config, rewritten)
        assert merged["recursion_limit"] == 9999

        # An explicit caller limit is preserved untouched.
        rewritten = _inject_react_metadata({"recursion_limit": 25})
        assert rewritten["recursion_limit"] == 25
        assert rewritten["metadata"][REACT_AGENT_METADATA_KEY] is True

    def test_agent_semantics_injection_omits_default_recursion_limit(
        self,
    ):
        """The opt-in semantics path must behave the same: no auto-filled
        ``recursion_limit`` in the rewritten config."""
        rewritten = _inject_agent_semantics(
            None,
            ("deerflow", "model"),
        )
        assert "recursion_limit" not in rewritten
        assert (
            rewritten["metadata"][AGENT_FRAMEWORK_METADATA_KEY] == "deerflow"
        )
        assert rewritten["metadata"][AGENT_STEP_NODE_METADATA_KEY] == "model"


class TestCreateReactAgentIntegration:
    """Verify the patched graph still works correctly."""

    def test_agent_invoke_runs_without_error(self, instrument):
        """The patched agent can be invoked without errors."""
        graph = _build_react_agent()
        result = graph.invoke({"messages": [("user", "hello")]})

        assert result is not None
        messages = result.get("messages", [])
        assert len(messages) >= 1
        last_msg = messages[-1]
        assert isinstance(last_msg, AIMessage)
