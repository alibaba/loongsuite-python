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

"""``wrapt``-based wrappers for LangGraph instrumentation.

All wrappers follow the ``wrapt`` convention::

    def wrapper(wrapped, instance, args, kwargs) -> ...

Patch targets:

1. ``create_react_agent`` — tracks the builder shared by a compiled
   ReAct graph and its configured copies.

2. ``Pregel.stream`` / ``Pregel.astream`` — injects
   either the existing ReAct marker or an opt-in harness's framework and
   decision-node semantics into a copy of ``RunnableConfig``. The metadata
   then flows through LangChain callbacks to ``Run.metadata``.
"""

from __future__ import annotations

import logging
from typing import Any
from weakref import WeakSet

logger = logging.getLogger(__name__)

AGENT_FRAMEWORK_METADATA_KEY = "_loongsuite_agent_framework"
AGENT_STEP_NODE_METADATA_KEY = "_loongsuite_agent_step_node"
REACT_AGENT_METADATA_KEY = "_loongsuite_react_agent"

# Pregel.copy() passes instance attributes back to the graph constructor.
# The builder is shared by configured copies and lives as long as the graph.
_react_builders: WeakSet[Any] = WeakSet()


# ---------------------------------------------------------------------------
# create_react_agent
# ---------------------------------------------------------------------------


def _create_react_agent_wrapper(
    wrapped: Any, _instance: Any, args: Any, kwargs: Any
) -> Any:
    """Remember ReAct graphs without adding constructor arguments."""
    graph = wrapped(*args, **kwargs)
    try:
        _react_builders.add(graph.builder)
    except (AttributeError, TypeError):
        logger.debug("Cannot track ReAct graph builder", exc_info=True)
    return graph


def _is_react_graph(graph: Any) -> bool:
    # LangChain and DeepAgents also mark graphs via the original attribute.
    if getattr(graph, REACT_AGENT_METADATA_KEY, False):
        return True
    try:
        return getattr(graph, "builder", None) in _react_builders
    except TypeError:
        # A custom Pregel subclass may have an unhashable builder.
        return False


# ---------------------------------------------------------------------------
# Pregel.stream / astream — metadata injection
# ---------------------------------------------------------------------------


def _copy_config_and_metadata(
    config: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return copy-on-write config and metadata dictionaries.

    ``ensure_config`` fills a missing ``recursion_limit`` with LangChain's
    default of 25. LangGraph merges that call config over the graph config
    and would replace a limit the graph already set. Drop only that default;
    an explicitly passed value is preserved.
    """
    # Inline import: langchain_core is a transitive dependency of langgraph;
    # importing here avoids module-level coupling.
    from langchain_core.runnables.config import (  # noqa: PLC0415
        ensure_config,
    )

    caller_set_limit = isinstance(config, dict) and (
        config.get("recursion_limit") is not None
    )
    config = {**ensure_config(config)}
    if not caller_set_limit:
        config.pop("recursion_limit", None)
    return config, dict(config.get("metadata") or {})


def _inject_react_metadata(config: Any, graph: Any = None) -> Any:
    """Return a new config carrying the existing prebuilt ReAct marker."""
    from langchain_core.runnables.config import (  # noqa: PLC0415
        var_child_runnable_config,
    )

    # LangGraph selects the last nonempty metadata before promoting scalar
    # configurable values. Leave that promotion to LangGraph so it cannot
    # mask bound metadata or override an existing key.
    config = dict(config or {})
    bound = getattr(graph, "config", None) or {}
    metadata = dict(
        config.get("metadata")
        or bound.get("metadata")
        or (var_child_runnable_config.get() or {}).get("metadata")
        or {}
    )
    metadata.setdefault(REACT_AGENT_METADATA_KEY, True)
    config["metadata"] = metadata
    return config


def _inject_agent_semantics(config: Any, semantics: tuple[str, str]) -> Any:
    """Return a new config carrying an opt-in harness's scalar semantics."""
    config, metadata = _copy_config_and_metadata(config)
    metadata[AGENT_FRAMEWORK_METADATA_KEY] = semantics[0]
    metadata[AGENT_STEP_NODE_METADATA_KEY] = semantics[1]
    config["metadata"] = metadata
    return config


def _get_graph_agent_semantics(graph: Any) -> tuple[str, str] | None:
    """Read validated opt-in agent semantics from graph attributes."""

    framework = getattr(graph, AGENT_FRAMEWORK_METADATA_KEY, None)
    step_node = getattr(graph, AGENT_STEP_NODE_METADATA_KEY, None)
    if not isinstance(framework, str) or not framework.strip():
        return None
    if not isinstance(step_node, str) or not step_node.strip():
        return None
    return framework.strip(), step_node.strip()


def _stream_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):  # type: ignore[return]
    """``wrapt`` wrapper for ``Pregel.stream``."""
    semantics = _get_graph_agent_semantics(instance)
    if semantics is not None:
        args, kwargs = _rewrite_config(args, kwargs, semantics)
    elif _is_react_graph(instance):
        args, kwargs = _rewrite_config(args, kwargs, graph=instance)
    yield from wrapped(*args, **kwargs)


async def _astream_wrapper(
    wrapped: Any, instance: Any, args: Any, kwargs: Any
):  # type: ignore[return]
    """``wrapt`` wrapper for ``Pregel.astream``."""
    semantics = _get_graph_agent_semantics(instance)
    if semantics is not None:
        args, kwargs = _rewrite_config(args, kwargs, semantics)
    elif _is_react_graph(instance):
        args, kwargs = _rewrite_config(args, kwargs, graph=instance)
    async for chunk in wrapped(*args, **kwargs):
        yield chunk


def _rewrite_config(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    semantics: tuple[str, str] | None = None,
    *,
    graph: Any = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Extract ``config`` from *args*/*kwargs*, inject metadata, put it back."""
    config = args[1] if len(args) > 1 else kwargs.get("config")
    config = (
        _inject_agent_semantics(config, semantics)
        if semantics is not None
        else _inject_react_metadata(config, graph)
    )
    if len(args) > 1:
        args = (args[0], config) + args[2:]
    else:
        kwargs = {**kwargs, "config": config}
    return args, kwargs
