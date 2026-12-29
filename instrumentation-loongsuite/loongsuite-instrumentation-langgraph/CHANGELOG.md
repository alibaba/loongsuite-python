# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

## Version 0.10.0 (2026-12-24)

### Fixed

- Fix `with_config()` raising `TypeError` on instrumented ReAct agents.
  Configured copies retain ReAct tracing and user metadata.
- Do not persist LangChain default recursion_limit=25 into call config during
  metadata injection; fallback to graph-configured recursion limit if not
  specified by caller.
- Test the latest LangGraph releases in the `latest` test environment. Its
  `langchain_core<1.0.0` pin held LangGraph and langgraph-prebuilt at 1.0.1.
  The tests no longer use a class-based Pydantic `Config` or
  `InMemoryLogExporter`, both deprecated, and they filter the deprecation
  warning of `create_react_agent`, which they call on purpose.

### Added

- Propagate opt-in framework and decision-node metadata for LangGraph-based
  agent harnesses through `Pregel.stream` and `Pregel.astream` without
  changing the existing prebuilt ReAct marker behavior.

## Version 0.9.0 (2026-09-07)

There are no changelog entries for this release.

## Version 0.8.0 (2026-07-31)

There are no changelog entries for this release.

## Version 0.7.0 (2026-07-03)

There are no changelog entries for this release.

## Version 0.6.0 (2026-06-03)

There are no changelog entries for this release.

## Version 0.5.0 (2026-05-11)

There are no changelog entries for this release.

## Version 0.4.0 (2026-04-03)

There are no changelog entries for this release.

## Version 0.3.0 (2026-03-27)

### Changed

- Update README integration flow to align with the root recommended LoongSuite pattern using Option C (`pip install loongsuite-instrumentation-langgraph`) and `loongsuite-instrument`.
  ([#159](https://github.com/alibaba/loongsuite-python/pull/159))

## Version 0.2.0 (2026-03-12)

### Added

- Initial instrumentation framework for LangGraph
  ([#143](https://github.com/alibaba/loongsuite-python/pull/143))
  - Patch `create_react_agent` to set `_loongsuite_react_agent = True` flag
    on `CompiledStateGraph`
  - Patch `Pregel.stream` / `Pregel.astream` to inject
    `metadata["_loongsuite_react_agent"]` into `RunnableConfig`, enabling
    LangChain instrumentation to detect ReAct agents via callback metadata
  - All patches use `wrapt.wrap_function_wrapper` /
    `opentelemetry.instrumentation.utils.unwrap` (consistent with
    `loongsuite-instrumentation-langchain`)
