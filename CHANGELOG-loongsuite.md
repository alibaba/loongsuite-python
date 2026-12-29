# Changelog for LoongSuite

All notable changes to loongsuite components will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> [!NOTE]
> The following components are released independently and maintain individual CHANGELOG files.
> Use [this search for a list of all CHANGELOG-loongsuite.md files in this repo](https://github.com/search?q=repo%3Aalibaba%2Floongsuite-python+path%3A**%2FCHANGELOG-loongsuite.md&type=code).

## Unreleased

### Added

- Test LoongSuite instrumentation packages and `loongsuite-distro` on Python
  3.14 and add the Python 3.14 classifier. CrewAI, LangChain, OpenHands and
  QwenPaw stay on Python 3.13 and older: `crewai`, `openhands-ai` and `qwenpaw`
  require Python < 3.14, and the LangChain tests use `langchain` 0.3, whose
  `langchain.chains` does not import on Python 3.14.
- Test LoongSuite instrumentation packages and `loongsuite-distro` on Python
  3.15 and add the Python 3.15 classifier. Vita stays on Python 3.14 and older:
  `vita` has no Python 3.15 wheels.

### Changed

- Upgrade the vulnerable packages in the development `uv.lock` and the
  `uv-pre-commit` hook.
  ([#288](https://github.com/alibaba/loongsuite-python/pull/288))
- Stop pinning pytest 7.4.4 and pytest-asyncio 0.21.0 in the test
  requirements of the Anthropic, Claude Agent SDK, DashScope, Mem0, Microsoft
  Agent Framework, Qwen-Agent and SWE-agent instrumentations and of GenAI
  Utils, as the other LoongSuite packages already do. Those pytest-asyncio
  releases call asyncio APIs that Python 3.14 deprecates and Python 3.16
  removes, and pytest before 9.0.3 is affected by CVE-2025-71176.

### Fixed

- Restore AgentScope and Anthropic CI coverage with newer OpenTelemetry and
  Anthropic SDKs. Run DeerFlow lint without fetching its test dependencies.
- Regenerate the `loongsuite-distro` bootstrap registry, which pinned
  LoongSuite instrumentations to old development versions and lacked DeerFlow,
  OpenAI Agents and SWE-agent, and check in CI that the generated files are up
  to date. The generator now stops with an error when it cannot read the
  version of a LoongSuite instrumentation, instead of leaving it out of the
  registry. `loongsuite-bootstrap --auto-detect` installs the DeerFlow
  instrumentation only when DeerFlow 2.x (`deerflow-harness`) is installed.

## Version 0.9.0 (2026-09-07)

### Added

- Add Strands Agents instrumentation using the shared LoongSuite GenAI utility
  lifecycle for agent, ReAct step, model, and tool spans.

## Version 0.8.0 (2026-07-31)

### Changed

- Adopt upstream semantic conventions for LoongSuite instrumentation packages.

## Version 0.7.0 (2026-07-03)

There are no changelog entries for this release.

## Version 0.6.0 (2026-06-03)

### Changed

- Publish LoongSuite GenAI utilities as `loongsuite-otel-util-genai` for new
  releases. New LoongSuite distro and instrumentation packages depend on
  `loongsuite-otel-util-genai`; the previous `loongsuite-util-genai`
  distribution remains available for existing installations but is no longer
  the package receiving new LoongSuite GenAI utility updates. The Python import
  namespace remains `opentelemetry.util.genai`.

## Version 0.5.0 (2026-05-11)

### Fixed

- Pin the default upstream core SHA used by CI to a 0.62-compatible commit, and
  cap `mem0ai` support to `<2.0.0` while keeping Mem0 oldest/latest test
  coverage aligned with the supported `1.x` range.
- Constrain LoongSuite instrumentation `wrapt` dependencies to `<2.0.0` to
  avoid wrapper compatibility regressions from the wrapt 2.x line.

## Version 0.4.0 (2026-04-03)

There are no changelog entries for this release.

## Version 0.3.0 (2026-03-27)

### Added

- Release tooling: build and publish **`instrumentation-loongsuite/*`** as separate PyPI wheels (with **`loongsuite_pypi_manifest.py`** defining which distributions are uploaded; some remain tar-only until ready), and add a **PyPI packages** section to aggregated release notes
  ([#155](https://github.com/alibaba/loongsuite-python/pull/155))
- **`loongsuite-site-bootstrap`**: initialize .pth-based OTel auto-instrumentation package
  ([#156](https://github.com/alibaba/loongsuite-python/pull/156))
- **Top-level docs**: add Chinese README (**`README-zh.md`**) translated from **`README.md`**.
  ([#159](https://github.com/alibaba/loongsuite-python/pull/159))

### Changed

- **`instrumentation-loongsuite/*`**, **`loongsuite-distro`**, and **`util/opentelemetry-util-genai`**: `pyproject.toml` metadata and dependencies for standalone PyPI installs
  ([#155](https://github.com/alibaba/loongsuite-python/pull/155))
- **`loongsuite-site-bootstrap`**, **`loongsuite-distro`** docs: update **`README.md`**.
  ([#159](https://github.com/alibaba/loongsuite-python/pull/159))

## Version 0.2.0 (2026-03-12)

There are no changelog entries for this release.

## Version 0.1.0 (2026-02-28)

### Fixed

- Add `from __future__ import annotations` to fix Python 3.9 compatibility for union type syntax (`X | Y`)
  ([#80](https://github.com/alibaba/loongsuite-python/pull/80))

### Added

- `loongsuite-distro`: initialize loongsuite python agent distro
  ([#126](https://github.com/alibaba/loongsuite-python/pull/126))
