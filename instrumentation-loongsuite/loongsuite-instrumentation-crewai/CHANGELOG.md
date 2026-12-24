# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

## Version 0.10.0 (2026-12-24)

### Fixed

- Trace the tools that crewAI calls by native function calling: it runs them
  through `BaseTool.run` instead of `ToolUsage._use`, so they had no TOOL
  span. Their spans carry the model's tool call id, and their result is the
  text the agent gets from the tool's `format_output_for_agent`. A tool that
  returns a `ToolFailure` instead of raising now gets an ERROR span, on the
  ReAct path too. Tool arguments that JSON cannot encode, such as a
  `datetime.date`, are recorded as text: they left the TOOL span unfinished
  and current.
  ([#292](https://github.com/alibaba/loongsuite-python/pull/292))
- Keep incidental provider requests out of the CrewAI VCR cassettes so a
  first-use model-metadata fetch cannot fail the recorded tests.
  ([#270](https://github.com/alibaba/loongsuite-python/pull/270))
- Keep the CrewAI tests off the network: turn off crewAI's telemetry and
  version check, stop VCR from passing requests through to real hosts, and
  block real connections. A telemetry export in flight let concurrent LLM
  calls skip their cassettes, so tests failed at random.
  ([#287](https://github.com/alibaba/loongsuite-python/pull/287))
- Fix the CrewAI tests on crewAI 1.15.31 and later: its LiteLLM fallback, which
  serves the tests' `openai/qwen-turbo` model, needs litellm 1.97.0 or later,
  and the tests' `aiohttp<3.12` cap held litellm at 1.95.0.
  ([#290](https://github.com/alibaba/loongsuite-python/pull/290))

## Version 0.9.0 (2026-09-07)

There are no changelog entries for this release.

## Version 0.8.0 (2026-07-31)

There are no changelog entries for this release.

## Version 0.7.0 (2026-07-03)

### Fixed

- Keep the authentication-failure test deterministic by using fake provider
  keys instead of empty keys, avoiding fallback live OpenAI calls in CI.
  ([#232](https://github.com/alibaba/loongsuite-python/pull/232))

## Version 0.6.0 (2026-06-03)

### Breaking

- Align CrewAI GenAI span names with `opentelemetry-util-genai`
  extended semantic conventions. `gen_ai.operation.name` now reports
  `enter`, `invoke_agent`, or `execute_tool`; the CrewAI framework operation
  is reported in `gen_ai.crewai.operation` instead.
- Replace the legacy `gen_ai.system=crewai` attribute with
  `gen_ai.provider.name=crewai`.
- Use the current content-capture environment values:
  `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental` and
  `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY`.

### Changed

- Migrate CrewAI entry, task, agent, and tool spans to
  `opentelemetry-util-genai` `ExtendedTelemetryHandler`.
- Keep instrumentation post-processing failures from changing successful
  CrewAI calls into user-visible errors, avoid duplicate nested agent spans,
  and gate content-like CrewAI task and agent attributes behind util-genai
  content capture controls.

### Added

- Add a real CrewAI smoke example covering sync, streaming, and concurrent
  calls for local otel-gui and Robin/ARMS verification.

## Version 0.5.0 (2026-05-11)

There are no changelog entries for this release.

## Version 0.4.0 (2026-04-03)

There are no changelog entries for this release.

## Version 0.3.0 (2026-03-27)

### Changed

- Adapt imports to `opentelemetry-util-genai` module layout change
  ([#158](https://github.com/alibaba/loongsuite-python/pull/158))
- Update README integration flow to align with the root recommended LoongSuite pattern using Option C (`pip install loongsuite-instrumentation-crewai`) and `loongsuite-instrument`.
  ([#159](https://github.com/alibaba/loongsuite-python/pull/159))

### Added

- Initialize the instrumentation for CrewAI
  ([#87](https://github.com/alibaba/loongsuite-python/pull/87))
