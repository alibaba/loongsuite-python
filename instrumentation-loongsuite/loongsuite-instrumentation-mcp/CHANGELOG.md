# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

## Version 0.10.0 (2026-12-24)

### Fixed

- Detach the MCP session context instead of leaving it attached after the client transport exits
  ([#280](https://github.com/alibaba/loongsuite-python/pull/280))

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

- Update README integration flow to align with the root recommended LoongSuite pattern using Option A (`loongsuite-bootstrap -a install --latest`) for this package not yet on PyPI.
  ([#159](https://github.com/alibaba/loongsuite-python/pull/159))

## Version 0.2.0 (2026-03-12)

There are no changelog entries for this release.

## Version 0.1.0 (2026-02-28)

### Fixed

- Add support for mcp 1.25.0
  ([#126](https://github.com/alibaba/loongsuite-python/pull/126))

### Added

- Add quick start document for mcp
  ([#43](https://github.com/alibaba/loongsuite-python/pull/43))
- Initialize the instrumentation for mcp
  ([#12](https://github.com/alibaba/loongsuite-python/pull/12))

### Changed

- Relocate mcp instrumentation to loongsuite directory
  ([#42](https://github.com/alibaba/loongsuite-python/pull/42))
- Refactor the instrumentation for mcp
  ([#39](https://github.com/alibaba/loongsuite-python/pull/39))
