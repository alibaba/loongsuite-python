# Contributing to LoongSuite Python

**English** | [简体中文](CONTRIBUTING-loongsuite-zh.md)

Join the LoongSuite Python SIG on DingTalk to discuss changes and get feedback.

<img src="docs/_assets/img/loongsuite-python-sig-dingtalk.jpg" height="150">

- [Development](#development)
- [Pull requests](#pull-requests)
- [Design choices](#design-choices)
- [Running tests locally](#running-tests-locally)
- [Style guidelines](#style-guidelines)
- [Instrumentation guidelines](#instrumentation-guidelines)
- [GenAI instrumentation](#genai-instrumentation)
- [Contributor expectations](#contributor-expectations)
- [Updating supported Python versions](#updating-supported-python-versions)

## Development

Use [tox](https://tox.readthedocs.io) to run tests and development tasks in isolated environments. Install tox and its uv integration:

```sh
pip install tox tox-uv
```

| Task | Command |
| --- | --- |
| Run the default test matrix | `tox` |
| Build documentation | `tox -e docs` |
| Test a general OpenTelemetry instrumentation | `tox -e py312-test-instrumentation-aiopg` |
| Test the oldest supported AgentScope dependencies on Python 3.12 | `tox -c tox-loongsuite.ini -e py312-test-loongsuite-instrumentation-agentscope-oldest` |
| Run spelling checks | `tox -e spellcheck` |
| List LoongSuite test and lint environments | `tox -c tox-loongsuite.ini -l` |
| Regenerate CI workflows after changing the test matrix | `tox -e generate-workflows` |
| Run Ruff lint and format checks | `tox -e ruff` |
| Run all pre-commit checks | `tox -e precommit` |

See [tox.ini](tox.ini) and [tox-loongsuite.ini](tox-loongsuite.ini) for the environment definitions. To install the repository's [pre-commit](https://pre-commit.com/) hooks:

```sh
pip install pre-commit -c dev-requirements.txt
pre-commit install
```

### Virtual environment

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, run `uv sync` from the root to create `.venv` and install the development dependencies.

### Troubleshooting

Some test environments need native libraries such as `libpq-dev` for PostgreSQL integrations or `libsnappy-dev` for the Prometheus exporter. Check the package's installation instructions and use the Python version for the corresponding [CI environment](.github/workflows/). Documentation builds can also require native dependencies such as the MySQL client.

### Benchmarks

Run the benchmark tox environments with `tox -f benchmark`. Put `test_benchmark_*.py` files under the package's `benchmarks/` directory, mirroring the source layout. Use the [pytest-benchmark fixture](https://pytest-benchmark.readthedocs.io/en/latest/usage.html#usage) to measure the operation under test.

## Pull requests

### Opening a pull request

Fork the repository and create a branch from the current upstream `main`.

```sh
git clone https://github.com/alibaba/loongsuite-python.git
cd loongsuite-python
git remote add fork https://github.com/YOUR_GITHUB_USERNAME/loongsuite-python.git
git switch -c feature
```

Test the affected packages, stage and commit your changes, then run `git push fork feature`. Open the PR against `alibaba/loongsuite-python`. Use a Conventional Commits title and link the work item when there is one. See the [code review guidelines](copilot-instructions.md) for the standards reviewers apply.

### Preparing for review

Open a draft PR if the change is still in progress. Before requesting review, run the relevant tests and lint checks, sign the CLA, and check the CI results.

### Finding a reviewer

Ask a contributor familiar with the component or contact a maintainer. The DingTalk SIG is also available for discussion. Anyone can help review a PR by checking the docs, running tests, or raising a specific question.

### Merge criteria

- A maintainer has approved the PR, and the GitHub branch rules are satisfied.
- The author has addressed substantive review feedback, and CI passes.
- Allow at least one working day for review. Small changes such as spelling, formatting, or documentation can be merged sooner. For an urgent fix, communicate the exception with the reviewers.
- Add a changelog entry for behavior changes, including small bug fixes. Documentation-only changes do not need one.

A maintainer can merge the PR once it meets these conditions.

## Design choices

LoongSuite Python follows the [OpenTelemetry specification](https://github.com/open-telemetry/opentelemetry-specification) and [library guidelines](https://opentelemetry.io/docs/specs/otel/library-guidelines/).

### Focus on behavior

Follow the behavior and use cases defined by the specification. Keep Python APIs idiomatic where the specification leaves room for implementation choices. See the [upstream design discussion](https://github.com/open-telemetry/opentelemetry-specification/issues/165).

## Running tests locally

Run tox from the repository root. A bare `tox` runs the default matrix and can take time. For a faster iteration, select an environment and reuse it for subsequent runs:

```sh
tox -e py312-test-instrumentation-aiopg
.tox/py312-test-instrumentation-aiopg/bin/pytest instrumentation/opentelemetry-instrumentation-aiopg
```

For LoongSuite instrumentations, select an environment from `tox -c tox-loongsuite.ini -l`.

### Testing against another OpenTelemetry Core revision

Tox pins a revision of [OpenTelemetry Python Core](https://github.com/open-telemetry/opentelemetry-python) for environments that install Core packages from Git. Override `CORE_REPO_SHA` to test a different commit. CI may provide its own pin.

```sh
CORE_REPO_SHA=your-core-commit-sha tox -e py312-test-instrumentation-aiopg
```

## Style guidelines

Follow the [Google Python style guide for docstrings](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings). Sphinx renders them with its [Napoleon extension](https://www.sphinx-doc.org/en/master/usage/extensions/napoleon.html).

## Instrumentation guidelines

- Follow the [OpenTelemetry semantic conventions](https://opentelemetry.io/docs/specs/semconv/). Use stable conventions when available and avoid adding support for obsolete HTTP conventions.
- Check [PyPI](https://pypi.org/) for package name availability. Contact the maintainers if the desired name is taken.
- Extend [BaseInstrumentor](opentelemetry-instrumentation/src/opentelemetry/instrumentation/instrumentor.py). Add LoongSuite instrumentations under [instrumentation-loongsuite](instrumentation-loongsuite/) with the `loongsuite-instrumentation-` prefix, and register an automatic instrumentation entry point in the package's `pyproject.toml`.
- For a new LoongSuite package, run `tox -c tox-loongsuite.ini -e generate-loongsuite` to refresh the generated catalog and bootstrap registry. If the test matrix changes, run `tox -e generate-workflows`.
- Reuse common utilities such as suppression and URL exclusion. Consider request and response hooks for HTTP instrumentations. Skip costly attributes for spans that are not recording, and preserve the application's exception behavior. Suggest reusable improvements to the [common instrumentation layer](opentelemetry-instrumentation/src/opentelemetry/instrumentation/) in an issue or draft PR so maintainers can help coordinate with upstream.
- Exercise both synchronous and asynchronous paths where supported. With `unittest`, use `IsolatedAsyncioTestCase` for asynchronous tests so the test runner awaits them.
- Use compatible API, instrumentation, and semantic-convention dependencies. A development package typically uses a `X.Y.dev` version and may need locally built repository dependencies and development Core packages.
- Add package documentation and an autodoc entry under `docs/instrumentation/` where applicable. Start from the [autodoc template](_template/autodoc_entry.rst). Add test environments to the relevant tox configuration.

### Updating supported package versions

Update both the `instruments` or `instruments-any` extras in the package's `pyproject.toml` and the matching `_instruments` or `_instruments_any` declarations in `package.py`. All entries in `instruments` are required. When `instruments-any` is present, any one entry in that group can satisfy the additional requirement.

Use `tox -e generate` for the upstream instrumentation catalog or `tox -c tox-loongsuite.ini -e generate-loongsuite` for LoongSuite packages. For newly supported dependency versions, add the corresponding requirement files and tox factors, then regenerate the CI workflows. For examples, see upstream PRs [#2976](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/2976) and [#2845](https://github.com/open-telemetry/opentelemetry-python-contrib/pull/2845).

## GenAI instrumentation

LoongSuite-specific [GenAI](https://opentelemetry.io/docs/specs/semconv/gen-ai/) packages live under [instrumentation-loongsuite](instrumentation-loongsuite/). The general instrumentation guidelines above also apply.

- To be notified about reviews for a component you maintain, propose adding your GitHub username to the component's entry in [component_owners.yml](.github/component_owners.yml).
- Anyone can contribute a review. A maintainer's approval and the repository's branch rules govern merging.
- Use the [genai issue label](https://github.com/alibaba/loongsuite-python/issues?q=is%3Aissue%20state%3Aopen%20label%3Agenai) to find work or open an issue to track a missing instrumentation.

## Contributor expectations

Stay involved with packages you contribute. The community relies on contributors' familiarity with their target libraries to maintain compatibility and preserve the intended instrumentation behavior as the libraries evolve.

## Updating supported Python versions

### Raising the minimum version

Update the supported-version metadata and classifiers in `pyproject.toml`, remove the older version from the tox matrix, and regenerate workflows with `tox -e generate-workflows`. Review `sys.version_info` guards and update version-specific lint settings.

### Adding a newer version

Add it to package metadata and the appropriate tox environments. Regenerate workflows, update the [pre-commit configuration](.pre-commit-config.yaml), and update the test and lint examples that reference the latest supported version.
