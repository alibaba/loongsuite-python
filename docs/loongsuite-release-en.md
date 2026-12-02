# LoongSuite Python release guide

**English** | [简体中文](loongsuite-release.md)

This guide covers how LoongSuite packages are built, installed, released, and synchronized with OpenTelemetry upstream.

- [Packages and release channels](#packages-and-release-channels)
- [How the build works](#how-the-build-works)
- [Installing a release](#installing-a-release)
- [Local development](#local-development)
- [Publishing a release](#publishing-a-release)
- [Synchronizing with upstream](#synchronizing-with-upstream)
- [Troubleshooting](#troubleshooting)

## Packages and release channels

LoongSuite Python builds on [OpenTelemetry Python Contrib](https://github.com/open-telemetry/opentelemetry-python-contrib). Its GenAI instrumentations share an extended utility library. The release build publishes that library under a distinct distribution name while preserving the Python import namespace.

| Source | Release destination | Purpose |
| --- | --- | --- |
| [GenAI utility](../util/opentelemetry-util-genai/) | PyPI as `loongsuite-otel-util-genai` | Shared GenAI span, metric, and usage processing |
| [Distro](../loongsuite-distro/) | PyPI as `loongsuite-distro` | Provides `loongsuite-bootstrap` and `loongsuite-instrument` |
| [Site bootstrap](../loongsuite-site-bootstrap/) | PyPI as `loongsuite-site-bootstrap` | Loads the distro at Python startup when enabled |
| [LoongSuite instrumentations](../instrumentation-loongsuite/) | GitHub release bundle and PyPI for eligible packages | Agent frameworks and provider SDKs |
| [GenAI instrumentations](../instrumentation-genai/) | GitHub release bundle under `loongsuite-instrumentation-*` names | LoongSuite builds of OpenTelemetry GenAI integrations |
| [General-purpose instrumentations](../instrumentation/) | Upstream PyPI as `opentelemetry-instrumentation-*` | Web frameworks, databases, and other libraries |

The older `loongsuite-util-genai` distribution remains available for existing installations. New releases use `loongsuite-otel-util-genai`. Both use the `opentelemetry.util.genai` import namespace. Check the [package build script](../scripts/loongsuite/build_loongsuite_package.py) for the current list of PyPI exclusions.

## How the build works

The [release script](../scripts/loongsuite/loongsuite_release.sh) runs locally and in the [LoongSuite Release workflow](../.github/workflows/loongsuite-release.yml). It performs these steps:

1. Run the [bootstrap generator](../scripts/loongsuite/generate_loongsuite_bootstrap.py) to record available packages and their versions in `bootstrap_gen.py`.
2. Run the [package builder](../scripts/loongsuite/build_loongsuite_package.py) to create PyPI wheels in `dist-pypi/` and the GitHub release bundle in `dist/`. Release builds rename applicable GenAI distributions and rewrite their shared utility dependency to `loongsuite-otel-util-genai`.
3. Verify the bundle and use the [changelog tool](../scripts/loongsuite/collect_loongsuite_changelog.py) to create release notes. A dry run can also verify installation in an isolated environment.
4. During an actual release, prepare the versioned branch and publish the artifacts. The GitHub workflow publishes PyPI wheels in a separate job.

Keep the GitHub release tarball out of PyPI. The release bundle contains instrumentation wheels for bootstrap. The GenAI utility, distro, and site bootstrap are built for PyPI.

## Installing a release

Install the distro in the application environment:

```sh
pip install loongsuite-distro
loongsuite-bootstrap -a install --latest --auto-detect
loongsuite-instrument --traces_exporter console --metrics_exporter none --logs_exporter none python app.py
```

Use `--version X.Y.Z` to select a specific release, omit `--auto-detect` to install all available instrumentations, or pass `--whitelist whitelist.txt` to install only the package names in a newline-separated file. Bootstrap installs LoongSuite wheels from the corresponding GitHub release and compatible upstream OpenTelemetry packages from PyPI.

For OTLP export, programmatic instrumentation, and site bootstrap, see the [setup guide](loongsuite-quickstart.md).

## Local development

See the [contributing guide](../CONTRIBUTING-loongsuite.md) for development environments, package conventions, and testing. The [source installation instructions](loongsuite-quickstart.md#install-from-source-for-development) show how to install OpenTelemetry Core, the shared GenAI utility, and the distro together from source. The shared utility retains its source package name in an editable install.

Find packages and env names in [tox-loongsuite.ini](../tox-loongsuite.ini):

```sh
tox -c tox-loongsuite.ini -l
tox -c tox-loongsuite.ini -e py312-test-loongsuite-instrumentation-dashscope-latest
```

For faster reruns, use pytest from the tox environment after dependencies have been installed.

## Publishing a release

### Set both versions

`--loongsuite-version` (`-l`) sets the version of the LoongSuite distributions. `--upstream-version` (`-u`) pins the compatible OpenTelemetry instrumentation version in the bootstrap registry. The commands below use example versions. Choose the actual pair for the release and pass the LoongSuite version without a `v` prefix.

### Validate artifacts locally

```sh
./scripts/loongsuite/loongsuite_release.sh -l 0.1.0 -u 0.60b1 --dry-run
```

Add `--skip-install` to skip installation verification. A dry run builds and validates artifacts without creating a release branch, committing changelogs, or publishing. Check the wheel names in `dist-pypi/`, the contents of the GitHub release tarball, and the dependency on the renamed utility. The utility belongs in the PyPI output, and a wheel named `opentelemetry-util-genai` should not appear in either output.

### Publish from GitHub Actions or locally

- **Manual workflow:** Open **Actions → LoongSuite Release → Run workflow** and fill in `loongsuite_version` and `upstream_version`. Use `skip_pypi` to omit PyPI publishing during a test run, or select `testpypi` under `publish_target` for a test publication.
- **Tag trigger:** Pushing a `v*` tag starts the release workflow. The workflow derives the LoongSuite version from the tag and uses the upstream version configured in the workflow.
- **Local script:** Run the same command without `--dry-run`. It creates and pushes the release branch, builds artifacts, archives the changelogs, and creates a GitHub release and follow-up PR unless those steps are skipped. Use `--skip-github-release` or `--skip-post-release-pr` as needed. The local script builds PyPI wheels. Publishing them is handled by the workflow.

The production job supports PyPI Trusted Publishing for owner `alibaba`, repository `loongsuite-python`, workflow `loongsuite-release.yml`, and environment `pypi`. Test PyPI uses `TEST_PYPI_TOKEN`. Check the [workflow definition](../.github/workflows/loongsuite-release.yml) for the current publisher settings.

### Review the follow-up PR

After publishing, verify that the follow-up PR to `main` archives the `Unreleased` entries and advances package development versions. For example, a `0.1.0` release is followed by `0.2.0.dev`. Review the root [LoongSuite changelog](../CHANGELOG-loongsuite.md), utility changelog, and package changelogs before merging.

## Synchronizing with upstream

Fetch `main` from [OpenTelemetry Python Contrib](https://github.com/open-telemetry/opentelemetry-python-contrib) and integrate the changes on a branch based on LoongSuite `main`. Open a PR for the synchronization.

- Retain LoongSuite's additions to `util/opentelemetry-util-genai/` when resolving upstream changes.
- Keep LoongSuite-only packages and release scripts. Check any calls into upstream generators after merging their changes.
- Verify package constraints and generated bootstrap data. Run the relevant tox suites and a release dry run before landing the synchronization.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| Building fails with a missing tool | Install [build dependencies](../pkg-requirements.txt). Check that `hatch` and `tomlkit` are installed when the error mentions them. |
| The GenAI utility wheel is missing | Inspect `dist-pypi/` after a dry run and verify that the distribution name is `loongsuite-otel-util-genai`. |
| GenAI utility dependencies conflict | Try a clean environment and install one consistent set of LoongSuite packages via bootstrap. The upstream and LoongSuite distributions share the same Python import namespace. |
| PyPI returns 403 | Check the Trusted Publisher settings for production PyPI or the token for Test PyPI. |
| The release version already exists | Use a new version. PyPI does not let a publisher overwrite an uploaded file. |
