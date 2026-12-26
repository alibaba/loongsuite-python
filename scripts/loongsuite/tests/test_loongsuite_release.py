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

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
CHANGELOG = """## Unreleased

Unreleased entry

## Version 1.2.3 (2026-01-01)

Tagged entry
"""


def run(command, repo, env, *, check=True):
    return subprocess.run(
        command, cwd=repo, env=env, check=check, capture_output=True, text=True
    )


@pytest.fixture
def release_repo(tmp_path):
    repo = tmp_path / "repo"
    scripts = repo / "scripts" / "loongsuite"
    scripts.mkdir(parents=True)
    for name in ("loongsuite_release.sh", "collect_loongsuite_changelog.py"):
        shutil.copyfile(SCRIPTS / name, scripts / name)
    (repo / "CHANGELOG-loongsuite.md").write_text(CHANGELOG, encoding="utf-8")
    component = repo / "instrumentation-loongsuite" / "fixture"
    component.mkdir(parents=True)
    (component / "CHANGELOG.md").write_text(
        "## Unreleased\n\nComponent entry\n", encoding="utf-8"
    )

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    git = shutil.which("git")
    assert git is not None
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "protocol.allow",
        "GIT_CONFIG_VALUE_0": "never",
        "FIXTURE_GIT": git,
        "FIXTURE_PYTHON": sys.executable,
    }
    stubs = {
        "git": r"""if [[ "$1" == "push" ]]; then
  printf '%s\n' "$*" > push.log
  exit 0
fi
exec "$FIXTURE_GIT" "$@"
""",
        "gh": "touch gh.log\nexit 99\n",
        "tox": "exit 0\n",
        "python": """set -e
case "$1" in
  -m) [[ "$2" == "pip" ]] ;;
  */generate_loongsuite_bootstrap.py)
    bootstrap=loongsuite-distro/src/loongsuite/distro/bootstrap_gen.py
    mkdir -p "$(dirname "$bootstrap")"
    touch "$bootstrap"
    ;;
  */build_loongsuite_package.py)
    mkdir -p dist
    if [[ "$2" == "--build-pypi" ]]; then
      touch dist/loongsuite_distro-1.2.3-py3-none-any.whl
    else
      wheel=loongsuite_instrumentation_fixture-1.2.3-py3-none-any.whl
      touch "$wheel"
      tar -czf dist/loongsuite-python-1.2.3.tar.gz "$wheel"
    fi
    ;;
  */collect_loongsuite_changelog.py)
    if [[ "$2" == "--collect" || "$2" == "--archive" ]]; then
      exec "$FIXTURE_PYTHON" "$@"
    fi
    ;;
  *) exit 99 ;;
esac
""",
    }
    for name, contents in stubs.items():
        path = bin_dir / name
        path.write_text(f"#!/usr/bin/env bash\n{contents}", encoding="utf-8")
        path.chmod(0o755)

    run(["git", "init", "-b", "main"], repo, env)
    run(["git", "config", "user.name", "Release fixture"], repo, env)
    run(["git", "config", "user.email", "fixture@example.invalid"], repo, env)
    run(["git", "add", "."], repo, env)
    run(["git", "commit", "-m", "Tag snapshot"], repo, env)
    run(["git", "tag", "-am", "Release", "v1.2.3"], repo, env)
    run(["git", "commit", "--allow-empty", "-m", "Advance main"], repo, env)
    run(["git", "update-ref", "refs/remotes/origin/main", "main"], repo, env)
    run(["git", "checkout", "--detach", "v1.2.3"], repo, env)
    return repo, env


def release_command(*options):
    return [
        "bash",
        "scripts/loongsuite/loongsuite_release.sh",
        "--loongsuite-version",
        "1.2.3",
        "--upstream-version",
        "0.60b1",
        "--skip-install",
        *options,
    ]


def test_tag_build_uses_detached_checkout_without_local_main(release_repo):
    repo, env = release_repo
    run(["git", "branch", "-D", "main"], repo, env)
    tag = run(["git", "rev-parse", "v1.2.3"], repo, env).stdout.strip()
    expected_head = run(["git", "rev-parse", "HEAD"], repo, env).stdout

    env.update(GITHUB_EVENT_NAME="push", GITHUB_REF_TYPE="tag", GITHUB_SHA=tag)
    run(release_command(), repo, env)

    assert run(["git", "rev-parse", "HEAD"], repo, env).stdout == expected_head
    assert not run(["git", "for-each-ref", "refs/heads"], repo, env).stdout
    assert not (repo / "push.log").exists()
    assert not (repo / "gh.log").exists()
    assert (repo / "CHANGELOG-loongsuite.md").read_text(
        encoding="utf-8"
    ) == CHANGELOG
    notes = (repo / "dist" / "release-notes.md").read_text(encoding="utf-8")
    assert "Tagged entry" in notes
    assert "Component entry" in notes
    assert "Unreleased entry" not in notes
    assert list((repo / "dist-pypi").glob("*.whl"))
    assert (repo / "dist" / "loongsuite-python-1.2.3.tar.gz").is_file()


@pytest.mark.parametrize("ref", ["origin/main", "missing-ref"])
def test_tag_build_rejects_unverified_commit(release_repo, ref):
    repo, env = release_repo
    env.update(GITHUB_EVENT_NAME="push", GITHUB_REF_TYPE="tag", GITHUB_SHA=ref)
    result = run(release_command(), repo, env, check=False)

    assert result.returncode != 0
    assert "HEAD must match the tag commit" in result.stderr
    assert not (repo / "dist").exists()


def test_manual_release_still_creates_branch_from_main(release_repo):
    repo, env = release_repo
    env.update(GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_REF_TYPE="branch")
    run(
        release_command("--skip-github-release", "--skip-post-release-pr"),
        repo,
        env,
    )

    assert (
        run(["git", "branch", "--show-current"], repo, env).stdout.strip()
        == "release/1.2.3"
    )
    assert (
        run(["git", "rev-parse", "HEAD^"], repo, env).stdout
        == run(["git", "rev-parse", "main"], repo, env).stdout
    )
    assert (repo / "push.log").read_text(
        encoding="utf-8"
    ) == "push origin release/1.2.3\n"
    notes = (repo / "dist" / "release-notes.md").read_text(encoding="utf-8")
    assert "Unreleased entry" in notes
    assert "Tagged entry" not in notes
