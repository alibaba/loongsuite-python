# Copyright The OpenTelemetry Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import os
import sys
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from opentelemetry import propagate, trace
from opentelemetry.instrumentation.qwenpaw._constants import (
    COPAW_OTEL_CHILD_AGENT,
    COPAW_OTEL_INJECT_SHELL_TRACE,
)
from opentelemetry.instrumentation.qwenpaw._shell_patch import (
    _SITE_BOOTSTRAP_ENV,
    _build_subprocess_env,
    _ShellAsyncio,
    instrument_shell,
    should_inject_trace_for_shell_command,
    uninstrument_shell,
)


def test_should_inject_for_supported_agent_chat_commands():
    assert should_inject_trace_for_shell_command("copaw agents chat -m hello")
    assert should_inject_trace_for_shell_command(
        "qwenpaw agents chat -m hello"
    )
    assert not should_inject_trace_for_shell_command("ls -la")
    assert not should_inject_trace_for_shell_command("copaw app")


def test_should_inject_when_env_forces_all_shell(monkeypatch):
    monkeypatch.setenv(COPAW_OTEL_INJECT_SHELL_TRACE, "1")
    assert should_inject_trace_for_shell_command("/bin/true")


def test_build_subprocess_env_sets_child_marker_and_traceparent(
    tracer_provider,
):
    tracer = tracer_provider.get_tracer(__name__)
    with trace.use_span(tracer.start_span("parent_shell"), end_on_exit=True):
        env = _build_subprocess_env("qwenpaw agents chat", {"PATH": "/bin"})

    assert env["PATH"] == "/bin"
    assert env[COPAW_OTEL_CHILD_AGENT] == "1"
    assert env["TRACEPARENT"].startswith("00-")


def test_no_parent_context_preserves_environment():
    env = {"PATH": "/bin"}
    assert _build_subprocess_env("qwenpaw agents chat", env) is env


def test_non_agent_shell_disables_inherited_auto_instrumentation():
    auto_instrumentation = os.path.join(
        "venv",
        "site-packages",
        "opentelemetry",
        "instrumentation",
        "auto_instrumentation",
    )
    application_path = os.path.join("workspace", "application")
    env = {
        "PATH": "/bin",
        "PYTHONPATH": os.pathsep.join(
            [application_path, auto_instrumentation]
        ),
        _SITE_BOOTSTRAP_ENV: "true",
    }

    child_env = _build_subprocess_env("python3 scripts/skill.py", env)

    assert child_env is not env
    assert child_env["PATH"] == "/bin"
    assert child_env["PYTHONPATH"] == application_path
    assert child_env[_SITE_BOOTSTRAP_ENV] == "false"


def test_agent_chat_keeps_auto_instrumentation_and_trace_context(
    tracer_provider,
):
    auto_instrumentation = os.path.join(
        "venv",
        "site-packages",
        "opentelemetry",
        "instrumentation",
        "auto_instrumentation",
    )
    env = {
        "PYTHONPATH": auto_instrumentation,
        _SITE_BOOTSTRAP_ENV: "true",
    }

    with tracer_provider.get_tracer(__name__).start_as_current_span("parent"):
        child_env = _build_subprocess_env("qwenpaw agents chat", env)

    assert child_env["PYTHONPATH"] == auto_instrumentation
    assert child_env[_SITE_BOOTSTRAP_ENV] == "true"
    assert child_env[COPAW_OTEL_CHILD_AGENT] == "1"
    assert "TRACEPARENT" in child_env


@pytest.mark.asyncio
async def test_native_shell_remains_owner_of_process_and_errors(
    tracer_provider,
):
    error = OSError("native creation failed")
    create = AsyncMock(side_effect=error)
    shell = _ShellAsyncio(
        SimpleNamespace(
            asyncio=SimpleNamespace(create_subprocess_shell=create)
        )
    )
    with tracer_provider.get_tracer(__name__).start_as_current_span("parent"):
        with pytest.raises(OSError) as caught:
            await shell.create_subprocess_shell(
                "copaw agents chat", cwd="/workspace", env={"EXISTING": "yes"}
            )
    assert caught.value is error
    create.assert_awaited_once()
    assert create.await_args.kwargs["cwd"] == "/workspace"
    assert create.await_args.kwargs["env"]["EXISTING"] == "yes"
    assert create.await_args.kwargs["env"][COPAW_OTEL_CHILD_AGENT] == "1"


@pytest.mark.asyncio
async def test_real_shell_retains_output_and_propagates_parent(
    tracer_provider, monkeypatch, tmp_path
):
    distribution = "qwenpaw" if find_spec("qwenpaw") else "copaw"
    module = import_module(f"{distribution}.agents.tools.shell")
    original_asyncio = module.asyncio
    monkeypatch.setenv(COPAW_OTEL_INJECT_SHELL_TRACE, "1")
    binding = instrument_shell(distribution)
    try:
        with tracer_provider.get_tracer(__name__).start_as_current_span(
            "parent"
        ) as parent:
            response = await module.execute_shell_command(
                """python -c "import os; print(os.environ['TRACEPARENT']); print('x'*262144)" """,
                timeout=10,
                cwd=tmp_path,
            )
        block = response.content[0]
        text = block["text"] if isinstance(block, dict) else block.text
        assert f"{parent.get_span_context().trace_id:032x}" in text
        assert "x" * 262144 in text
    finally:
        uninstrument_shell(binding)
    assert module.asyncio is original_asyncio


@pytest.mark.asyncio
async def test_non_shell_exec_preserves_environment():
    create = AsyncMock()
    shell = _ShellAsyncio(
        SimpleNamespace(asyncio=SimpleNamespace(create_subprocess_exec=create))
    )
    env = {_SITE_BOOTSTRAP_ENV: "true"}
    await shell.create_subprocess_exec("python3", "script.py", env=env)
    create.assert_awaited_once_with("python3", "script.py", env=env)


@pytest.fixture
def linux_shell(runtime_module, instrument, monkeypatch):
    if sys.platform != "linux":
        pytest.skip("Requires the Linux QwenPaw shell launcher")
    monkeypatch.delenv(COPAW_OTEL_INJECT_SHELL_TRACE, raising=False)
    return import_module("qwenpaw.agents.tools.shell").execute_shell_command


@pytest.mark.asyncio
@pytest.mark.parametrize("startup", ["site", "cli"])
async def test_linux_shell_starts_uninstrumented_python(
    linux_shell, monkeypatch, tmp_path, startup
):
    auto = import_module("opentelemetry.instrumentation.auto_instrumentation")
    paths = [str(tmp_path)]
    if startup == "cli":
        paths.append(str(Path(auto.__file__).parent))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(paths))
    monkeypatch.setenv(
        _SITE_BOOTSTRAP_ENV, "true" if startup == "site" else "false"
    )
    (tmp_path / "skill.py").write_text(
        "import os, sys\n"
        f"assert os.environ[{_SITE_BOOTSTRAP_ENV!r}] == 'false'\n"
        f"assert os.environ['PYTHONPATH'] == {str(tmp_path)!r}\n"
        "assert 'opentelemetry.sdk.trace' not in sys.modules\n"
        "assert 'opentelemetry.instrumentation.auto_instrumentation' not in sys.modules\n"
        "print('skill started')\n",
        encoding="utf-8",
    )

    response = await linux_shell("python3 skill.py", cwd=tmp_path)
    assert response.content[0].text.strip() == "skill started"


@pytest.mark.asyncio
async def test_linux_shell_propagates_parent_to_agent_chat(
    linux_shell, tracer_provider, monkeypatch, tmp_path
):
    # Observe the real CLI at startup. --help keeps the test offline.
    (tmp_path / "sitecustomize.py").write_text(
        "import os, sys\n"
        "if sys.argv[1:3] == ['agents', 'chat']:\n"
        "    print(os.getenv('TRACEPARENT'), os.getenv('COPAW_OTEL_CHILD_AGENT'))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    expected = {}
    with tracer_provider.get_tracer(__name__).start_as_current_span("parent"):
        propagate.inject(expected)
        response = await linux_shell(
            "qwenpaw agents chat --help", cwd=tmp_path
        )
    text = response.content[0].text
    assert f"{expected['traceparent']} 1" in text
    assert "Usage:" in text
