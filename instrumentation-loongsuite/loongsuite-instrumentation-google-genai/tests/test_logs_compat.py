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

import subprocess
import sys
import textwrap


def test_instrumentation_does_not_import_deprecated_logs_module():
    # opentelemetry-api 1.46.0 deprecates opentelemetry._logs in favor of
    # opentelemetry.logs. Only the instrumentation's own imports are checked,
    # in a fresh interpreter so that none of its modules are cached yet.
    script = textwrap.dedent(
        """
        import builtins
        import importlib.util

        original_import = builtins.__import__
        offenders = set()

        def recording_import(name, globals=None, locals=None, fromlist=(), level=0):
            importer = (globals or {}).get("__name__", "")
            if importer.startswith(
                "opentelemetry.instrumentation.google_genai"
            ) and (
                name == "opentelemetry._logs"
                or (name == "opentelemetry" and "_logs" in (fromlist or ()))
            ):
                offenders.add(importer)
            return original_import(name, globals, locals, fromlist, level)

        builtins.__import__ = recording_import
        import opentelemetry.instrumentation.google_genai

        if importlib.util.find_spec("opentelemetry.logs"):
            assert not offenders, offenders
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
