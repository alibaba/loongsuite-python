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


def test_import_does_not_use_deprecated_logs_module():
    # opentelemetry-api 1.46.0 deprecates opentelemetry._logs in favor of
    # opentelemetry.logs, and importing the old module warns. A fresh
    # interpreter is needed: the warning fires on the first import only.
    completed = subprocess.run(
        [
            sys.executable,
            "-W",
            "error:The opentelemetry._logs module is deprecated"
            ":DeprecationWarning",
            "-c",
            "import opentelemetry.instrumentation.google_genai",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
