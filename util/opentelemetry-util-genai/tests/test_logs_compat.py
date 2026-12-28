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

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.semconv.schemas import Schemas
from opentelemetry.util.genai._configuration import (
    OTEL_SEMCONV_STABILITY_OPT_IN,
    is_experimental_mode,
)
from opentelemetry.util.genai.environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT,
    OTEL_INSTRUMENTATION_GENAI_EMIT_EVENT,
)
from opentelemetry.util.genai.handler import TelemetryHandler
from opentelemetry.util.genai.version import __version__

try:
    from opentelemetry.sdk.logs import (  # pylint: disable=no-name-in-module
        LoggerProvider,
    )
    from opentelemetry.sdk.logs.export import (  # pylint: disable=no-name-in-module
        InMemoryLogRecordExporter,
        SimpleLogRecordProcessor,
    )
except ImportError:
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor

    try:
        from opentelemetry.sdk._logs.export import (  # pylint: disable=no-name-in-module
            InMemoryLogRecordExporter,
        )
    except ImportError:
        from opentelemetry.sdk._logs.export import (
            InMemoryLogExporter as InMemoryLogRecordExporter,
        )


def test_import_does_not_use_deprecated_logs_module():
    # opentelemetry-api 1.46.0 deprecates opentelemetry._logs in favor of
    # opentelemetry.logs, and importing the old module warns. These two
    # modules import every module of this package that uses the logs API.
    # A fresh interpreter is needed: the warning fires on the first import.
    script = textwrap.dedent(
        """
        import opentelemetry.util.genai._upload.completion_hook
        import opentelemetry.util.genai.extended_handler
        """
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-W",
            "error:The opentelemetry._logs module is deprecated"
            ":DeprecationWarning",
            "-c",
            script,
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_handler_exports_event_with_logger_provider_scope(monkeypatch):
    monkeypatch.setenv(
        OTEL_SEMCONV_STABILITY_OPT_IN, "gen_ai_latest_experimental"
    )
    monkeypatch.setenv(
        OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, "NO_CONTENT"
    )
    monkeypatch.setenv(OTEL_INSTRUMENTATION_GENAI_EMIT_EVENT, "true")
    exporter = InMemoryLogRecordExporter()
    logger_provider = LoggerProvider(shutdown_on_exit=False)
    processor = SimpleLogRecordProcessor(exporter)
    logger_provider.add_log_record_processor(processor)
    tracer_provider = TracerProvider(shutdown_on_exit=False)

    is_experimental_mode.cache_clear()
    try:
        handler = TelemetryHandler(
            tracer_provider=tracer_provider, logger_provider=logger_provider
        )
        with handler.llm() as invocation:
            invocation.request_model = "test-model"

        (record,) = exporter.get_finished_logs()
        event_name = "gen_ai.client.inference.operation.details"
        scope = record.instrumentation_scope
        assert record.log_record.event_name == event_name
        assert scope.name == TelemetryHandler.__module__
        assert scope.version == __version__
        assert scope.schema_url == Schemas.V1_37_0.value
    finally:
        is_experimental_mode.cache_clear()
        logger_provider.shutdown()
        tracer_provider.shutdown()
