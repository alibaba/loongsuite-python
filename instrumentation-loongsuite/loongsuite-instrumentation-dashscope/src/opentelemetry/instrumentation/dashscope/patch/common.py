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

"""Common utility functions for DashScope patch wrappers."""

from __future__ import annotations

import inspect
import logging
from contextlib import contextmanager

from opentelemetry.util.genai.types import Error

logger = logging.getLogger(__name__)


@contextmanager
def _suppress_instrumentation_errors():
    """Telemetry failures must not change an SDK result or exception."""
    try:
        yield
    except Exception:
        logger.exception("Error recording DashScope telemetry")


@contextmanager
def _record_call_error(invocation, fail):
    """Report an SDK error without masking it if the handler also fails."""
    try:
        yield
    except Exception as exc:
        with _suppress_instrumentation_errors():
            fail(invocation, Error(message=str(exc), type=type(exc)))
        raise


def _is_streaming_response(result):
    """Check if the result is a streaming response."""
    return inspect.isgenerator(result) or inspect.isasyncgen(result)
