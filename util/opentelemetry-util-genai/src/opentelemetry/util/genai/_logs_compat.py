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

# LoongSuite Extension

"""The OpenTelemetry logs API, from the module that provides it.

opentelemetry-api 1.46.0 publishes the logs API as ``opentelemetry.logs``.
It keeps ``opentelemetry._logs`` as a deprecated alias that emits a
``DeprecationWarning`` when it is imported and will be removed in a later
release. Earlier releases only have ``opentelemetry._logs``.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Every supported opentelemetry-api release has this module, and in
    # 1.46.0 and later it exports the same classes as opentelemetry.logs.
    from opentelemetry._logs import (
        Logger,
        LoggerProvider,
        LogRecord,
        get_logger_provider,
    )
else:
    try:
        from opentelemetry.logs import (  # pylint: disable=no-name-in-module
            Logger,
            LoggerProvider,
            LogRecord,
            get_logger_provider,
        )
    except ImportError:  # opentelemetry-api < 1.46.0
        from opentelemetry._logs import (
            Logger,
            LoggerProvider,
            LogRecord,
            get_logger_provider,
        )

__all__ = ["LogRecord", "Logger", "LoggerProvider", "get_logger_provider"]
