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

"""Length limits for tool arguments and results on GenAI spans."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterator, Mapping
from functools import lru_cache
from typing import Any

from opentelemetry.trace import Span
from opentelemetry.util.genai import utils
from opentelemetry.util.genai.extended_environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_MESSAGE_CONTENT_MAX_LENGTH,
)
from opentelemetry.util.genai.types import ContentCapturingMode

# Exclude ordinary text such as "[INFO] ..." before scanning a JSON prefix.
_JSON_START = re.compile(
    r'[ \t\r\n]*(?:"|\{[ \t\r\n]*["}]|'
    r'\[[ \t\r\n]*(?:["{\[\]0-9-]|true|false|null))'
)
_JSON_SCALAR = re.compile(
    r"[ \t\r\n]*(true|false|null|-?(?:0|[1-9][0-9]*)"
    r"(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)[ \t\r\n]*"
)

_TOOL_KEYS = (
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.result",
)


@lru_cache(maxsize=1)
def get_content_length_limit() -> int | None:
    """Return None for legacy behavior, zero for unlimited, or a character limit."""
    name = OTEL_INSTRUMENTATION_GENAI_MESSAGE_CONTENT_MAX_LENGTH
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    if value.lower() == "unlimited":
        return 0
    try:
        limit = int(value)
        if limit > 0:
            return limit
    except ValueError:
        pass
    logging.getLogger(__name__).warning(
        "Expected a positive integer or 'unlimited' for %s. Keeping existing limits.",
        name,
    )
    return None


def captures_span_content() -> bool:
    """Respect runtime overrides of the GenAI capture policy."""
    if not utils.is_experimental_mode():
        return False
    return utils.get_content_capturing_mode() in (
        ContentCapturingMode.SPAN_ONLY,
        ContentCapturingMode.SPAN_AND_EVENT,
    )


def _compact_json(value: str, limit: int) -> str | None:
    """Return compact JSON, None for overflow, or raise ValueError for text."""
    if not _JSON_START.match(value):
        scalar = _JSON_SCALAR.fullmatch(value)
        if not scalar:
            raise ValueError
        start, end = scalar.span(1)
        return value[start:end] if end - start <= limit else None

    # Stop at the first character over budget, even inside a quoted string.
    parts: list[str] = []
    quoted = escaped = False
    for char in value:
        if not quoted and char in " \t\r\n":
            continue
        if len(parts) == limit:
            # A JSON prefix followed by prose is still plain text.
            end = len(value) - 1
            while value[end] in " \t\r\n":
                end -= 1
            if value[end] != {"[": "]", "{": "}", '"': '"'}[parts[0]]:
                raise ValueError
            return None
        parts.append(char)
        if escaped:
            escaped = False
        elif char == '"':
            quoted = not quoted
        elif quoted and char == "\\":
            escaped = True

    # Only materialize a parse tree for a value small enough to export.
    json.loads(value, parse_int=str, parse_float=str)
    return "".join(parts)


def content_attributes(
    key: str, value: Any, *, compact_json: bool = False, local_limit: int = 0
) -> dict[str, Any]:
    """Limit one serialized value without changing the event or application data."""
    limit = get_content_length_limit()
    if limit is not None and local_limit > 0:
        limit = min(limit or local_limit, local_limit)
    if (
        key not in _TOOL_KEYS
        or not limit
        or not isinstance(value, str)
        or len(value) <= limit
    ):
        return {key: value}

    # GenAI Util already emits compact JSON. Adapters may pass JSON strings
    # with whitespace, or plain text in the same field.
    structured = compact_json
    if not structured:
        try:
            compact = _compact_json(value, limit)
        except RecursionError:
            structured = True
        except ValueError:
            pass
        else:
            if compact is not None:
                return {key: compact}
            structured = True

    prefix = "loongsuite." + key.removeprefix("gen_ai.")
    attributes: dict[str, Any] = {
        f"{prefix}.original_length": len(value),
        f"{prefix}.limit_action": "omitted" if structured else "truncated",
    }
    if not structured:
        attributes[key] = value[:limit]
    return attributes


def set_content_attribute(span: Span, key: str, value: str) -> None:
    """Write a captured value and any overflow markers to a span."""
    if not get_content_length_limit():
        span.set_attribute(key, value)
        return
    for name, item in content_attributes(key, value).items():
        span.set_attribute(name, item)


def content_updates(
    attributes: Mapping[str, Any],
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield replacements for oversized fields, including on framework-owned spans."""
    limit = get_content_length_limit()
    if limit:
        for key in _TOOL_KEYS:
            value = attributes.get(key)
            if isinstance(value, str) and len(value) > limit:
                yield key, content_attributes(key, value)
