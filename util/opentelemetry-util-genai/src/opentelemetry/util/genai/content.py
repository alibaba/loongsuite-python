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

"""Length limits for captured GenAI span attributes."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable, Iterator, Mapping
from functools import lru_cache
from typing import Any

from opentelemetry.trace import Span
from opentelemetry.util.genai import utils
from opentelemetry.util.genai.extended_environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_MESSAGE_CONTENT_MAX_LENGTH,
)
from opentelemetry.util.genai.types import ContentCapturingMode

# Match quoted strings as a unit so only insignificant whitespace is removed.
_JSON_TOKEN = re.compile(r'("(?:[^"\\]*\\.)*[^"\\]*")|[ \t\r\n]+')

_CONTENT_KEYS = (
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.system_instructions",
    "gen_ai.system.instructions",  # Slop Code
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.result",
    "input.value",
    "output.value",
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


def _capture_mode() -> ContentCapturingMode:
    if not utils.is_experimental_mode():
        return ContentCapturingMode.NO_CONTENT
    return utils.get_content_capturing_mode()


def captures_span_content() -> bool:
    return _capture_mode() in (
        ContentCapturingMode.SPAN_ONLY,
        ContentCapturingMode.SPAN_AND_EVENT,
    )


class _SpanText(str):
    """Full span text with the adapter's shorter event representation."""

    event_text: str


def message_text(text: str, legacy: Callable[[str], str]) -> str:
    """Keep both representations only where an adapter previously cut text."""
    if get_content_length_limit() is None:
        return legacy(text)
    mode = _capture_mode()
    if mode == ContentCapturingMode.SPAN_ONLY:
        return text
    event_text = legacy(text)
    if mode != ContentCapturingMode.SPAN_AND_EVENT or event_text == text:
        return event_text
    full = _SpanText(text)
    full.event_text = event_text
    return full


def event_fields(items: list[tuple[str, Any]]) -> dict[str, Any]:
    """Select the original event values during dataclass serialization."""
    return {
        key: value.event_text if isinstance(value, _SpanText) else value
        for key, value in items
    }


def content_attributes(
    key: str, value: Any, *, compact_json: bool = False, local_limit: int = 0
) -> dict[str, Any]:
    """Limit one serialized value without changing the event or application data."""
    limit = get_content_length_limit()
    if limit is not None and local_limit > 0:
        limit = min(limit or local_limit, local_limit)
    if not limit or not isinstance(value, str) or len(value) <= limit:
        return {key: value}

    # GenAI Util already emits compact JSON. Adapters may pass JSON strings
    # with whitespace, or plain text in the same field.
    structured = compact_json
    if not structured and value.lstrip().startswith(("{", "[", '"')):
        try:
            # Validate without converting numbers or serializing a lossy dict.
            json.loads(value, parse_int=str, parse_float=str)
        except RecursionError:
            structured = True
        except ValueError:
            pass
        else:
            compact = _JSON_TOKEN.sub(r"\1", value)
            if len(compact) <= limit:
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
        for key in _CONTENT_KEYS:
            value = attributes.get(key)
            if isinstance(value, str) and len(value) > limit:
                yield key, content_attributes(key, value)


def limit_content_attributes(attributes: dict[str, Any]) -> dict[str, Any]:
    """Limit a local dictionary before writing it to a span."""
    for key, replacement in content_updates(attributes):
        del attributes[key]
        attributes.update(replacement)
    return attributes
