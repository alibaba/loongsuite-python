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

_SPACE = re.compile(r"[ \t\r\n]*")
# Match the same number syntax and constants as json.loads.
_INTEGER = r"(?:0|[1-9][0-9]*)"
_SCALAR = re.compile(
    rf"-?{_INTEGER}(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
    r"|true|false|null|NaN|-?Infinity"
)
# Bounded repetitions keep regex storage independent of the input length.
_CHARS = r'[^"\\\x00-\x1f]*'
_ESCAPE = r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})'
_STRING_CHUNK = re.compile(rf"{_CHARS}(?:{_ESCAPE}{_CHARS}){{0,64}}")
# Batch comma-terminated scalars, trying common integers first. Escaped
# strings, nested containers and the final item use the regular scanner.
_SIMPLE = rf'(?:{_INTEGER}|"{_CHARS}"|{_SCALAR.pattern})'
_ITEM = rf"{_SIMPLE}{_SPACE.pattern},{_SPACE.pattern}"
_KEY = rf'"{_CHARS}"{_SPACE.pattern}:{_SPACE.pattern}'
_ARRAY_ITEMS = re.compile(rf"(?:{_ITEM}){{1,32}}")
_OBJECT_ITEMS = re.compile(rf"(?:{_KEY}{_ITEM}){{1,32}}")
# Fast paths for the default and compact json.dumps separators. The last
# alternative also accepts zero, negative numbers and mixed separators.
_INTEGER_WINDOW = 1024
_INTEGER_ITEMS = re.compile(
    r"(?:[1-9][0-9]*, ){8,128}|(?:[1-9][0-9]*,){8,128}|"
    rf"(?:-?{_INTEGER}, ?){{8,64}}"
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


def _match_end(pattern: re.Pattern[str], text: str, pos: int) -> int:
    match = pattern.match(text, pos)
    if match is None:
        raise ValueError
    return match.end()


def _string_end(text: str, pos: int) -> int:
    if text[pos] != '"':
        raise ValueError
    pos += 1
    while text[pos] != '"':
        end = _match_end(_STRING_CHUNK, text, pos)
        if end == pos:
            raise ValueError
        pos = end
    return pos + 1


def _skip_integer_items(text: str, pos: int) -> int:
    """Skip complete, comma-terminated runs, leaving the last item to parse."""
    while match := _INTEGER_ITEMS.match(text, pos, pos + _INTEGER_WINDOW):
        block = match[0]
        pos = match.end()
        # Compare exact repeats of a validated block, doubling only while small.
        while str.startswith(text, block, pos):
            pos += len(block)
            if len(block) < _INTEGER_WINDOW:
                block *= 2
    return _match_end(_SPACE, text, pos)


def _value_end(text: str, pos: int, top_level: bool = False) -> int:
    """Validate one JSON value without building a tree or decoding tokens."""
    char = text[pos]
    if char == '"':
        return _string_end(text, pos)
    if char not in "[{":
        return _match_end(_SCALAR, text, pos)

    close = "]" if char == "[" else "}"
    pos = _match_end(_SPACE, text, pos + 1)
    if text[pos] == close:
        return pos + 1
    if top_level and char == "[":
        pos = _skip_integer_items(text, pos)
    items = _OBJECT_ITEMS if char == "{" else _ARRAY_ITEMS
    while True:
        while match := items.match(text, pos):
            pos = match.end()
        if char == "{":
            pos = _match_end(_SPACE, text, _string_end(text, pos))
            if text[pos] != ":":
                raise ValueError
            pos = _match_end(_SPACE, text, pos + 1)
        pos = _match_end(_SPACE, text, _value_end(text, pos))
        if text[pos] == close:
            return pos + 1
        if text[pos] != ",":
            raise ValueError
        pos = _match_end(_SPACE, text, pos + 1)


def _compact_json(value: str, limit: int) -> str | None:
    """Return compact JSON, None for overflow, or raise ValueError for text."""
    try:
        start = _match_end(_SPACE, value, 0)
        end = _value_end(value, start, top_level=True)
        if _match_end(_SPACE, value, end) != len(value):
            raise ValueError
    except IndexError as exc:
        raise ValueError from exc

    # Keep number spellings, escapes and duplicate keys intact.
    parts: list[str] = []
    quoted = escaped = False
    for char in value:
        if not quoted and char in " \t\r\n":
            continue
        if len(parts) == limit:
            return None
        parts.append(char)
        if escaped:
            escaped = False
        elif char == '"':
            quoted = not quoted
        elif quoted and char == "\\":
            escaped = True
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
