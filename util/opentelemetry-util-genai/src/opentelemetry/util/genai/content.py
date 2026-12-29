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

"""Length limits for captured GenAI span content."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict
from functools import lru_cache
from json.encoder import encode_basestring
from typing import Any

from typing_extensions import TypeGuard

from opentelemetry.trace import Span
from opentelemetry.util.genai import utils
from opentelemetry.util.genai.extended_environment_variables import (
    OTEL_INSTRUMENTATION_GENAI_MESSAGE_CONTENT_MAX_LENGTH,
)
from opentelemetry.util.genai.types import (
    ContentCapturingMode,
    InputMessage,
    Text,
)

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

MESSAGE_KEYS = (
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.system_instructions",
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
    key: str,
    value: Any,
    *,
    compact_json: bool = False,
    local_limit: int = 0,
    is_chain: bool = False,
) -> dict[str, Any]:
    """Limit one serialized value without changing the event or application data."""
    limit = get_content_length_limit()
    if limit is not None and local_limit > 0:
        limit = min(limit or local_limit, local_limit)
    # Generic input/output keys also occur on spans unrelated to chains.
    is_content_key = (
        (is_chain and key in ("input.value", "output.value"))
        or key in _TOOL_KEYS
        or key in MESSAGE_KEYS
    )
    if (
        not is_content_key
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

    return _limited(key, len(value), None if structured else value[:limit])


def _limited(key: str, length: int, value: str | None) -> dict[str, Any]:
    prefix = "loongsuite." + key.removeprefix("gen_ai.")
    attributes: dict[str, Any] = {
        f"{prefix}.original_length": length,
        f"{prefix}.limit_action": "omitted" if value is None else "truncated",
    }
    if value is not None:
        attributes[key] = value
    return attributes


def escaped_length(text: str, start: int = 0) -> int:
    """Count JSON-escaped characters from start without copying a large suffix."""
    if not start and len(text) <= 8192:
        return len(encode_basestring(text)) - 2
    return sum(
        len(encode_basestring(text[i : i + 8192])) - 2
        for i in range(start, len(text), 8192)
    )


# After the budget is exhausted, count ordinary chat history without
# constructing a dictionary and JSON string for every discarded turn.
_TEXT_OVERHEAD = len(
    utils.gen_ai_json_dumps(asdict(InputMessage("", [Text("")])))
)


def _plain_input(message: Any) -> bool:
    return (
        message.__class__ is InputMessage
        and len(message.parts) == 1
        and message.parts[0].__class__ is Text
        and isinstance(message.parts[0].content, str)
        and isinstance(message.role, str)
    )


def _is_dict(value: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(value, dict)


def _encode_message(message: Any, limit: int) -> tuple[str, int]:
    """Count oversized strings in chunks, including JSON escapes."""
    extra = 0

    def part_value(part: Any) -> Any:
        nonlocal extra
        if not _is_dict(part):
            return part
        for key, value in part.items():
            if not isinstance(value, (str, bytes)) or len(value) <= limit:
                continue
            if isinstance(value, bytes):
                extra += 4 * ((len(value) + 2) // 3)  # base64
            else:
                extra += escaped_length(value)
            # This item cannot fit. Only its original length is needed.
            part = {**part, key: ""}
        return part

    if _is_dict(message) and message.get("parts"):
        parts = [part_value(p) for p in message["parts"]]
        message = {**message, "parts": parts}
    elif _is_dict(message) and _is_dict(message.get("message")):
        message = {**message, "message": part_value(message["message"])}
    else:
        message = part_value(message)
    value = utils.gen_ai_json_dumps(message)
    return value, len(value) + extra


def _text_prefix(text: str, room: int) -> str:
    """Fit the longest prefix, measuring escapes only within the budget."""
    end = min(len(text), room)
    if escaped_length(text[:end]) <= room:
        return text[:end]
    low = 0
    while low + 1 < end:
        mid = (low + end) // 2
        size = escaped_length(text[low:mid])
        if size <= room:
            low = mid
            room -= size
        else:
            end = mid
    return text[:low]


def _fit_text(message: Any, budget: int) -> str | None:
    """Prefer visible text over reasoning without splitting structured parts."""
    if not _is_dict(message):
        return None
    # Provider choices wrap the assistant text in a nested message.
    nested = message.get("message")
    if _is_dict(nested) and isinstance(nested.get("content"), str):
        trimmed = {**nested, "content": ""}
        choice = {**message, "message": trimmed}
        room = budget - len(utils.gen_ai_json_dumps(choice))
        prefix = _text_prefix(nested["content"], max(0, room))
        if not prefix:
            return None
        trimmed["content"] = prefix
        return utils.gen_ai_json_dumps(choice)

    parts = message.get("parts")
    kept: list[dict[str, Any]] = []
    if parts is not None:
        budget -= len(utils.gen_ai_json_dumps({**message, "parts": kept}))
    for part in parts if parts is not None else [message]:
        if not _is_dict(part):
            continue
        if part.get("type") != "text" and not (
            parts is None
            and part.get("role") in ("user", "assistant", "system")
        ):
            continue
        text = part.get("content")
        if not isinstance(text, str) or not text:
            continue
        budget -= len(utils.gen_ai_json_dumps({**part, "content": ""}))
        if budget <= 0:
            break
        prefix = _text_prefix(text, budget)
        if prefix:
            kept.append({**part, "content": prefix})
        if len(prefix) < len(text):
            break
        budget -= escaped_length(prefix) + 1  # comma
    if not kept:
        return None
    return utils.gen_ai_json_dumps(
        {**message, "parts": kept} if parts is not None else kept[0]
    )


def message_attributes(
    key: str,
    messages: Sequence[Any],
    *,
    dumps: Callable[[Any], str] = utils.gen_ai_json_dumps,
    convert: Callable[[Any], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Keep recent inputs and leading output choices in their original order."""
    limit = get_content_length_limit()
    if not limit or key not in MESSAGE_KEYS:
        return {
            key: dumps([convert(m) for m in messages] if convert else messages)
        }

    # Preserve the adapter's encoder for provider-specific objects.
    if (
        not isinstance(messages, list)
        or not messages
        or (convert is None and not _is_dict(messages[0]))
    ):
        return content_attributes(key, dumps(messages))

    inputs = key == "gen_ai.input.messages"
    kept: list[str] = []
    length = 2  # array brackets
    try:
        for index, message in enumerate(
            reversed(messages) if inputs else messages
        ):
            if index and length > limit and _plain_input(message):
                length += (
                    _TEXT_OVERHEAD
                    + escaped_length(message.role)
                    + escaped_length(message.parts[0].content)
                    + 1
                )
                continue
            if convert:
                message = convert(message)
            encoded, size = _encode_message(message, limit)
            length += size + (index > 0)
            if length <= limit:
                kept.append(encoded)
            elif index == 0:
                text = _fit_text(message, limit - 2)
                if text:
                    kept.append(text)
    except (TypeError, ValueError, OverflowError, RecursionError):
        prefix = "loongsuite." + key.removeprefix("gen_ai.")
        return {f"{prefix}.limit_action": "omitted"}
    if inputs:
        kept.reverse()
    value = "[" + ",".join(kept) + "]"
    if length <= limit:
        return {key: value}
    return _limited(key, length, value if kept else None)


def set_content_attribute(span: Span, key: str, value: str) -> None:
    """Write a captured value and any overflow markers to a span."""
    if not get_content_length_limit():
        span.set_attribute(key, value)
        return
    for name, item in content_attributes(key, value).items():
        span.set_attribute(name, item)


def content_updates(
    attributes: Mapping[str, Any],
    *,
    is_llm: bool = False,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield replacements for oversized fields, including on framework-owned spans."""
    limit = get_content_length_limit()
    if limit:
        for key in _TOOL_KEYS + (MESSAGE_KEYS if is_llm else ()):
            value = attributes.get(key)
            if isinstance(value, str) and len(value) > limit:
                yield key, content_attributes(key, value)
