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

from __future__ import annotations

from opentelemetry import trace as trace_api
from opentelemetry.instrumentation.dify.env_utils import (
    is_capture_content_enabled,
)
from opentelemetry.instrumentation.dify.semconv import (
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OUTPUT_MESSAGES,
    INPUT_VALUE,
    OUTPUT_VALUE,
)
from opentelemetry.util.genai.content import (
    content_attributes,
    get_content_length_limit,
)

content_key = [
    INPUT_VALUE,
    OUTPUT_VALUE,
    "gen_ai.request.tool_calls",
    "gen_ai.request.stop_sequences",
    "tool.parameters",
    "vector_search.query",
    "full_text_search.query",
]

content_prefixes_key = [
    "gen_ai.prompts",
    "gen_ai.completions",
    "retrieval.documents",
    "vector_search.document",
    "embedding.embeddings",
    "reranker.input_documents",
    "reranker.output_documents",
    "reranker.query",
]

max_content_length = 4 * 1024


def set_dict_value(attr: dict, key: str, value: str) -> None:
    if not is_capture_content_enabled():
        attr[key] = to_size(value) if is_content_key(key) else value
    elif key in (
        INPUT_VALUE,
        OUTPUT_VALUE,
        GEN_AI_INPUT_MESSAGES,
        GEN_AI_OUTPUT_MESSAGES,
        "tool.parameters",
    ):
        attr.update(content_attributes(key, value))
    else:
        attr[key] = value


def set_span_value(span: trace_api.Span, key: str, value: str) -> None:
    attributes = {}
    set_dict_value(attributes, key, value)
    for name, item in attributes.items():
        span.set_attribute(name, item)


def is_content_key(key: str) -> bool:
    return (key in content_key) or any(
        key.startswith(prefix) for prefix in content_prefixes_key
    )


def process_content(content: str | None) -> str:
    if is_capture_content_enabled():
        if (
            get_content_length_limit() is None
            and content is not None
            and len(content) > max_content_length
        ):
            content = content[:max_content_length] + "..."
        return content
    elif content is None:
        return "<0size>"
    else:
        return to_size(content)


def to_size(content: str) -> str:
    if content is None:
        return "<0size>"
    size = len(content)
    return f"<{size}size>"
