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

import datetime
import os

from mcp.types import (
    AudioContent,
    BlobResourceContents,
    CallToolResult,
    CompleteResult,
    Completion,
    EmbeddedResource,
    GetPromptResult,
    ImageContent,
    PromptMessage,
    ReadResourceResult,
    ResourceLink,
    TextContent,
    TextResourceContents,
)
from pydantic import AnyUrl

import opentelemetry.instrumentation.mcp.handler as handler
from opentelemetry.instrumentation.mcp.handler import RequestHandler
from opentelemetry.instrumentation.mcp.utils import (
    _get_content_size,
    _get_resource_result_size,
    _parse_max_attribute_length,
    _safe_json_dumps,
)
from opentelemetry.util.genai.content import get_content_length_limit


def test_output_limit_omits_json(monkeypatch, request):
    monkeypatch.setenv(
        "OTEL_INSTRUMENTATION_GENAI_MESSAGE_CONTENT_MAX_LENGTH", "5"
    )
    get_content_length_limit.cache_clear()
    request.addfinalizer(get_content_length_limit.cache_clear)
    attrs, error = RequestHandler(
        "tools/call", None, None
    )._get_output_attributes({"ok": True})
    assert error is None
    assert "output.value" not in attrs
    assert attrs["loongsuite.output.value.limit_action"] == "omitted"


def test_safe_json_dumps():
    obj = {"a": "b", "c": "d"}
    result = _safe_json_dumps(obj)
    assert result == '{"a": "b", "c": "d"}'

    obj = {"a": "b", "c": "d"}
    result = _safe_json_dumps(obj, max_length=3)
    assert result == '{"a'

    obj = {"a": "b", "c": "d" * 10000000}
    result = _safe_json_dumps(obj, max_length=10000)
    assert len(result) == 10000
    assert result[:18] == '{"a": "b", "c": "d'

    # not json serializable
    obj = {"time": datetime.datetime.now()}
    result = _safe_json_dumps(obj, max_length=10000)
    assert result == ""


def test_parse_max_attribute_length():
    assert _parse_max_attribute_length() == 1024 * 1024

    os.environ[
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT_MAX_LENGTH"
    ] = "10000"
    assert _parse_max_attribute_length() == 10000

    os.environ[
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT_MAX_LENGTH"
    ] = "0"
    assert _parse_max_attribute_length() == 1024 * 1024

    os.environ[
        "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT_MAX_LENGTH"
    ] = "abc"
    assert _parse_max_attribute_length() == 1024 * 1024


def test_calculate_response_size():
    handler._has_mcp_types = True
    assert RequestHandler._calculate_response_size(None) is None
    assert RequestHandler._calculate_response_size(1) is None
    assert RequestHandler._calculate_response_size("1") is None
    assert RequestHandler._calculate_response_size(True) is None
    assert RequestHandler._calculate_response_size(False) is None

    text_resource_contents = TextResourceContents(
        text="123", uri=AnyUrl("config://123")
    )
    blob_resource_contents = BlobResourceContents(
        blob="1234567890", uri=AnyUrl("config://123")
    )
    assert (
        _get_resource_result_size(
            ReadResourceResult(contents=[text_resource_contents])
        )
        == 3
    )
    assert (
        _get_resource_result_size(
            ReadResourceResult(contents=[blob_resource_contents])
        )
        == 10
    )

    text_content = TextContent(type="text", text="123")
    audio_content = AudioContent(
        type="audio", data="123456", mimeType="audio/wav"
    )
    image_content = ImageContent(
        type="image", data="1234567890", mimeType="base64"
    )
    resource_link = ResourceLink(
        name="hello", uri=AnyUrl("config://123"), type="resource_link"
    )
    embedded_resource = EmbeddedResource(
        type="resource", resource=text_resource_contents
    )

    assert _get_content_size(text_content) == 3
    assert _get_content_size(audio_content) == 6
    assert _get_content_size(image_content) == 10
    assert _get_content_size(resource_link) == 0
    assert _get_content_size(embedded_resource) == 0

    call_tool_result = CallToolResult(
        content=[
            text_content,
            audio_content,
            image_content,
            resource_link,
            embedded_resource,
        ],
        isError=False,
    )
    assert (
        RequestHandler._calculate_response_size(call_tool_result)
        == 3 + 6 + 10 + 0 + 0
    )

    get_prompt_result = GetPromptResult(
        messages=[PromptMessage(role="user", content=text_content)]
    )
    assert RequestHandler._calculate_response_size(get_prompt_result) == 3

    complete_result = CompleteResult(
        completion=Completion(values=["123", "456"])
    )
    assert RequestHandler._calculate_response_size(complete_result) == 3 + 3
