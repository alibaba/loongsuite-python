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


from unittest.mock import AsyncMock, Mock

import pytest

from opentelemetry import context
from opentelemetry.instrumentation.dashscope import patch
from opentelemetry.instrumentation.dashscope.utils import (
    _SKIP_INSTRUMENTATION_KEY,
)


@pytest.mark.parametrize(
    "wrapper, operation",
    [
        (patch.wrap_generation_call, "llm"),
        (patch.wrap_multimodal_conversation_call, "llm"),
        (patch.wrap_text_embedding_call, "embedding"),
        (patch.wrap_text_rerank_call, "rerank"),
        (patch.wrap_image_synthesis_call, "llm"),
        (patch.wrap_image_synthesis_async_call, "llm"),
        (patch.wrap_image_synthesis_wait, "llm"),
        (patch.wrap_video_synthesis_call, "llm"),
        (patch.wrap_video_synthesis_async_call, "llm"),
        (patch.wrap_video_synthesis_wait, "llm"),
        (patch.wrap_speech_synthesis_call, "llm"),
        (patch.wrap_speech_synthesis_v2_call, "llm"),
    ],
)
def test_sdk_error_is_reported_without_retrying(wrapper, operation):
    failure = TimeoutError("request sent")
    sdk = Mock(side_effect=[failure, "unexpected retry"])
    handler = Mock()
    kwargs = {"model": "model", "task": "task-id"}
    with pytest.raises(TimeoutError) as caught:
        wrapper(sdk, None, (), kwargs, handler)
    assert caught.value is failure
    sdk.assert_called_once_with(**kwargs)
    getattr(handler, f"fail_{operation}").assert_called_once()
    assert not context.get_value(_SKIP_INSTRUMENTATION_KEY)


@pytest.mark.asyncio
async def test_aio_generation_keeps_original_error_when_failure_reporting_fails():
    failure = TimeoutError("request sent")
    sdk = AsyncMock(side_effect=[failure, "unexpected retry"])
    handler = Mock()
    handler.fail_llm.side_effect = RuntimeError("telemetry unavailable")
    with pytest.raises(TimeoutError) as caught:
        await patch.wrap_aio_generation_call(
            sdk, None, (), {"model": "qwen-plus"}, handler
        )
    assert caught.value is failure
    sdk.assert_awaited_once()
    handler.fail_llm.assert_called_once()


def test_failed_usage_extraction_still_ends_span_and_returns_response():
    class Response:
        @property
        def usage(self):
            raise ValueError("unreadable usage")

    response = Response()
    sdk = Mock(side_effect=[response, "unexpected retry"])
    handler = Mock()
    result = patch.wrap_text_embedding_call(
        sdk, None, (), {"model": "text-embedding-v3"}, handler
    )
    assert result is response
    sdk.assert_called_once()
    handler.stop_embedding.assert_called_once()


def test_failed_stop_preserves_the_original_response():
    response = object()
    sdk = Mock(side_effect=[response, "unexpected retry"])
    handler = Mock()
    handler.stop_rerank.side_effect = RuntimeError("telemetry unavailable")
    result = patch.wrap_text_rerank_call(
        sdk, None, (), {"model": "gte-rerank"}, handler
    )
    assert result is response
    sdk.assert_called_once()
    handler.stop_rerank.assert_called_once()


@pytest.mark.parametrize(
    "wrapper",
    [patch.wrap_video_synthesis_wait, patch.wrap_image_synthesis_wait],
)
def test_wait_without_task_id_does_not_retry(wrapper):
    sdk = Mock(side_effect=[ValueError("missing task"), "unexpected retry"])
    with pytest.raises(ValueError, match="missing task"):
        wrapper(sdk, None, (), {}, Mock())
    sdk.assert_called_once()


def test_image_setup_error_restores_context_before_fallback():
    sdk = Mock(return_value="result")
    handler = Mock()
    handler.start_llm.side_effect = RuntimeError("telemetry unavailable")
    assert (
        patch.wrap_image_synthesis_call(
            sdk, None, (), {"model": "wanx"}, handler
        )
        == "result"
    )
    sdk.assert_called_once()
    assert not context.get_value(_SKIP_INSTRUMENTATION_KEY)
