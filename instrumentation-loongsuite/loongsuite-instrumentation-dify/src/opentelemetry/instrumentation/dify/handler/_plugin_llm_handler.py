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

import json
import time
from copy import deepcopy
from io import StringIO
from logging import getLogger
from typing import Any, Callable, Dict, Generator, Mapping, Optional, Tuple

from opentelemetry import trace as trace_api
from opentelemetry.instrumentation.dify._base_wrapper import LLMBaseWrapper
from opentelemetry.instrumentation.dify.capture_content import (
    process_content,
    set_dict_value,
)
from opentelemetry.instrumentation.dify.env_utils import (
    is_capture_content_enabled,
)
from opentelemetry.instrumentation.dify.semconv import (
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OUTPUT_MESSAGES,
    SpanKindValues,
)
from opentelemetry.trace.status import Status, StatusCode
from opentelemetry.util.genai import content as genai_content

logger = getLogger(__name__)


def _finish_buffer(buffer: StringIO) -> str:
    """Release the stream buffer before encoding the messages."""
    with buffer:
        return buffer.getvalue()


class PluginLLMHandler(LLMBaseWrapper):
    # 最大内容长度限制
    MAX_CONTENT_LEN = 50000

    def __init__(self, tracer: trace_api.Tracer):
        super().__init__(tracer)

    def extract_input_attributes(
        self, kwargs: Mapping[str, Any]
    ) -> Tuple[Dict[str, Any], str]:
        try:
            # 基础属性
            attributes = {
                "gen_ai.span.kind": "LLM",
                "gen_ai.operation.name": "CHAT",  # 默认为 CHAT 类型
                "gen_ai.system": kwargs.get("provider"),
                "gen_ai.model_name": kwargs.get("model"),
                "gen_ai.request.model": kwargs.get("model"),
                "gen_ai.request.is_stream": kwargs.get("stream", True),
                "input.value": str(kwargs.get("prompt_messages", [])),
                "component.name": "dify",
            }
            set_dict_value(
                attributes,
                "input.value",
                str(kwargs.get("prompt_messages", [])),
            )

            # 处理 model_parameters
            model_parameters = kwargs.get("model_parameters", {})
            if model_parameters:
                attributes.update(
                    {
                        "gen_ai.request.parameters": str(model_parameters),
                        "gen_ai.request.temperature": model_parameters.get(
                            "temperature"
                        ),
                        "gen_ai.request.top_p": model_parameters.get("top_p"),
                        "gen_ai.request.max_tokens": model_parameters.get(
                            "max_tokens"
                        ),
                    }
                )

            # 处理 stop sequences
            stop = kwargs.get("stop")
            if stop:
                set_dict_value(
                    attributes, "gen_ai.request.stop_sequences", stop
                )

            # 处理 tools
            tools = kwargs.get("tools")
            if tools:
                set_dict_value(
                    attributes, "gen_ai.request.tool_calls", str(tools)
                )

            # 处理 prompt messages
            attributes.update(
                genai_content.message_attributes(
                    GEN_AI_INPUT_MESSAGES,
                    self._get_input_messages(kwargs),
                    dumps=json.dumps,
                )
            )

            return attributes, kwargs.get("model")
        except Exception:
            return {}, "Unknown"

    def _get_input_messages(self, kwargs) -> list:
        prompt_messages = kwargs.get("prompt_messages", [])
        input_messages = []
        for message in prompt_messages:
            role = getattr(message, "role", None)
            if not role:
                continue
            role_val = getattr(role, "value", None)
            if not role_val:
                continue
            if role_val == "tool":
                input_message = {
                    "role": role_val,
                    "parts": [
                        {
                            "type": "tool_call_response",
                            "id": getattr(
                                message, "tool_call_id", "unknown_tool_id"
                            ),
                            "result": process_content(
                                str(getattr(message, "content", None))
                            ),
                        }
                    ],
                }
                input_messages.append(input_message)
            else:
                input_message = {
                    "role": role_val,
                    "parts": [
                        {
                            "type": "text",
                            "content": process_content(
                                str(getattr(message, "content", None))
                            ),
                        }
                    ],
                }
                input_messages.append(input_message)
        return input_messages

    def append_chunk_content(
        self,
        chunk: Any,
        content: StringIO,
        limit: Optional[int],
        legacy: Optional[StringIO] = None,
    ) -> Tuple[Optional[StringIO], int]:
        """Share the prefix until the two fields need different chunks."""
        size = content.tell()
        if limit is None and size >= self.MAX_CONTENT_LEN:
            return legacy, 0
        delta = getattr(chunk, "delta", None)
        message = delta and getattr(delta, "message", None)
        value = message and getattr(message, "content", None)
        if not value:
            return legacy, 0
        text = str(value)
        end = size + len(text)
        if limit is None:
            if end <= self.MAX_CONTENT_LEN:
                content.write(text)
            return legacy, 0

        # output.value skips whole chunks that do not fit, even mid-stream.
        if legacy is None and (
            end > self.MAX_CONTENT_LEN or (limit and end > limit)
        ):
            legacy = StringIO()
            legacy.write(content.getvalue())
        if (
            legacy is not None
            and legacy.tell() + len(text) <= self.MAX_CONTENT_LEN
        ):
            legacy.write(text)
        if limit and end > limit:
            room = limit - size
            content.write(text[:room])
            return legacy, genai_content.escaped_length(text, room)
        content.write(text)
        return legacy, 0

    def extract_output_attributes(
        self,
        chunk: Any,
        content: str,
        is_last_chunk: bool = False,
        legacy_content: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], int, int]:
        try:
            attributes = {}
            input_tokens = 0
            output_tokens = 0

            output_message = {"role": "assistant", "parts": []}

            # 只在最后一个 chunk 中获取完整的响应信息
            if is_last_chunk:
                if legacy_content is None:
                    legacy_content = content
                if legacy_content:
                    set_dict_value(attributes, "output.value", legacy_content)
                if content:
                    output_message["parts"].append(
                        {
                            "type": "text",
                            "content": process_content(str(content)),
                        }
                    )

                # 获取模型信息
                model = getattr(chunk, "model", None)
                if model:
                    attributes["gen_ai.response.model"] = model
                    attributes["gen_ai.model_name"] = model

                # 获取 delta 中的其他属性
                delta = getattr(chunk, "delta", None)
                if delta:
                    message = getattr(delta, "message", None)
                    if message:
                        # 获取 tool_calls
                        tool_calls = getattr(message, "tool_calls", None)
                        if tool_calls:
                            for tool_call in tool_calls:
                                function = getattr(tool_call, "function", None)
                                if not function:
                                    continue
                                output_message["parts"].append(
                                    {
                                        "type": "tool_call",
                                        "id": getattr(
                                            tool_call, "id", "unknown_tool_id"
                                        ),
                                        "name": process_content(
                                            getattr(
                                                function,
                                                "name",
                                                "unknown_tool_name",
                                            )
                                        ),
                                        "arguments": process_content(
                                            json.dumps(
                                                getattr(
                                                    function, "arguments", {}
                                                )
                                            )
                                        ),
                                    }
                                )

                    # 获取 finish_reason
                    finish_reason = getattr(delta, "finish_reason", None)
                    if finish_reason:
                        attributes["gen_ai.response.finish_reason"] = (
                            finish_reason
                        )
                        output_message["finish_reason"] = finish_reason

                    # 获取 usage
                    usage = getattr(delta, "usage", None)
                    if usage:
                        # 获取 token 相关参数
                        input_tokens = getattr(usage, "prompt_tokens", 0)
                        output_tokens = getattr(usage, "completion_tokens", 0)
                        total_tokens = getattr(usage, "total_tokens", 0)

                        # 设置到 attributes 中
                        attributes["gen_ai.usage.input_tokens"] = input_tokens
                        attributes["gen_ai.usage.output_tokens"] = (
                            output_tokens
                        )
                        attributes["gen_ai.usage.total_tokens"] = total_tokens

            attributes.update(
                genai_content.message_attributes(
                    GEN_AI_OUTPUT_MESSAGES, [output_message], dumps=json.dumps
                )
            )
            return attributes, input_tokens, output_tokens
        except Exception:
            return {}, 0, 0

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[type, Any],
        kwargs: Mapping[str, Any],
    ) -> Any:
        model = "Unknown"
        span = None
        try:
            # Extract input attributes
            attributes, model = self.extract_input_attributes(kwargs)
            span_name = "invoke_llm"
            span = self.tracer.start_span(span_name)
            span.set_attributes(attributes)
            # Create a deep copy of credentials to avoid modifying the original
            credentials = deepcopy(kwargs.get("credentials", {}))
            # Get trace headers and update credentials
            trace_headers = self.get_trace_headers(span)
            if trace_headers:
                credentials["extra_headers"] = trace_headers
            # Update kwargs with modified credentials
            kwargs = dict(kwargs)
            kwargs["credentials"] = credentials
        except Exception:
            logger.debug(
                "Exception occurred during span initialization", exc_info=True
            )
            # span will be handled in finally block

        try:
            first_chunk_time = time.time()
            result = wrapped(*args, **kwargs)
            if isinstance(result, Generator):
                content = StringIO()
                limit = (
                    genai_content.get_content_length_limit()
                    if is_capture_content_enabled()
                    else None
                )
                legacy = None
                omitted = 0
                is_first_chunk = True
                last_chunk = None

                for chunk in result:
                    yield chunk
                    last_chunk = chunk
                    try:
                        legacy, skipped = self.append_chunk_content(
                            chunk, content, limit, legacy
                        )
                        omitted += skipped
                    except Exception:
                        logger.debug(
                            "Failed to collect chunk content", exc_info=True
                        )
                    if is_first_chunk:
                        ttfc = time.time() - first_chunk_time
                        is_first_chunk = False

                try:
                    # 处理最后一个 chunk
                    if last_chunk and span:
                        output_attributes, input_tokens, output_tokens = (
                            self.extract_output_attributes(
                                last_chunk,
                                _finish_buffer(content),
                                is_last_chunk=True,
                                legacy_content=_finish_buffer(legacy)
                                if legacy is not None
                                else None,
                            )
                        )
                        length_key = (
                            "loongsuite.output.messages.original_length"
                        )
                        if omitted and length_key in output_attributes:
                            output_attributes[length_key] += omitted
                        self.record_llm_input_tokens(
                            tokens=input_tokens, model_name=model
                        )
                        self.record_llm_output_tokens(
                            tokens=output_tokens, model_name=model
                        )
                        self.record_first_token_seconds(
                            duration=ttfc,
                            model_name=model,
                            span_kind=SpanKindValues.LLM.value,
                        )
                        context_attributes = (
                            self.extract_attributes_from_context()
                        )
                        span.set_attributes(context_attributes)
                        if output_attributes:
                            span.set_attributes(output_attributes)
                            duration = time.time() - first_chunk_time
                            self.record_call_count(
                                model_name=model,
                                span_kind=SpanKindValues.LLM.value,
                            )
                            self.record_duration(
                                duration=duration,
                                model_name=model,
                                span_kind=SpanKindValues.LLM.value,
                            )
                except Exception:
                    logger.debug(
                        "Exception occurred during result processing",
                        exc_info=True,
                    )

            else:
                return result
        except Exception as e:
            if span:
                span.set_status(Status(StatusCode.ERROR))
                span.record_exception(e)
            self.record_call_error_count(
                model_name=model, span_kind=SpanKindValues.LLM.value
            )
            raise
        finally:
            if span and span.is_recording():
                span.end()


class PluginEmbeddingHandler(LLMBaseWrapper):
    def __init__(self, tracer: trace_api.Tracer):
        super().__init__(tracer)

    def extract_input_attributes(
        self, kwargs: Mapping[str, Any]
    ) -> Tuple[Dict[str, Any], str]:
        try:
            # 基础属性
            attributes = {
                "gen_ai.span.kind": "EMBEDDING",
                "embedding.model_name": kwargs.get("model"),
                "component.name": "dify",
            }

            # 处理输入文本
            texts = kwargs.get("texts", [])
            for i, text in enumerate(texts):
                set_dict_value(
                    attributes,
                    f"embedding.embeddings.{i}.embedding.text",
                    text,
                )

            return attributes, kwargs.get("model")
        except Exception:
            return {}, "Unknown"

    def extract_output_attributes(
        self, result: Any
    ) -> Tuple[Dict[str, Any], int]:
        try:
            attributes = {}
            total_tokens = 0

            # 设置模型信息
            if hasattr(result, "model"):
                attributes["embedding.model_name"] = result.model

            # 设置 embeddings 信息
            if hasattr(result, "embeddings"):
                embeddings = result.embeddings
                for i, embedding in enumerate(embeddings):
                    set_dict_value(
                        attributes,
                        f"embedding.embeddings.{i}.embedding.vector",
                        str(embedding),
                    )
                    attributes[
                        f"embedding.embeddings.{i}.embedding.vector_size"
                    ] = len(embedding)

            # 设置 usage 信息
            if hasattr(result, "usage"):
                usage = result.usage
                if hasattr(usage, "tokens"):
                    total_tokens = usage.tokens
                    attributes["gen_ai.usage.input_tokens"] = total_tokens
                    attributes["gen_ai.usage.total_tokens"] = total_tokens

            return attributes, total_tokens
        except Exception:
            return {}, 0

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[type, Any],
        kwargs: Mapping[str, Any],
    ) -> Any:
        model = "Unknown"
        start_time = time.time()
        span = None
        try:
            # Extract input attributes
            attributes, model = self.extract_input_attributes(kwargs)

            span_name = "invoke_text_embedding"
            span = self.tracer.start_span(span_name)
            span.set_attributes(attributes)
            # Create a deep copy of credentials to avoid modifying the original
            credentials = deepcopy(kwargs.get("credentials", {}))
            # Get trace headers and update credentials
            trace_headers = self.get_trace_headers(span)
            if trace_headers:
                credentials["extra_headers"] = trace_headers
            # Update kwargs with modified credentials
            kwargs = dict(kwargs)
            kwargs["credentials"] = credentials
        except Exception:
            logger.debug(
                "Exception occurred during span initialization", exc_info=True
            )
            # span will be handled in finally block

        try:
            result = wrapped(*args, **kwargs)
            try:
                if span:
                    output_attributes, total_tokens = (
                        self.extract_output_attributes(result)
                    )
                    self.record_llm_input_tokens(
                        tokens=total_tokens, model_name=model
                    )
                    if output_attributes:
                        span.set_attributes(output_attributes)
                    context_attributes = self.extract_attributes_from_context()
                    span.set_attributes(context_attributes)
                    duration = time.time() - start_time
                    self.record_call_count(
                        model_name=model,
                        span_kind=SpanKindValues.EMBEDDING.value,
                    )
                    self.record_duration(
                        duration=duration,
                        model_name=model,
                        span_kind=SpanKindValues.EMBEDDING.value,
                    )
            except Exception:
                logger.debug(
                    "Exception occurred during result processing",
                    exc_info=True,
                )

            return result
        except Exception as e:
            if span:
                span.set_status(Status(StatusCode.ERROR))
                span.record_exception(e)
            self.record_call_error_count(
                model_name=model, span_kind=SpanKindValues.EMBEDDING.value
            )
            raise
        finally:
            if span and span.is_recording():
                span.end()


class PluginRerankHandler(LLMBaseWrapper):
    def __init__(self, tracer: trace_api.Tracer):
        super().__init__(tracer)

    def extract_input_attributes(
        self, kwargs: Mapping[str, Any]
    ) -> Tuple[Dict[str, Any], str]:
        try:
            # 基础属性
            attributes = {
                "gen_ai.span.kind": "RERANKER",
                "reranker.model_name": kwargs.get("model"),
                "component.name": "dify",
            }
            set_dict_value(attributes, "reranker.query", kwargs.get("query"))

            # 添加 top_n 参数
            if kwargs.get("top_n") is not None:
                attributes["reranker.top_k"] = kwargs.get("top_n")
            # 处理输入文档
            docs = kwargs.get("docs", [])
            for i, doc in enumerate(docs):
                set_dict_value(
                    attributes,
                    f"reranker.input_documents.{i}.document.content",
                    doc,
                )

            return attributes, kwargs.get("model")
        except Exception:
            return {}, "Unknown"

    def extract_output_attributes(self, result: Any) -> Dict[str, Any]:
        try:
            attributes = {}

            # 设置模型信息
            if hasattr(result, "model"):
                attributes["reranker.model_name"] = result.model

            # 设置重排序结果信息
            if hasattr(result, "docs"):
                docs = result.docs
                for i, doc in enumerate(docs):
                    # 记录文档内容
                    if hasattr(doc, "text"):
                        set_dict_value(
                            attributes,
                            f"reranker.output_documents.{i}.document.content",
                            doc.text,
                        )

                    # 记录文档分数
                    if hasattr(doc, "score"):
                        attributes[
                            f"reranker.output_documents.{i}.document.score"
                        ] = doc.score

                    # 记录文档索引
                    if hasattr(doc, "index"):
                        attributes[
                            f"reranker.output_documents.{i}.document.id"
                        ] = str(doc.index)

            return attributes
        except Exception:
            return {}

    def __call__(
        self,
        wrapped: Callable[..., Any],
        instance: Any,
        args: Tuple[type, Any],
        kwargs: Mapping[str, Any],
    ) -> Any:
        model = "Unknown"
        start_time = time.time()
        span = None
        try:
            # Extract input attributes
            attributes, model = self.extract_input_attributes(kwargs)

            span_name = "invoke_rerank"
            span = self.tracer.start_span(span_name)
            span.set_attributes(attributes)

            # Create a deep copy of credentials to avoid modifying the original
            credentials = deepcopy(kwargs.get("credentials", {}))
            # Get trace headers and update credentials
            trace_headers = self.get_trace_headers(span)
            if trace_headers:
                credentials["extra_headers"] = trace_headers
            # Update kwargs with modified credentials
            kwargs = dict(kwargs)
            kwargs["credentials"] = credentials
        except Exception:
            logger.debug(
                "Exception occurred during span initialization", exc_info=True
            )
            # span will be handled in finally block

        try:
            result = wrapped(*args, **kwargs)
            try:
                if span:
                    output_attributes = self.extract_output_attributes(result)
                    if output_attributes:
                        span.set_attributes(output_attributes)
                    context_attributes = self.extract_attributes_from_context()
                    span.set_attributes(context_attributes)
                    duration = time.time() - start_time
                    self.record_call_count(
                        model_name=model,
                        span_kind=SpanKindValues.RERANKER.value,
                    )
                    self.record_duration(
                        duration=duration,
                        model_name=model,
                        span_kind=SpanKindValues.RERANKER.value,
                    )
            except Exception:
                logger.debug(
                    "Exception occurred during result processing",
                    exc_info=True,
                )

            return result
        except Exception as e:
            if span:
                span.set_status(Status(StatusCode.ERROR))
                span.record_exception(e)
            self.record_call_error_count(
                model_name=model, span_kind=SpanKindValues.RERANKER.value
            )
            raise
        finally:
            if span and span.is_recording():
                span.end()
