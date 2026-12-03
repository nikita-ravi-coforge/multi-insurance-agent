"""Adapter for the Anthropic Messages API. Translates the neutral port both ways."""

from collections.abc import Mapping
from typing import Any

import anthropic

from casefile.llm.port import (
    LLMBadReply,
    LLMError,
    LLMRateLimited,
    LLMReply,
    LLMRequest,
    LLMServerError,
    LLMTimeout,
    Message,
    ToolCall,
    assistant_message,
    parse_structured,
)
from casefile.llm.settings import Settings

PROVIDER = "anthropic"


def _assistant_content(message: Message) -> object:
    """Our own earlier turn is replayed exactly; any other is rebuilt from neutral fields."""
    if message.opaque and message.opaque.get("provider") == PROVIDER:
        return message.opaque["content"]
    text = [{"type": "text", "text": message.content}] if message.content else []
    calls = [
        {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
        for call in message.tool_calls
    ]
    return text + calls


def _is_tool_results(message: dict[str, Any]) -> bool:
    content = message["content"]
    return message["role"] == "user" and isinstance(content, list)


def _append(out: list[dict[str, Any]], message: Message) -> None:
    if message.role == "user":
        out.append({"role": "user", "content": message.content})
    elif message.role == "assistant":
        out.append({"role": "assistant", "content": _assistant_content(message)})
    else:
        # Every result of one assistant turn must travel in a single user message.
        block = {"type": "tool_result", "tool_use_id": message.tool_call_id}
        block["content"] = message.content
        if not (out and _is_tool_results(out[-1])):
            out.append({"role": "user", "content": []})
        out[-1]["content"].append(block)


def _messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for message in messages:
        _append(out, message)
    return out


def _call_arguments(request: LLMRequest, model: str) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "model": model,
        "max_tokens": request.max_output_tokens,
        "messages": _messages(request.messages),
    }
    if request.system:
        arguments["system"] = request.system
    if request.tools:
        arguments["tools"] = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in request.tools
        ]
    if request.output_model:
        schema = anthropic.transform_schema(request.output_model)
        arguments["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
    return arguments


def _neutral_error(error: anthropic.APIError) -> LLMError:
    if isinstance(error, anthropic.APITimeoutError):
        return LLMTimeout(str(error))
    if isinstance(error, anthropic.RateLimitError):
        return LLMRateLimited(str(error))
    if isinstance(error, anthropic.APIStatusError):
        return LLMServerError(f"status {error.status_code}: {error}")
    return LLMServerError(str(error))


def _check_stop(response: Any) -> None:  # noqa: ANN401
    if response.stop_reason == "refusal":
        raise LLMBadReply("the model refused to answer")
    if response.stop_reason == "max_tokens":
        raise LLMBadReply("reply was cut off at the output token limit")


def _reply(request: LLMRequest, response: Any) -> LLMReply:  # noqa: ANN401
    _check_stop(response)
    text = "".join(block.text for block in response.content if block.type == "text")
    calls = [
        ToolCall(id=block.id, name=block.name, arguments=dict(block.input))
        for block in response.content
        if block.type == "tool_use"
    ]
    wants_data = request.output_model is not None and not calls
    content = [block.to_dict(mode="json") for block in response.content]
    return LLMReply(
        text=text,
        data=parse_structured(request.output_model, text) if wants_data else None,
        tool_calls=calls,
        input_tokens=response.usage.input_tokens,
        # Thinking tokens are billed as output and are already inside this number.
        output_tokens=response.usage.output_tokens,
        model=response.model,
        message=assistant_message(text, calls, provider=PROVIDER, content=content),
    )


class AnthropicAdapter:
    def __init__(self, models: Mapping[str, str], settings: Settings, sdk: Any = None) -> None:  # noqa: ANN401
        self._models = dict(models)
        self._settings = settings
        self._sdk = sdk or anthropic.Anthropic(
            timeout=settings.timeout_s,
            max_retries=0,  # retries live in llm/resilient.py only
            base_url=settings.base_url,
        )

    def complete(self, request: LLMRequest) -> LLMReply:
        arguments = _call_arguments(request, self._models[request.tier])
        try:
            response = self._sdk.messages.create(**arguments)
        except anthropic.APIError as error:
            raise _neutral_error(error) from error
        return _reply(request, response)
