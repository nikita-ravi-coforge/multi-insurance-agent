"""Adapter for any server that speaks the OpenAI chat completions API."""

import json
import os
from collections.abc import Mapping
from typing import Any

import openai

from casefile.llm.port import (
    LLMBadReply,
    LLMError,
    LLMRateLimited,
    LLMReply,
    LLMRequest,
    LLMRequestRejected,
    LLMServerError,
    LLMTimeout,
    Message,
    ToolCall,
    assistant_message,
    parse_structured,
)
from casefile.llm.settings import Settings, SettingsError

PROVIDER = "openai_compatible"
_REJECTED = (400, 401, 403, 404)  # the request itself is wrong; never retried


def _tool_call(call: ToolCall) -> dict[str, Any]:
    function = {"name": call.name, "arguments": json.dumps(call.arguments)}
    return {"id": call.id, "type": "function", "function": function}


def _message(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    out: dict[str, Any] = {"role": message.role, "content": message.content or None}
    if message.tool_calls:
        out["tool_calls"] = [_tool_call(call) for call in message.tool_calls]
    return out


def _call_arguments(request: LLMRequest, model: str) -> dict[str, Any]:
    system = [{"role": "system", "content": request.system}] if request.system else []
    arguments: dict[str, Any] = {
        "model": model,
        "max_completion_tokens": request.max_output_tokens,
        "messages": system + [_message(message) for message in request.messages],
    }
    if request.tools:
        arguments["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in request.tools
        ]
    if request.output_model:
        name = request.output_model.__name__
        schema = request.output_model.model_json_schema()
        json_schema = {"name": name, "schema": schema, "strict": True}
        arguments["response_format"] = {"type": "json_schema", "json_schema": json_schema}
    return arguments


def _reasoning_tokens(usage: Any) -> int | None:  # noqa: ANN401 - the SDK's usage object
    """The server's own count of reasoning tokens, or None when it reports none."""
    details = getattr(usage, "completion_tokens_details", None)
    return getattr(details, "reasoning_tokens", None)


def _neutral_error(error: openai.APIError) -> LLMError:
    if isinstance(error, openai.APITimeoutError):
        return LLMTimeout(str(error))
    if isinstance(error, openai.RateLimitError):
        return LLMRateLimited(str(error))
    if isinstance(error, openai.APIStatusError) and error.status_code in _REJECTED:
        return LLMRequestRejected(f"status {error.status_code}: {error}")
    if isinstance(error, openai.APIStatusError):
        return LLMServerError(f"status {error.status_code}: {error}")
    return LLMServerError(str(error))


def _neutral_call(call: Any) -> ToolCall:  # noqa: ANN401
    try:
        arguments = json.loads(call.function.arguments)
    except json.JSONDecodeError as error:
        raise LLMBadReply(
            f"arguments for tool {call.function.name} are not JSON: {error}"
        ) from error
    return ToolCall(id=call.id, name=call.function.name, arguments=arguments)


def _check_stop(choice: Any) -> None:  # noqa: ANN401
    if choice.message.refusal:
        raise LLMBadReply(f"the model refused to answer: {choice.message.refusal}")
    if choice.finish_reason == "length":
        raise LLMBadReply("reply was cut off at the output token limit")


def _reply(request: LLMRequest, response: Any) -> LLMReply:  # noqa: ANN401
    choice = response.choices[0]
    _check_stop(choice)
    text = choice.message.content or ""
    calls = [_neutral_call(call) for call in choice.message.tool_calls or []]
    wants_data = request.output_model is not None and not calls
    return LLMReply(
        text=text,
        data=parse_structured(request.output_model, text) if wants_data else None,
        tool_calls=calls,
        input_tokens=response.usage.prompt_tokens,
        # Reasoning tokens, where a server reports them, are already inside this number.
        output_tokens=response.usage.completion_tokens,
        model=response.model,
        message=assistant_message(text, calls, provider=PROVIDER, content=None),
        reasoning_tokens=_reasoning_tokens(response.usage),
    )


KEY_VARIABLE = "OPENAI_API_KEY"  # read by the SDK itself; our code never handles the key
_NO_KEY = f"the {PROVIDER} provider needs an API key: set {KEY_VARIABLE}"


def _sdk_client(settings: Settings) -> Any:  # noqa: ANN401 - the provider SDK's client
    try:
        return openai.OpenAI(
            timeout=settings.timeout_s,
            max_retries=0,  # retries live in llm/resilient.py only
            base_url=settings.base_url,
        )
    except openai.OpenAIError as error:  # the SDK refuses to start without a key
        raise SettingsError(f"{_NO_KEY} ({error})") from error


class OpenAICompatibleAdapter:
    def __init__(self, models: Mapping[str, str], settings: Settings, sdk: Any = None) -> None:  # noqa: ANN401
        self._models = dict(models)
        self._settings = settings
        self._reads_key = sdk is None  # a client handed in (tests) brings its own
        self._sdk = sdk or _sdk_client(settings)

    def validate(self) -> None:
        """Checked at startup, before any case runs.

        There is no reasoning switch common to these servers, so `on` cannot be honoured.
        The key is read by the SDK from the environment; here we only check it is there.
        """
        if self._reads_key and not os.environ.get(KEY_VARIABLE, "").strip():
            raise SettingsError(_NO_KEY)
        if self._settings.thinking == "on":
            raise SettingsError(
                "CASEFILE_LLM_THINKING=on is not supported by the openai_compatible adapter; "
                "set it to off"
            )

    def complete(self, request: LLMRequest) -> LLMReply:
        arguments = _call_arguments(request, self._models[request.tier])
        try:
            response = self._sdk.chat.completions.create(**arguments)
        except openai.APIError as error:
            raise _neutral_error(error) from error
        return _reply(request, response)
