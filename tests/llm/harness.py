"""Stub SDKs and one harness per provider, so every adapter runs the same contract tests.

A harness builds provider-shaped responses and errors with the SDK's own types, and
reads back what the adapter sent, so the contract tests never mention a provider format.
"""

import json
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import openai
from anthropic.types import Message as AnthropicMessage
from anthropic.types import ThinkingTypes
from openai.types.chat import ChatCompletion

from casefile.llm.adapters.anthropic import AnthropicAdapter
from casefile.llm.adapters.openai_compatible import OpenAICompatibleAdapter
from casefile.llm.port import LLMClient
from casefile.llm.settings import Settings

MODELS = {"fast": "small-1", "strong": "big-1"}
_REQUEST = httpx2.Request("POST", "https://stub.invalid")


def settings(thinking: str = "off", base_url: str | None = None) -> Settings:
    return Settings(
        provider="stub",
        model_fast=MODELS["fast"],
        model_strong=MODELS["strong"],
        fallback_provider="stub",
        fallback_model_fast=MODELS["strong"],
        fallback_model_strong=MODELS["fast"],
        timeout_s=30.0,
        max_retries=2,
        thinking=thinking,
        base_url=base_url,
    )


class StubSDK:
    """Stands in for a provider SDK client: records calls, replays scripted outcomes."""

    def __init__(self, *outcomes: object, thinking_types: tuple[str, ...] = ("disabled",)) -> None:
        self._outcomes = list(outcomes)
        self._thinking_types = thinking_types
        self.calls: list[dict[str, Any]] = []
        self.capability_lookups: list[str] = []
        self.capability_timeouts: list[float | None] = []
        self.messages = SimpleNamespace(create=self._create)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = SimpleNamespace(retrieve=self._retrieve)

    def _create(self, **kwargs: Any) -> object:  # noqa: ANN401
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def _retrieve(self, model: str, timeout: float | None = None) -> object:
        self.capability_lookups.append(model)
        self.capability_timeouts.append(timeout)
        names = ("adaptive", "between_tools", "disabled", "enabled")
        types = ThinkingTypes(**{n: {"supported": n in self._thinking_types} for n in names})
        thinking = SimpleNamespace(supported=True, types=types)
        return SimpleNamespace(id=model, capabilities=SimpleNamespace(thinking=thinking))


def _status_error(cls: type, status: int) -> Exception:
    return cls(f"status {status}", response=httpx2.Response(status, request=_REQUEST), body=None)


class AnthropicHarness:
    name = "anthropic"

    def adapter(self, sdk: StubSDK, thinking: str = "off") -> LLMClient:
        return AnthropicAdapter(MODELS, settings(thinking), sdk=sdk)

    def response(self, content: list[dict[str, Any]], **overrides: Any) -> object:  # noqa: ANN401
        raw = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "small-1-served",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "content": content,
            "usage": {"input_tokens": 11, "output_tokens": 7},
        }
        return AnthropicMessage.model_validate(raw | overrides)

    def text(self, text: str) -> object:
        return self.response([{"type": "text", "text": text}])

    def truncated(self, text: str) -> object:
        return self.response([{"type": "text", "text": text}], stop_reason="max_tokens")

    def refused(self) -> object:
        return self.response([], stop_reason="refusal")

    def tool_call(self, call_id: str, name: str, arguments: dict[str, Any]) -> object:
        block = {"type": "tool_use", "id": call_id, "name": name, "input": arguments}
        return self.response([block], stop_reason="tool_use")

    def error(self, kind: str) -> Exception:
        errors = {
            "timeout": lambda: anthropic.APITimeoutError(request=_REQUEST),
            "connection": lambda: anthropic.APIConnectionError(request=_REQUEST),
            "rate_limit": lambda: _status_error(anthropic.RateLimitError, 429),
            "server": lambda: _status_error(anthropic.InternalServerError, 500),
            "bad_request": lambda: _status_error(anthropic.BadRequestError, 400),
            "unauthorized": lambda: _status_error(anthropic.AuthenticationError, 401),
            "forbidden": lambda: _status_error(anthropic.PermissionDeniedError, 403),
            "not_found": lambda: _status_error(anthropic.NotFoundError, 404),
        }
        return errors[kind]()

    def sent_schema(self, call: dict[str, Any]) -> dict[str, Any]:
        return call["output_config"]["format"]["schema"]

    def sent_tools(self, call: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        return [(tool["name"], tool["input_schema"]) for tool in call["tools"]]

    def sent_tool_results(self, call: dict[str, Any]) -> list[tuple[str, str]]:
        blocks = [
            b for m in call["messages"] if isinstance(m["content"], list) for b in m["content"]
        ]
        results = [b for b in blocks if b["type"] == "tool_result"]
        return [(b["tool_use_id"], b["content"]) for b in results]

    def sent_tool_calls(self, call: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
        blocks = [
            b for m in call["messages"] if isinstance(m["content"], list) for b in m["content"]
        ]
        return [(b["id"], b["name"], b["input"]) for b in blocks if b["type"] == "tool_use"]


class OpenAIHarness:
    name = "openai_compatible"

    def adapter(self, sdk: StubSDK, thinking: str = "off") -> LLMClient:
        return OpenAICompatibleAdapter(MODELS, settings(thinking), sdk=sdk)

    def response(
        self, message: dict[str, Any], finish_reason: str = "stop", **usage: int
    ) -> object:
        raw = {
            "id": "c1",
            "object": "chat.completion",
            "created": 1,
            "model": "small-1-served",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {"role": "assistant"} | message,
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18} | usage,
        }
        return ChatCompletion.model_validate(raw)

    def text(self, text: str) -> object:
        return self.response({"content": text})

    def truncated(self, text: str) -> object:
        return self.response({"content": text}, finish_reason="length")

    def refused(self) -> object:
        return self.response({"content": None, "refusal": "I can't help with that."})

    def tool_call(self, call_id: str, name: str, arguments: dict[str, Any]) -> object:
        function = {"name": name, "arguments": json.dumps(arguments)}
        call = {"id": call_id, "type": "function", "function": function}
        return self.response({"content": None, "tool_calls": [call]}, finish_reason="tool_calls")

    def error(self, kind: str) -> Exception:
        errors = {
            "timeout": lambda: openai.APITimeoutError(request=_REQUEST),
            "connection": lambda: openai.APIConnectionError(request=_REQUEST),
            "rate_limit": lambda: _status_error(openai.RateLimitError, 429),
            "server": lambda: _status_error(openai.InternalServerError, 500),
            "bad_request": lambda: _status_error(openai.BadRequestError, 400),
            "unauthorized": lambda: _status_error(openai.AuthenticationError, 401),
            "forbidden": lambda: _status_error(openai.PermissionDeniedError, 403),
            "not_found": lambda: _status_error(openai.NotFoundError, 404),
        }
        return errors[kind]()

    def sent_schema(self, call: dict[str, Any]) -> dict[str, Any]:
        return call["response_format"]["json_schema"]["schema"]

    def sent_tools(self, call: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        functions = [tool["function"] for tool in call["tools"]]
        return [(function["name"], function["parameters"]) for function in functions]

    def sent_tool_results(self, call: dict[str, Any]) -> list[tuple[str, str]]:
        results = [m for m in call["messages"] if m["role"] == "tool"]
        return [(m["tool_call_id"], m["content"]) for m in results]

    def sent_tool_calls(self, call: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
        calls = [c for m in call["messages"] for c in m.get("tool_calls", [])]
        return [
            (c["id"], c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls
        ]


Harness = AnthropicHarness | OpenAIHarness
