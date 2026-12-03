"""A scripted client for tests. No network, no provider, deterministic."""

import json
from collections.abc import Mapping
from dataclasses import dataclass

from casefile.llm.port import (
    LLMError,
    LLMReply,
    LLMRequest,
    Message,
    ToolCall,
    parse_structured,
)

# A dict or a string is the reply text; a list is tool calls; an error is raised.
Content = dict | str | list | LLMError


@dataclass(frozen=True)
class Scripted:
    """One scripted reply with explicit usage, for tests that check tokens or cost."""

    content: Content
    input_tokens: int = 100
    output_tokens: int = 20
    model: str = "fake-model"


class FakeScriptExhausted(AssertionError):
    """The test scripted fewer replies than the code asked for."""


class FakeLLM:
    def __init__(self, script: Mapping[str, list[Content | Scripted]]) -> None:
        self._script = {step: list(replies) for step, replies in script.items()}
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMReply:
        self.requests.append(request)
        scripted = self._next(request.step)
        if isinstance(scripted.content, LLMError):
            raise scripted.content
        if isinstance(scripted.content, list):
            return _reply(scripted, "", None, scripted.content)
        text = (
            scripted.content if isinstance(scripted.content, str) else json.dumps(scripted.content)
        )
        model = request.output_model
        return _reply(scripted, text, parse_structured(model, text) if model else None, [])

    def _next(self, step: str) -> Scripted:
        replies = self._script.get(step, [])
        if not replies:
            raise FakeScriptExhausted(f"no scripted reply left for step {step!r}")
        item = replies.pop(0)
        return item if isinstance(item, Scripted) else Scripted(item)


def _reply(scripted: Scripted, text: str, data: object, tool_calls: list[ToolCall]) -> LLMReply:
    return LLMReply(
        text=text,
        data=data,
        tool_calls=tool_calls,
        input_tokens=scripted.input_tokens,
        output_tokens=scripted.output_tokens,
        model=scripted.model,
        message=Message(role="assistant", content=text, tool_calls=tool_calls),
    )
