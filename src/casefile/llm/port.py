"""The provider-neutral port. Nothing here knows about any provider.

Agents and the pipeline depend on `LLMClient.complete(request) -> reply` and on the
types in this module. Adapters translate to and from a provider's own format.
"""

import json
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

Tier = Literal["fast", "strong"]


class LLMError(Exception):
    """Base of the five errors an adapter may raise. Never raised directly."""

    # Filled in by `llm/resilient.py`: every attempt made before this error was raised.
    attempts: tuple["Attempt", ...] = ()


class LLMTimeout(LLMError):
    """The provider did not answer in time."""


class LLMRateLimited(LLMError):
    """The provider refused the call because of a rate limit."""


class LLMServerError(LLMError):
    """The provider, or the connection to it, failed."""


class LLMBadReply(LLMError):
    """The reply was unusable: not JSON, not the requested shape, cut off or refused."""


class LLMRequestRejected(LLMError):
    """The provider rejected the request itself (bad request, bad key, no permission,
    unknown model).

    A configuration error: repeating the call cannot help, so it is never retried.
    """


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolSpec(_Frozen):
    name: str
    description: str
    parameters: dict[str, JsonValue]  # a JSON Schema object


class ToolCall(_Frozen):
    id: str
    name: str
    arguments: dict[str, JsonValue]


class Message(_Frozen):
    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = []
    tool_call_id: str | None = None
    # What the producing adapter needs to replay this turn exactly (for example
    # thinking blocks). Other adapters ignore it and use the neutral fields.
    opaque: dict[str, JsonValue] | None = None


class Attempt(_Frozen):
    """One try at a model call, as the retry layer saw it."""

    role: Literal["primary", "fallback"]
    provider: str | None = None  # the provider the attempt went to, when the route names one
    model: str
    error: str | None  # None when this attempt produced the reply
    duration_ms: int
    waited_ms: int  # backoff waited before this attempt


@dataclass(frozen=True)
class LLMRequest:
    tier: Tier
    step: str
    system: str
    messages: list[Message]
    output_model: type[BaseModel] | None = None
    tools: list[ToolSpec] = field(default_factory=list)
    max_output_tokens: int = 4096


@dataclass(frozen=True)
class LLMReply:
    text: str
    data: BaseModel | None
    tool_calls: list[ToolCall]
    input_tokens: int
    output_tokens: int  # everything billed as output, including any thinking tokens
    model: str
    message: Message  # the assistant turn, ready to append to the next request
    attempts: tuple[Attempt, ...] = ()  # set by the retry layer; empty from a bare client
    # How many of the output tokens were reasoning, where an adapter can tell. Already
    # counted in `output_tokens`, so this never adds to cost. None means "not reported".
    reasoning_tokens: int | None = None


@runtime_checkable
class LLMClient(Protocol):
    def complete(self, request: LLMRequest) -> LLMReply: ...


def parse_structured(output_model: type[BaseModel], text: str) -> BaseModel:
    """Validate a reply against the requested model, or raise `LLMBadReply` saying why."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as error:
        raise LLMBadReply(f"reply is not valid JSON: {error}") from error
    try:
        return output_model.model_validate(raw)
    except ValidationError as error:
        raise LLMBadReply(f"reply does not match {output_model.__name__}: {error}") from error


def assistant_message(
    text: str, tool_calls: list[ToolCall], *, provider: str, content: JsonValue
) -> Message:
    opaque = {"provider": provider, "content": content}
    return Message(role="assistant", content=text, tool_calls=tool_calls, opaque=opaque)


def tool_result(call: ToolCall, content: str) -> Message:
    return Message(role="tool", content=content, tool_call_id=call.id)
