"""A scripted client for tests. No network, no provider, deterministic."""

import json
from collections.abc import Mapping
from dataclasses import dataclass

from casefile.llm.port import (
    LLMBadReply,
    LLMClient,
    LLMError,
    LLMRateLimited,
    LLMReply,
    LLMRequest,
    LLMRequestRejected,
    LLMServerError,
    LLMTimeout,
    Message,
    ToolCall,
    parse_structured,
)
from casefile.schemas import AGENT_NAMES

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


# --- Fault injection -------------------------------------------------------------------
# Faults come from outside the pipeline: a wrapper around the client, chosen by the test
# or by `--inject-fault`. No pipeline code knows a fault is there.

_FAULT_ERRORS: dict[str, type[LLMError]] = {
    "timeout": LLMTimeout,
    "rate_limit": LLMRateLimited,
    "server_error": LLMServerError,
    "malformed_reply": LLMBadReply,
    "rejected": LLMRequestRejected,
}
_FAULT_PARTS = (2, 3)


class FaultSpecError(ValueError):
    """The fault description is not `<step>:<kind>` or `<step>:<kind>:<count>`."""


@dataclass
class Fault:
    """Fail the named step with `kind`: `remaining` more times, or always when it is None."""

    step: str
    kind: str
    remaining: int | None = None

    def fires(self, step: str) -> bool:
        if step != self.step or self.remaining == 0:
            return False
        if self.remaining is not None:
            self.remaining -= 1
        return True


def _count(text: str) -> int:
    if not text.isdigit():
        raise FaultSpecError(f"count must be a whole number, got {text!r}")
    if int(text) < 1:
        raise FaultSpecError("count must be 1 or more")
    return int(text)


def parse_fault(spec: str) -> Fault:
    parts = spec.split(":")
    if len(parts) not in _FAULT_PARTS:
        raise FaultSpecError(f"a fault is <step>:<kind> or <step>:<kind>:<count>, got {spec!r}")
    step, kind = parts[0], parts[1]
    if step not in AGENT_NAMES:
        raise FaultSpecError(f"unknown step {step!r}; steps: {', '.join(AGENT_NAMES)}")
    if kind not in _FAULT_ERRORS:
        raise FaultSpecError(f"unknown fault kind {kind!r}; kinds: {', '.join(_FAULT_ERRORS)}")
    return Fault(step, kind, _count(parts[2]) if len(parts) == max(_FAULT_PARTS) else None)


class FaultInjector:
    """Wraps any client. While its fault fires, the call fails and the model is not called."""

    def __init__(self, inner: LLMClient, fault: Fault) -> None:
        self._inner = inner
        self._fault = fault

    def complete(self, request: LLMRequest) -> LLMReply:
        if self._fault.fires(request.step):
            raise _FAULT_ERRORS[self._fault.kind](f"injected {self._fault.kind}")
        return self._inner.complete(request)
