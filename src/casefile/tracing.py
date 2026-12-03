"""Step measurements and trace entries in the course format.

`Tracer` wraps any `LLMClient`: every model call an agent makes passes through it and is
measured. The step runner writes those measurements into the ledger, and the trace is
read back from the ledger, so the trace of a case is always what actually happened.
"""

import time
from collections.abc import Callable, Iterable
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue

from casefile.ledger import Event
from casefile.llm.port import LLMClient, LLMError, LLMReply, LLMRequest

Timer = Callable[[], float]


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


class Tracer:
    """An `LLMClient` that records the calls made between `start()` and `measured()`."""

    def __init__(self, inner: LLMClient, timer: Timer = time.perf_counter) -> None:
        self._inner = inner
        self._timer = timer
        self._started = 0.0
        self._calls: list[dict[str, JsonValue]] = []

    def start(self) -> None:
        self._calls = []
        self._started = self._timer()

    def complete(self, request: LLMRequest) -> LLMReply:
        began = self._timer()
        try:
            reply = self._inner.complete(request)
        except LLMError as error:
            failed = {"error": f"{type(error).__name__}: {error}"}
            self._calls.append(failed | {"duration_ms": _ms(self._timer() - began)})
            raise
        usage = {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens}
        took = {"duration_ms": _ms(self._timer() - began)}
        self._calls.append({"model": reply.model} | usage | took)
        return reply

    def measured(self) -> dict[str, JsonValue]:
        """Duration since `start()`, the tokens used and every model call, in order."""
        tokens_in = sum(call.get("input_tokens", 0) for call in self._calls)
        tokens_out = sum(call.get("output_tokens", 0) for call in self._calls)
        return {
            "duration_ms": _ms(self._timer() - self._started),
            "tokens_used": {
                "input": tokens_in,
                "output": tokens_out,
                "total": tokens_in + tokens_out,
            },
            "model_calls": list(self._calls),
        }


# --- Trace entries, read back from the ledger ------------------------------------------


class TraceEntry(BaseModel):
    """One agent step in the course format, plus the model calls behind its token count."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step: str
    agent: str
    input: dict[str, JsonValue]
    output: dict[str, JsonValue] | None  # None when nothing was committed
    duration_ms: int | None
    tokens_used: dict[str, int]
    timestamp: str
    errors: list[str]
    retries: int
    status: Literal["completed", "failed", "unfinished"]
    model_calls: list[dict[str, JsonValue]]


_END = {"step_completed": "completed", "step_failed": "failed"}
_NO_TOKENS = {"input": 0, "output": 0, "total": 0}


def _step_groups(events: Iterable[Event]) -> list[list[Event]]:
    """The events of each step run, in order. A step_started event opens a new group."""
    groups: list[list[Event]] = []
    for event in events:
        if event.type == "step_started":
            groups.append([event])
        elif groups and event.data.get("step") == groups[-1][0].data["step"]:
            groups[-1].append(event)
    return groups


def _errors(group: list[Event], end: dict[str, JsonValue]) -> list[str]:
    rejected = [event for event in group if event.type == "proposal_rejected"]
    errors = [
        f"attempt {n} rejected by the gatekeeper: " + "; ".join(event.data["reasons"])
        for n, event in enumerate(rejected, 1)
    ]
    errors += [
        f"model call {n} failed: {call['error']}"
        for n, call in enumerate(end.get("model_calls", []), 1)
        if "error" in call
    ]
    return errors + ([f"step failed: {end['error']}"] if "error" in end else [])


def _output(group: list[Event]) -> dict[str, JsonValue] | None:
    committed = [event for event in group if event.type == "proposal_committed"]
    if not committed:
        return None
    return {k: v for k, v in committed[-1].data.items() if k not in ("step", "agent")}


def _entry(group: list[Event]) -> TraceEntry:
    started = group[0]
    ends = [event for event in group if event.type in _END]
    end = ends[-1].data if ends else {}
    return TraceEntry(
        step=started.data["step"],
        agent=started.data["agent"],
        input=started.data.get("input", {}),
        output=_output(group),
        duration_ms=end.get("duration_ms"),
        tokens_used=end.get("tokens_used", _NO_TOKENS),
        timestamp=started.timestamp,
        errors=_errors(group, end),
        retries=max(end.get("attempts", 1) - 1, 0),
        status=_END[ends[-1].type] if ends else "unfinished",
        model_calls=end.get("model_calls", []),
    )


def trace_entries(events: Iterable[Event]) -> list[TraceEntry]:
    """One entry per agent step, in run order."""
    return [_entry(group) for group in _step_groups(events)]
