"""Step measurements and trace entries in the course format.

`Tracer` wraps any `LLMClient`: every model call an agent makes passes through it and is
measured. The step runner writes those measurements into the ledger, and the trace is
read back from the ledger, so the trace of a case is always what actually happened.
"""

import json
import textwrap
import time
from collections.abc import Callable, Iterable
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue

from casefile.ledger import CaseRecord, Event, project
from casefile.llm.port import Attempt, LLMClient, LLMError, LLMReply, LLMRequest

Timer = Callable[[], float]


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def _usage(reply: LLMReply) -> dict[str, JsonValue]:
    """Tokens of one reply. Reasoning tokens are listed only when the adapter reported them."""
    usage = {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens}
    if reply.reasoning_tokens is not None:
        usage["reasoning_tokens"] = reply.reasoning_tokens
    return usage


def _attempt_calls(
    attempts: tuple[Attempt, ...], reply: LLMReply | None
) -> list[dict[str, JsonValue]]:
    """One call record per attempt a retrying client made. The last one carries the reply."""
    calls: list[dict[str, JsonValue]] = []
    for number, attempt in enumerate(attempts, 1):
        call = {"model": attempt.model, "role": attempt.role, "attempt": number}
        call |= {"provider": attempt.provider} if attempt.provider else {}
        call |= {"waited_ms": attempt.waited_ms, "duration_ms": attempt.duration_ms}
        if attempt.error is not None:
            calls.append(call | {"error": attempt.error})
        elif reply is not None:
            calls.append(call | _usage(reply) | {"model": reply.model})
    return calls


def failure_summary(attempts: tuple[Attempt, ...]) -> str:
    """The attempts a failed model call really made, counted per model.

    Built from what was recorded, so it follows the configured retries and fallback.
    """
    counts: dict[tuple[str, str], int] = {}
    for attempt in attempts:
        key = (attempt.role, attempt.model)
        counts[key] = counts.get(key, 0) + 1
    total = max(len(attempts), 1)
    parts = [
        f"{n} on {'fallback ' if role == 'fallback' else ''}{model}"
        for (role, model), n in counts.items()
    ]
    detail = f" ({', '.join(parts)})" if parts else ""
    return f"failed after {total} attempt{'s' if total != 1 else ''}{detail}"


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
            bare = [failed | {"duration_ms": _ms(self._timer() - began)}]
            self._calls += _attempt_calls(error.attempts, None) or bare
            raise
        took = {"duration_ms": _ms(self._timer() - began)}
        bare = [{"model": reply.model} | _usage(reply) | took]
        self._calls += _attempt_calls(reply.attempts, reply) or bare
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
    if "error" not in end:
        return errors
    counted = f"; {end['failure']}" if "failure" in end else ""
    return [*errors, f"step failed: {end['error']}{counted}"]


def _output(group: list[Event]) -> dict[str, JsonValue] | None:
    committed = [event for event in group if event.type == "proposal_committed"]
    if not committed:
        return None
    return {k: v for k, v in committed[-1].data.items() if k not in ("step", "agent")}


def _model_retries(calls: list[dict[str, JsonValue]]) -> int:
    """Model calls that were another try at the same request (a retry or the fallback)."""
    return sum(1 for call in calls if call.get("attempt", 1) > 1)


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
        retries=max(end.get("attempts", 1) - 1, 0) + _model_retries(end.get("model_calls", [])),
        status=_END[ends[-1].type] if ends else "unfinished",
        model_calls=end.get("model_calls", []),
    )


def trace_entries(events: Iterable[Event]) -> list[TraceEntry]:
    """One entry per agent step, in run order."""
    return [_entry(group) for group in _step_groups(events)]


# --- The readable trace ----------------------------------------------------------------

WIDTH = 108  # wide enough for a fact row, narrow enough for a screenshot
_RULE = "=" * WIDTH
_KEY = 20
_SMALL = 110  # a record this short is listed by its first value only


def _show(value: JsonValue) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _cut(line: str) -> str:
    return line if len(line) <= WIDTH else line[: WIDTH - 3] + "..."


def _wrapped(label: str, text: str) -> list[str]:
    """`label` in a fixed column, then the text, wrapped under itself."""
    first = f"    {label:<{_KEY}}" if len(label) < _KEY - 1 else f"    {label}  "
    return textwrap.wrap(text, WIDTH, initial_indent=first, subsequent_indent=" " * len(first)) or [
        first.rstrip()
    ]


def _fact_row(fact: dict[str, JsonValue]) -> str:
    value = _show(fact["value"])
    row = f"      {fact['fact_id']:<6} {fact['field']:<22} {value:<28} {fact['status']:<13} "
    return _cut(row + str(fact["source"]))


def _items(label: str, items: list[dict[str, JsonValue]]) -> list[str]:
    """A list of records: fact rows, a list of names when they are small, else one per line."""
    if all("fact_id" in item and "field" in item for item in items):
        return [f"    {label} ({len(items)})", *(_fact_row(item) for item in items)]
    compact = [json.dumps(item) for item in items]
    if all(len(text) <= _SMALL for text in compact):
        names = ", ".join(_show(next(iter(item.values()))) for item in items)
        return _wrapped(label, f"{len(items)} items: {names}")
    return [f"    {label} ({len(items)})", *(_cut(f"      {text}") for text in compact)]


def _value_lines(label: str, value: JsonValue) -> list[str]:
    if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
        return _items(label, value)
    if isinstance(value, list):
        return _wrapped(label, ", ".join(_show(item) for item in value) or "none")
    return _wrapped(label, _show(value))


def _section(values: dict[str, JsonValue]) -> list[str]:
    return [line for label, value in values.items() for line in _value_lines(label, value)]


def _output_lines(output: dict[str, JsonValue] | None) -> list[str]:
    if output is None:
        return ["  OUTPUT    none: nothing was committed"]
    stamped = {k: v for k, v in output.items() if k != "proposal"}
    proposal = {f"proposed {k}": v for k, v in output.get("proposal", {}).items() if k != "facts"}
    head = "  OUTPUT    what the gatekeeper committed for this step"
    return [head, *_section({"facts": stamped.pop("facts", [])} | stamped | proposal)]


def reasoning_tokens(calls: list[dict[str, JsonValue]]) -> int | None:
    """Reasoning tokens over these calls, or None when no call reported a count."""
    reported = [call["reasoning_tokens"] for call in calls if "reasoning_tokens" in call]
    return sum(reported) if reported else None


def _reasoning_note(calls: list[dict[str, JsonValue]]) -> str:
    count = reasoning_tokens(calls)
    return "" if count is None else f" ({count:,} of the output is reasoning)"


def _measure_lines(entry: TraceEntry) -> list[str]:
    models = sorted({str(call["model"]) for call in entry.model_calls if "model" in call})
    calls = len(entry.model_calls)
    called = f"{calls} model call{'' if calls == 1 else 's'}"
    called += f" ({', '.join(models)})" if models else ""
    took = "unfinished" if entry.duration_ms is None else f"{entry.duration_ms:,} ms"
    used = entry.tokens_used
    return [
        f"  started   {entry.timestamp}",
        f"  took      {took}, {called}, {entry.retries} retries",
        f"  tokens    {used['total']:,} total = {used['input']:,} in + {used['output']:,} out"
        + _reasoning_note(entry.model_calls),
    ]


def _attempt_line(number: int, call: dict[str, JsonValue], widths: tuple[int, int]) -> str:
    """One model call: role, provider, model, attempt, wait, then the outcome.

    When the outcome does not fit the width it is shortened, never cut: an error to its
    type (the ERRORS block has it in full), token counts to their total (the step's
    `tokens` line has the split).
    """
    provider, model = (str(call.get(key) or "-") for key in ("provider", "model"))
    who = f"{call.get('role', '-'):<8} {provider:<{widths[0]}} {model:<{widths[1]}}"
    start = f"    {number}  {who} attempt {call.get('attempt', 1)}"
    start += f"  waited {call.get('waited_ms', 0):>5,} ms"
    if "error" not in call:
        tokens_in, tokens_out = call["input_tokens"], call["output_tokens"]
        split = f"{start}  ok      {tokens_in:,} in + {tokens_out:,} out"
        return (
            split if len(split) <= WIDTH else f"{start}  ok      {tokens_in + tokens_out:,} tokens"
        )
    error = str(call["error"])
    fits = len(f"{start}  failed  {error}") <= WIDTH
    return _cut(f"{start}  failed  {error if fits else error.split(':', maxsplit=1)[0]}")


def attempt_lines(entry: TraceEntry) -> list[str]:
    """Shown only when a call failed or was tried again: one line per model call."""
    calls = entry.model_calls
    if not any("error" in call or call.get("attempt", 1) > 1 for call in calls):
        return []
    widths = (
        max(len(str(call.get("provider") or "-")) for call in calls),
        max(len(str(call.get("model") or "-")) for call in calls),
    )
    head = "  ATTEMPTS  every model call of this step, in order"
    return [head, *(_attempt_line(n, call, widths) for n, call in enumerate(calls, 1))]


def _error_lines(error: str) -> list[str]:
    """An error in full, as a bullet that wraps onto indented lines."""
    return textwrap.wrap(error, WIDTH, initial_indent="    - ", subsequent_indent="      ")


def _step_lines(number: int, entry: TraceEntry) -> list[str]:
    lines = [f"STEP {number}  {entry.step}  ({entry.agent})  {entry.status}"]
    lines += _measure_lines(entry) + attempt_lines(entry)
    lines += ["  INPUT     what the agent received", *_section(entry.input)]
    lines += _output_lines(entry.output)
    if entry.errors:
        lines += ["  ERRORS", *(line for error in entry.errors for line in _error_lines(error))]
    return [*lines, ""]


def _total_line(entries: list[TraceEntry]) -> str:
    tokens = sum(entry.tokens_used["total"] for entry in entries)
    calls = sum(len(entry.model_calls) for entry in entries)
    took = sum(entry.duration_ms or 0 for entry in entries)
    return f"TOTAL  {len(entries)} steps   {tokens:,} tokens   {calls} model calls   {took:,} ms"


def score_text(record: CaseRecord) -> str:
    """The score to two decimals (three when it needs them) and its band, or `no score`."""
    if record.score is None:
        return "no score"
    score = f"{record.score:.3f}"
    return f"score {score.removesuffix('0')}, {record.band} band"


def _decision_lines(events: list[Event]) -> list[str]:
    """What code did after the agents: the rules it fired, the decision and the status."""
    record = project(events)
    if record.decision is None:
        return []
    fired = [f"  {r.rule_id:<3} {r.kind:<9} {r.description}" for r in record.fired_rules]
    recorded = next(event.data for event in events if event.type == "decision_recorded")
    proposed = recorded["proposed_decision"] or "nothing"
    sources = f"(code: {recorded['code_decision']}, agent proposed: {proposed})"
    return [
        "RULES FIRED BY CODE" if fired else "RULES FIRED BY CODE   none",
        *fired,
        f"DECISION   {record.decision}   {sources}   {score_text(record)}",
        f"STATUS     {record.status}",
    ]


def render_trace(events: Iterable[Event]) -> str:
    """The trace of one case as text: a header, one block per agent step, then totals."""
    events = list(events)
    opened = events[0].data
    entries = trace_entries(events)
    header = f"CASE {events[0].case_id}   as of {opened['as_of']}"
    lines = [f"{header}   rulebook {opened['rulebook_version']}", _RULE]
    for number, entry in enumerate(entries, 1):
        lines += _step_lines(number, entry)
    lines += _decision_lines(events)
    return "\n".join([*lines, _RULE, _total_line(entries)])
