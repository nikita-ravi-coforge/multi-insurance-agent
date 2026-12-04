"""Cost and latency from ledgers.

Every number comes from the model calls a ledger recorded: tokens and duration per call,
priced at the model that answered it. Retries and fallbacks count because they were
paid for. Nothing here calls a model or reads anything but ledgers and the price file.
"""

from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, JsonValue, PositiveFloat, PositiveInt, ValidationError

from casefile.ledger import Event, project
from casefile.tracing import TraceEntry, trace_entries

_MTOK = 1_000_000
SCALE_CASES = (1_000, 10_000)


class PricingError(Exception):
    """The price file is missing or unusable."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LongPromptPrice(_Strict):
    over_input_tokens: PositiveInt
    input_per_mtok: PositiveFloat
    output_per_mtok: PositiveFloat


class ModelPrice(_Strict):
    """USD per million tokens. `long_prompt` prices apply to a request above its threshold."""

    input_per_mtok: PositiveFloat
    output_per_mtok: PositiveFloat
    long_prompt: LongPromptPrice | None = None


class Pricing(_Strict):
    checked_on: date
    source_url: str
    models: dict[str, ModelPrice]


def load_pricing(path: Path) -> Pricing:
    try:
        return Pricing.model_validate(yaml.safe_load(path.read_text()))
    except (OSError, yaml.YAMLError, ValidationError) as error:
        raise PricingError(f"cannot use price file {path}: {error}") from error


def call_cost(call: dict[str, JsonValue], pricing: Pricing) -> float | None:
    """What one model call cost in USD. None when its model has no price: never a guess."""
    tokens_in, tokens_out = call.get("input_tokens", 0), call.get("output_tokens", 0)
    if tokens_in == 0 and tokens_out == 0:
        return 0.0
    price = pricing.models.get(str(call.get("model")))
    if price is None:
        return None
    long = price.long_prompt
    rates = long if long is not None and tokens_in > long.over_input_tokens else price
    return (tokens_in * rates.input_per_mtok + tokens_out * rates.output_per_mtok) / _MTOK


def _sum_or_none(costs: Iterable[float | None]) -> float | None:
    """The total, or None as soon as one part is unknown."""
    known = list(costs)
    return None if any(cost is None for cost in known) else sum(known)


def _share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


# --- One case ---------------------------------------------------------------------------


class StepCost(_Strict):
    step: str
    agent: str
    status: str
    models: list[str]  # every model called, in the order first called
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    duration_ms: int
    duration_share: float  # of the case's total duration
    model_calls: int  # every call made, failed ones included
    retries: int  # model retries and fallbacks, plus gatekeeper reruns
    attempts: int  # times the step's proposal was submitted


class CaseCost(_Strict):
    case_id: str
    decision: str | None
    status: str
    steps: list[StepCost]
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    duration_ms: int
    model_calls: int
    retries: int
    slowest_step: str | None
    slowest_share: float


def _step_cost(entry: TraceEntry, pricing: Pricing, case_ms: int) -> StepCost:
    calls = entry.model_calls
    duration = entry.duration_ms or 0
    gatekeeper_reruns = entry.retries - sum(1 for call in calls if call.get("attempt", 1) > 1)
    return StepCost(
        step=entry.step,
        agent=entry.agent,
        status=entry.status,
        models=list(dict.fromkeys(str(call["model"]) for call in calls if "model" in call)),
        input_tokens=entry.tokens_used["input"],
        output_tokens=entry.tokens_used["output"],
        cost_usd=_sum_or_none(call_cost(call, pricing) for call in calls),
        duration_ms=duration,
        duration_share=_share(duration, case_ms),
        model_calls=len(calls),
        retries=entry.retries,
        attempts=gatekeeper_reruns + 1,
    )


def case_report(events: Iterable[Event], pricing: Pricing) -> CaseCost:
    """Tokens, cost and duration of one case, per agent step and in total."""
    events = list(events)
    record = project(events)
    entries = trace_entries(events)
    case_ms = sum(entry.duration_ms or 0 for entry in entries)
    steps = [_step_cost(entry, pricing, case_ms) for entry in entries]
    slowest = max(steps, key=lambda step: step.duration_ms, default=None)
    return CaseCost(
        case_id=record.case_id,
        decision=record.decision,
        status=record.status,
        steps=steps,
        input_tokens=sum(step.input_tokens for step in steps),
        output_tokens=sum(step.output_tokens for step in steps),
        cost_usd=_sum_or_none(step.cost_usd for step in steps),
        duration_ms=case_ms,
        model_calls=sum(step.model_calls for step in steps),
        retries=sum(step.retries for step in steps),
        slowest_step=slowest.step if slowest else None,
        slowest_share=slowest.duration_share if slowest else 0.0,
    )


# --- Several runs -----------------------------------------------------------------------


class AgentMean(_Strict):
    """One agent step averaged over the runs in which it ran."""

    step: str
    runs: int
    mean_input_tokens: float
    mean_output_tokens: float
    mean_cost_usd: float | None
    mean_duration_ms: float


class Scale(_Strict):
    cases: int
    cost_usd: float | None
    sequential_hours: float  # the cases run one after another


class RunsReport(_Strict):
    cases: list[CaseCost]
    runs: int
    priced_runs: int  # runs whose every model call had a price; the cost mean is over these
    mean_cost_usd: float | None
    mean_duration_ms: float | None
    agents: list[AgentMean]
    scale: list[Scale]


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _agent_mean(step: str, rows: list[StepCost]) -> AgentMean:
    priced = [row.cost_usd for row in rows if row.cost_usd is not None]
    return AgentMean(
        step=step,
        runs=len(rows),
        mean_input_tokens=_mean([row.input_tokens for row in rows]),
        mean_output_tokens=_mean([row.output_tokens for row in rows]),
        mean_cost_usd=_mean(priced) if len(priced) == len(rows) else None,
        mean_duration_ms=_mean([row.duration_ms for row in rows]),
    )


def _agent_means(cases: Sequence[CaseCost]) -> list[AgentMean]:
    rows = [step for case in cases for step in case.steps]
    order = list(dict.fromkeys(row.step for row in rows))
    return [_agent_mean(step, [row for row in rows if row.step == step]) for step in order]


def runs_report(cases: Sequence[CaseCost]) -> RunsReport:
    """Means over the runs given, and those means scaled to 1,000 and 10,000 cases."""
    costs = [case.cost_usd for case in cases if case.cost_usd is not None]
    mean_cost = _mean(costs)
    mean_ms = _mean([case.duration_ms for case in cases])
    scale = [
        Scale(
            cases=n,
            cost_usd=None if mean_cost is None else mean_cost * n,
            sequential_hours=mean_ms * n / 3_600_000,
        )
        for n in (SCALE_CASES if mean_ms is not None else ())
    ]
    return RunsReport(
        cases=list(cases),
        runs=len(cases),
        priced_runs=len(costs),
        mean_cost_usd=mean_cost,
        mean_duration_ms=mean_ms,
        agents=_agent_means(cases),
        scale=scale,
    )
