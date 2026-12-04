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
from casefile.tracing import TraceEntry, reasoning_tokens, trace_entries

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


def _sum_reported(counts: Iterable[int | None]) -> int | None:
    """The total of the counts that were reported, or None when none was."""
    reported = [count for count in counts if count is not None]
    return sum(reported) if reported else None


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
    reasoning_tokens: int | None = None  # inside output_tokens; None when not reported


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
    reasoning_tokens: int | None = None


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
        reasoning_tokens=reasoning_tokens(calls),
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
        reasoning_tokens=_sum_reported(step.reasoning_tokens for step in steps),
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


# --- The readable report ----------------------------------------------------------------

WIDTH = 108  # the same width as the trace, so both fit one screenshot
_RULE = "=" * WIDTH
_HEAD = (
    f"  {'step':<15}{'model':<20}{'calls':>6}{'retries':>8}{'attempts':>9}"
    f"{'input':>8}{'output':>8}{'cost':>9}{'duration':>11}{'share':>6}"
)
_AGENT_HEAD = f"  {'step':<15}{'runs':>5}{'input':>9}{'output':>8}{'cost':>9}{'duration':>11}"


def _usd(cost: float | None, places: int = 4) -> str:
    return "n/a" if cost is None else f"${cost:,.{places}f}"


def _numbers(row: StepCost | CaseCost, share: float) -> str:
    """The columns a step row and a total row share: tokens, cost, duration and share."""
    tokens = f"{row.input_tokens:>8,}{row.output_tokens:>8,}"
    return f"{tokens}{_usd(row.cost_usd):>9}{row.duration_ms:>8,} ms{share:>6.0%}"


def _step_rows(step: StepCost) -> list[str]:
    model = step.models[0] if step.models else "none"
    counts = f"{step.model_calls:>6}{step.retries:>8}{step.attempts:>9}"
    row = f"  {step.step:<15}{model:<20}{counts}{_numbers(step, step.duration_share)}"
    rows = [row]
    if step.models[1:]:
        rows.append(f"{'':<17}also called: {', '.join(step.models[1:])}")
    if step.reasoning_tokens is not None:
        counted = f"{step.reasoning_tokens:,} of the {step.output_tokens:,} output tokens"
        rows.append(f"{'':<17}reasoning: {counted}")
    return rows


def _case_lines(case: CaseCost) -> list[str]:
    lines = [f"CASE {case.case_id}   {case.decision or 'no decision'}   {case.status}", _HEAD]
    lines += [row for step in case.steps for row in _step_rows(step)]
    counts = f"{case.model_calls:>6}{case.retries:>8}{'':>9}"
    lines.append(f"  {'total':<35}{counts}{_numbers(case, 1.0 if case.duration_ms else 0.0)}")
    if case.slowest_step:
        slowest = next(step for step in case.steps if step.step == case.slowest_step)
        took = f"{slowest.duration_ms:,} ms, {case.slowest_share:.0%} of the case"
        lines.append(f"  slowest step: {case.slowest_step}, {took}")
    return [*lines, ""]


def _agent_lines(report: RunsReport) -> list[str]:
    rows = [
        f"  {a.step:<15}{a.runs:>5}{a.mean_input_tokens:>9,.0f}{a.mean_output_tokens:>8,.0f}"
        f"{_usd(a.mean_cost_usd):>9}{a.mean_duration_ms:>8,.0f} ms"
        for a in report.agents
    ]
    return ["MEAN PER AGENT   over the runs in which the agent ran", _AGENT_HEAD, *rows, ""]


def _scale_lines(report: RunsReport) -> list[str]:
    if report.mean_duration_ms is None:
        return []
    runs = f"{report.runs} run{'s' if report.runs != 1 else ''}"
    seconds = report.mean_duration_ms / 1000
    lines = [f"SCALE   mean of {runs}: {_usd(report.mean_cost_usd)} and {seconds:.1f} s per case"]
    if report.priced_runs != report.runs:
        priced = f"{report.priced_runs} run{'s' if report.priced_runs != 1 else ''}"
        lines.append(f"  cost is the mean of the {priced} in which every model had a price")
    for scale in report.scale:
        cost, hours = _usd(scale.cost_usd, 2), scale.sequential_hours
        lines.append(f"  {scale.cases:>6,} cases{cost:>12}{hours:>8.1f} h one after another")
    return lines


def render_report(report: RunsReport, source: str, pricing: Pricing) -> str:
    """The report as text: one block per case, the mean per agent, then the scale-up."""
    runs = f"{report.runs} run{'s' if report.runs != 1 else ''}"
    lines = [
        f"COST AND LATENCY   {runs} from {source}",
        f"prices checked {pricing.checked_on.isoformat()} ({pricing.source_url})",
        _RULE,
    ]
    lines += [line for case in report.cases for line in _case_lines(case)]
    return "\n".join([*lines, *_agent_lines(report), *_scale_lines(report)])
