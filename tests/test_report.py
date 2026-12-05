"""Cost and latency arithmetic, checked against ledgers built with fixed token counts.

The prices here are invented round numbers on invented models, so every expected value
can be worked out by hand and nothing depends on the real price file.
"""

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from casefile.ledger import Event, Ledger, open_case
from casefile.report import (
    CaseCost,
    Pricing,
    PricingError,
    call_cost,
    case_report,
    load_pricing,
    runs_report,
)
from tests.builders import AS_OF, REPO_ROOT

# USD per million tokens: cheap is 1 in / 2 out, dear is 10 in / 20 out.
PRICING = Pricing.model_validate(
    {
        "checked_on": "2026-12-03",
        "source_url": "https://example.test/prices",
        "models": {
            "cheap": {"input_per_mtok": 1.0, "output_per_mtok": 2.0},
            "dear": {"input_per_mtok": 10.0, "output_per_mtok": 20.0},
            "tiered": {
                "input_per_mtok": 1.0,
                "output_per_mtok": 2.0,
                "long_prompt": {
                    "over_input_tokens": 100_000,
                    "input_per_mtok": 5.0,
                    "output_per_mtok": 10.0,
                },
            },
        },
    }
)


def _ok(model: str, tokens_in: int, tokens_out: int, **extra: Any) -> dict[str, Any]:  # noqa: ANN401
    return {"model": model, "input_tokens": tokens_in, "output_tokens": tokens_out} | extra


def _failed(model: str) -> dict[str, Any]:
    return {"model": model, "role": "primary", "attempt": 1, "error": "LLMTimeout: no answer"}


def _step(  # noqa: PLR0913 - a test builder; every argument is one column of the table
    ledger: Ledger,
    step: str,
    calls: list[dict[str, Any]],
    duration_ms: int,
    *,
    attempts: int = 1,
    failed: bool = False,
) -> None:
    entry = {"step": step, "agent": f"{step}_agent"}
    ledger.append("step_started", entry | {"input": {}})
    used_in = sum(call.get("input_tokens", 0) for call in calls)
    used_out = sum(call.get("output_tokens", 0) for call in calls)
    tokens = {"input": used_in, "output": used_out, "total": used_in + used_out}
    end = {"attempts": attempts, "duration_ms": duration_ms, "tokens_used": tokens}
    end |= {"model_calls": calls} | ({"error": "LLMTimeout: no answer"} if failed else {})
    ledger.append("step_failed" if failed else "step_completed", entry | end)


def _close(ledger: Ledger, decision: str, status: str) -> tuple[Event, ...]:
    ledger.append("decision_recorded", {"decision": decision, "rule_ids": []})
    ledger.append("case_closed", {"status": status})
    return ledger.events


def full_case(case_id: str = "case-a", path: Path | None = None) -> tuple[Event, ...]:
    """Four steps, 10,000 ms in all. Risk scoring fails once and is answered by the fallback."""
    ledger = Ledger(case_id, path)
    open_case(ledger, {"business_name": "Test Co"}, AS_OF, "test-version")
    _step(ledger, "intake", [_ok("cheap", 1_000, 500)], 1_000)
    _step(ledger, "enrichment", [_ok("cheap", 2_000, 100), _ok("cheap", 3_000, 150)], 2_000)
    fallback = _ok("cheap", 4_000, 1_000, role="fallback", attempt=2)
    _step(ledger, "risk_scoring", [_failed("dear"), fallback], 5_000)
    _step(ledger, "recommendation", [_ok("dear", 2_000, 300)], 2_000, attempts=2)
    return _close(ledger, "approve", "decided")


def short_case(case_id: str = "case-b", path: Path | None = None) -> tuple[Event, ...]:
    """Intake completes; enrichment fails without a billed token."""
    ledger = Ledger(case_id, path)
    open_case(ledger, {"business_name": "Test Co"}, AS_OF, "test-version")
    _step(ledger, "intake", [_ok("cheap", 1_000, 500)], 1_000)
    _step(ledger, "enrichment", [_failed("cheap")], 0, failed=True)
    return _close(ledger, "refer", "needs_human_review")


def _report(events: tuple[Event, ...] | None = None) -> CaseCost:
    return case_report(events or full_case(), PRICING)


# --- One model call ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (_ok("cheap", 1_000_000, 0), 1.0),
        (_ok("cheap", 0, 1_000_000), 2.0),
        (_ok("cheap", 1_000, 500), 0.002),
        (_ok("dear", 2_000, 300), 0.026),
        (_failed("dear"), 0.0),
    ],
    ids=["a million in", "a million out", "in plus out", "the dear model", "failed call"],
)
def test_call_cost_is_input_times_its_price_plus_output_times_its_price(
    call: dict[str, Any], expected: float
) -> None:
    assert call_cost(call, PRICING) == pytest.approx(expected)


def test_call_cost_of_a_model_that_is_not_in_the_price_file_is_unknown_not_zero() -> None:
    assert call_cost(_ok("unlisted", 1_000, 500), PRICING) is None


@pytest.mark.parametrize(
    ("tokens_in", "expected"),
    [(100_000, 0.1 + 0.002), (100_001, 0.500005 + 0.01)],
    ids=["at the threshold: normal prices", "over the threshold: long-prompt prices"],
)
def test_call_cost_uses_the_long_prompt_prices_only_above_the_threshold(
    tokens_in: int, expected: float
) -> None:
    assert call_cost(_ok("tiered", tokens_in, 1_000), PRICING) == pytest.approx(expected)


# --- One case ---------------------------------------------------------------------------


def test_case_report_per_agent_tokens_are_the_sums_of_that_steps_model_calls() -> None:
    steps = {step.step: (step.input_tokens, step.output_tokens) for step in _report().steps}

    assert steps == {
        "intake": (1_000, 500),
        "enrichment": (5_000, 250),
        "risk_scoring": (4_000, 1_000),
        "recommendation": (2_000, 300),
    }


def test_case_report_per_agent_cost_prices_each_call_at_the_model_that_answered_it() -> None:
    costs = {step.step: step.cost_usd for step in _report().steps}

    # risk_scoring: the dear model failed (nothing billed), the cheap fallback answered.
    assert costs == pytest.approx(
        {"intake": 0.002, "enrichment": 0.0055, "risk_scoring": 0.006, "recommendation": 0.026}
    )


def test_case_report_per_agent_counts_model_calls_retries_and_step_attempts() -> None:
    counts = {s.step: (s.model_calls, s.retries, s.attempts) for s in _report().steps}

    assert counts == {
        "intake": (1, 0, 1),
        "enrichment": (2, 0, 1),
        "risk_scoring": (2, 1, 1),
        "recommendation": (1, 1, 2),
    }


def test_case_report_per_agent_names_every_model_that_was_called() -> None:
    models = {step.step: step.models for step in _report().steps}

    assert models["risk_scoring"] == ["dear", "cheap"]
    assert models["enrichment"] == ["cheap"]


def test_case_report_totals_are_the_sums_of_the_steps() -> None:
    report = _report()

    assert (report.case_id, report.decision, report.status) == ("case-a", "approve", "decided")
    assert (report.input_tokens, report.output_tokens) == (12_000, 2_050)
    assert (report.duration_ms, report.model_calls, report.retries) == (10_000, 6, 2)
    assert report.cost_usd == pytest.approx(0.0395)


def test_case_report_names_the_slowest_step_and_its_share_of_the_case() -> None:
    report = _report()

    assert (report.slowest_step, report.slowest_share) == ("risk_scoring", pytest.approx(0.5))
    assert [step.duration_share for step in report.steps] == pytest.approx([0.1, 0.2, 0.5, 0.2])


def test_case_report_of_a_case_that_failed_early_lists_only_the_steps_that_ran() -> None:
    report = _report(short_case())

    assert [(step.step, step.status) for step in report.steps] == [
        ("intake", "completed"),
        ("enrichment", "failed"),
    ]
    assert (report.decision, report.status) == ("refer", "needs_human_review")
    assert report.cost_usd == pytest.approx(0.002)
    assert (report.slowest_step, report.slowest_share) == ("intake", pytest.approx(1.0))


def test_case_report_with_an_unpriced_model_has_no_cost_for_that_step_or_the_case() -> None:
    ledger = Ledger("case-c")
    open_case(ledger, {"business_name": "Test Co"}, AS_OF, "test-version")
    _step(ledger, "intake", [_ok("cheap", 1_000, 500)], 1_000)
    _step(ledger, "enrichment", [_ok("unlisted", 1_000, 500)], 1_000)

    report = _report(_close(ledger, "approve", "decided"))

    assert [step.cost_usd for step in report.steps] == [pytest.approx(0.002), None]
    assert report.cost_usd is None
    assert report.input_tokens == 2_000


# --- Several runs -----------------------------------------------------------------------


def test_runs_report_means_are_over_the_runs_and_say_how_many_there_were() -> None:
    report = runs_report([_report(full_case()), _report(short_case())])

    assert (report.runs, report.priced_runs) == (2, 2)
    assert report.mean_cost_usd == pytest.approx((0.0395 + 0.002) / 2)
    assert report.mean_duration_ms == pytest.approx(5_500)


def test_runs_report_scales_the_mean_cost_to_one_and_ten_thousand_cases() -> None:
    report = runs_report([_report(full_case()), _report(short_case())])

    assert [(s.cases, s.cost_usd) for s in report.scale] == [
        (1_000, pytest.approx(20.75)),
        (10_000, pytest.approx(207.5)),
    ]


def test_runs_report_scales_the_mean_duration_to_hours_run_one_after_another() -> None:
    report = runs_report([_report(full_case()), _report(short_case())])

    # 5.5 s per case: 1,000 cases take 5,500 s.
    assert [s.sequential_hours for s in report.scale] == pytest.approx(
        [5_500 / 3600, 55_000 / 3600]
    )


def test_runs_report_mean_per_agent_is_over_the_runs_in_which_that_agent_ran() -> None:
    report = runs_report([_report(full_case()), _report(short_case())])

    agents = {a.step: (a.runs, a.mean_cost_usd, a.mean_duration_ms) for a in report.agents}
    assert list(agents) == ["intake", "enrichment", "risk_scoring", "recommendation"]
    assert agents["intake"] == (2, pytest.approx(0.002), pytest.approx(1_000))
    assert agents["enrichment"] == (2, pytest.approx(0.00275), pytest.approx(1_000))
    assert agents["recommendation"] == (1, pytest.approx(0.026), pytest.approx(2_000))


def test_runs_report_leaves_an_unpriced_run_out_of_the_cost_mean_and_says_so() -> None:
    unpriced = _report(full_case()).model_copy(update={"cost_usd": None})

    report = runs_report([_report(full_case()), unpriced])

    assert (report.runs, report.priced_runs) == (2, 1)
    assert report.mean_cost_usd == pytest.approx(0.0395)
    assert report.mean_duration_ms == pytest.approx(10_000)


def test_runs_report_of_no_runs_has_no_means_and_no_scale() -> None:
    report = runs_report([])

    assert (report.runs, report.mean_cost_usd, report.mean_duration_ms) == (0, None, None)
    assert report.scale == []


# --- The price file ---------------------------------------------------------------------


def test_load_pricing_reads_the_repository_price_file_with_its_date_and_source() -> None:
    pricing = load_pricing(REPO_ROOT / "config" / "pricing.yaml")

    assert isinstance(pricing.checked_on, date)
    assert pricing.source_url.startswith("https://")
    assert all(price.input_per_mtok > 0 for price in pricing.models.values())


@pytest.mark.parametrize(
    "content",
    [None, "models: [", "checked_on: 2026-12-03\n", "models:\n  m:\n    input_per_mtok: -1\n"],
    ids=["file missing", "not yaml", "no models", "negative price"],
)
def test_load_pricing_that_cannot_be_used_fails_with_a_message_naming_the_file(
    tmp_path: Path, content: str | None
) -> None:
    path = tmp_path / "pricing.yaml"
    if content is not None:
        path.write_text(content)

    with pytest.raises(PricingError, match="pricing.yaml"):
        load_pricing(path)


# --- Reasoning tokens -------------------------------------------------------------------


def _reasoning_case(*counts: int | None) -> tuple[Event, ...]:
    """One risk scoring step whose calls report the given reasoning-token counts."""
    ledger = Ledger("case-r")
    open_case(ledger, {"business_name": "Test Co"}, AS_OF, "test-version")
    calls = [
        _ok("dear", 1_000, 500) | ({} if count is None else {"reasoning_tokens": count})
        for count in counts
    ]
    _step(ledger, "risk_scoring", calls, 1_000)
    return _close(ledger, "approve", "decided")


def test_case_report_sums_the_reasoning_tokens_the_calls_reported() -> None:
    report = _report(_reasoning_case(120, 30))

    assert (report.steps[0].reasoning_tokens, report.reasoning_tokens) == (150, 150)


def test_case_report_reasoning_tokens_are_already_inside_output_and_add_no_cost() -> None:
    with_count, without = _report(_reasoning_case(120)), _report(_reasoning_case(None))

    assert with_count.output_tokens == without.output_tokens == 500
    assert with_count.cost_usd == pytest.approx(without.cost_usd)


def test_case_report_reasoning_is_unknown_when_no_call_reported_a_count() -> None:
    report = _report(_reasoning_case(None))

    assert (report.steps[0].reasoning_tokens, report.reasoning_tokens) == (None, None)


def test_case_report_a_reported_zero_stays_zero_not_unknown() -> None:
    assert _report(_reasoning_case(0)).steps[0].reasoning_tokens == 0
