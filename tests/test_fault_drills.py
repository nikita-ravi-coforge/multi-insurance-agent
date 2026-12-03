"""The failure path end to end: retry, fall back, then escalate to a person.

Scripted model, fake clock, faults injected from outside. Every drill checks the rows of
the fault-drill skill: the run returns, the attempts match the configured limit, backoff
grows, every attempt is in the ledger, and nothing is guessed.
"""

from pathlib import Path
from typing import Any

import pytest
import yaml

from casefile.ledger import Event
from casefile.llm import registry
from casefile.llm.fake import FaultInjector, parse_fault
from casefile.llm.settings import Settings, load_settings
from casefile.lookups import Lookups
from casefile.pipeline import CaseOutcome, run_case
from casefile.rulebook import Rulebook
from casefile.tracing import TraceEntry, trace_entries
from tests.builders import AS_OF, REPO_ROOT
from tests.scripted import application, fake_from, raw_replies, repository_lookups

CASE = "APP-1004"
GOLDEN = yaml.safe_load((REPO_ROOT / "golden" / "expectations.yaml").read_text())["cases"][CASE]
SETTINGS = load_settings({}, REPO_ROOT / "config" / "models.yaml")


def _drill(
    rulebook: Rulebook,
    fault: str,
    *,
    settings: Settings = SETTINGS,
    replies: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[CaseOutcome, list[float]]:
    waits: list[float] = []
    model = fake_from(replies or raw_replies(CASE))
    injected = parse_fault(fault)
    client = registry.compose(
        settings, model, model, wrap=lambda c: FaultInjector(c, injected), sleep=waits.append
    )
    outcome = run_case(
        application(CASE),
        llm=client,
        lookups=repository_lookups(rulebook),
        rulebook=rulebook,
        as_of=AS_OF,
    )
    return outcome, waits


def _of(outcome: CaseOutcome, event_type: str) -> list[Event]:
    return [event for event in outcome.events if event.type == event_type]


def _entry(outcome: CaseOutcome, step: str) -> TraceEntry:
    return next(entry for entry in trace_entries(outcome.events) if entry.step == step)


# --- Everything fails: the golden drill -------------------------------------------------


def test_golden_drill_names_the_fault_these_tests_inject() -> None:
    assert GOLDEN["with_fault"]["fault"] == {
        "step": "risk_scoring",
        "kind": "timeout",
        "attempts": "all",
    }


def test_drill_every_attempt_fails_the_run_returns_a_referral_for_a_person(
    rulebook: Rulebook,
) -> None:
    outcome, _ = _drill(rulebook, "risk_scoring:timeout")

    expected = GOLDEN["with_fault"]
    record = outcome.record
    assert (record.decision, record.status) == (expected["decision"], expected["status"])
    assert [rule.rule_id for rule in record.fired_rules] == expected["must_fire"]
    assert (record.score, record.band, record.factors) == (None, None, [])
    assert record.failed_step == "risk_scoring"


def test_drill_every_attempt_fails_attempts_match_the_configured_limit_and_backoff_grows(
    rulebook: Rulebook,
) -> None:
    outcome, waits = _drill(rulebook, "risk_scoring:timeout")

    calls = _of(outcome, "step_failed")[0].data["model_calls"]
    assert [(c["role"], c["attempt"], c["error"]) for c in calls] == [
        *[
            ("primary", n, "LLMTimeout: injected timeout")
            for n in range(1, SETTINGS.max_retries + 2)
        ],
        ("fallback", SETTINGS.max_retries + 2, "LLMTimeout: injected timeout"),
    ]
    assert waits == [0.5 * 2**n for n in range(SETTINGS.max_retries)]
    assert waits == sorted(set(waits))


def test_drill_failed_step_says_why_with_the_attempts_recorded_per_model(
    rulebook: Rulebook,
) -> None:
    outcome, _ = _drill(rulebook, "risk_scoring:timeout")

    failed = _of(outcome, "step_failed")[0].data
    assert (failed["step"], failed["kind"]) == ("risk_scoring", "model")
    assert failed["error"] == "LLMTimeout: injected timeout"
    assert failed["failure"] == (
        f"failed after 4 attempts (3 on {SETTINGS.model_strong}, "
        f"1 on fallback {SETTINGS.fallback_model_strong})"
    )


@pytest.mark.parametrize("max_retries", [0, 1, 3])
def test_drill_failure_message_counts_the_attempts_that_happened_not_a_fixed_number(
    rulebook: Rulebook, max_retries: int
) -> None:
    settings = SETTINGS.model_copy(update={"max_retries": max_retries})

    outcome, _ = _drill(rulebook, "risk_scoring:timeout", settings=settings)

    failure = _of(outcome, "step_failed")[0].data["failure"]
    assert failure.startswith(f"failed after {max_retries + 2} attempts ")
    assert f"({max_retries + 1} on {SETTINGS.model_strong}, 1 on fallback " in failure


def test_drill_steps_after_the_failed_step_do_not_run(rulebook: Rulebook) -> None:
    outcome, _ = _drill(rulebook, "risk_scoring:timeout")

    started = [event.data["step"] for event in _of(outcome, "step_started")]
    assert started == ["intake", "enrichment", "risk_scoring"]
    assert [e.type for e in outcome.events][-4:] == [
        "step_failed",
        "rule_fired",
        "decision_recorded",
        "case_closed",
    ]
    assert outcome.record.recommendation is None


def test_drill_trace_entry_of_the_failed_step_has_status_retries_and_every_error(
    rulebook: Rulebook,
) -> None:
    outcome, _ = _drill(rulebook, "risk_scoring:timeout")

    entry = _entry(outcome, "risk_scoring")
    assert (entry.status, entry.output, entry.retries) == ("failed", None, 3)
    assert entry.errors == [
        *[f"model call {n} failed: LLMTimeout: injected timeout" for n in (1, 2, 3, 4)],
        "step failed: LLMTimeout: injected timeout; "
        + _of(outcome, "step_failed")[0].data["failure"],
    ]


# --- The other rows of the drill table --------------------------------------------------


def test_drill_fails_once_then_succeeds_one_retry_and_the_decision_is_unaffected(
    rulebook: Rulebook,
) -> None:
    clean, _ = _drill(rulebook, "recommendation:timeout:1")
    outcome, waits = _drill(rulebook, "risk_scoring:timeout:1")

    assert (waits, _entry(outcome, "risk_scoring").retries) == ([0.5], 1)
    assert _of(outcome, "step_failed") == []
    assert (outcome.record.decision, outcome.record.score) == (
        clean.record.decision,
        clean.record.score,
    )
    assert outcome.record.decision == GOLDEN["decision"]


def test_drill_primary_out_of_retries_the_fallback_completes_the_step(rulebook: Rulebook) -> None:
    outcome, _ = _drill(rulebook, "risk_scoring:timeout:3")

    calls = _entry(outcome, "risk_scoring").model_calls
    assert [call["role"] for call in calls] == ["primary", "primary", "primary", "fallback"]
    assert "error" not in calls[-1]
    assert (outcome.record.decision, outcome.record.failed_step) == (GOLDEN["decision"], None)


def test_drill_malformed_reply_then_valid_retry_carries_the_error_back_to_the_model(
    rulebook: Rulebook,
) -> None:
    replies = raw_replies(CASE)
    replies["risk_scoring"].insert(0, {"data": {"factors": "none"}})
    model = fake_from(replies)
    client = registry.compose(SETTINGS, model, model, sleep=lambda _: None)

    outcome = run_case(
        application(CASE),
        llm=client,
        lookups=repository_lookups(rulebook),
        rulebook=rulebook,
        as_of=AS_OF,
    )

    asked = [r for r in model.requests if r.step == "risk_scoring"]
    assert len(asked) == 2
    assert "reply does not match RiskScoringProposal" in asked[1].messages[-1].content
    assert (outcome.record.decision, outcome.record.failed_step) == (GOLDEN["decision"], None)


@pytest.mark.parametrize("kind", ["malformed_reply", "rate_limit", "server_error"])
def test_drill_every_kind_of_model_failure_every_time_refers_under_r5(
    rulebook: Rulebook, kind: str
) -> None:
    outcome, _ = _drill(rulebook, f"risk_scoring:{kind}")

    record = outcome.record
    assert (record.decision, record.status, record.score) == ("refer", "needs_human_review", None)
    assert [rule.rule_id for rule in record.fired_rules] == ["R5"]


@pytest.mark.parametrize("step", ["intake", "enrichment", "recommendation"])
def test_drill_any_step_failing_for_good_refers_and_names_that_step(
    rulebook: Rulebook, step: str
) -> None:
    outcome, _ = _drill(rulebook, f"{step}:timeout")

    record = outcome.record
    assert (record.decision, record.failed_step) == ("refer", step)
    assert _of(outcome, "step_failed")[0].data["step"] == step


# --- Lookup data that cannot be read: handled the same way ------------------------------


def _unreadable_lookup_run(rulebook: Rulebook, tmp_path: Path) -> CaseOutcome:
    for name in ("property_record", "location_hazard"):
        (tmp_path / f"{name}.json").write_text(
            (REPO_ROOT / "data/lookups" / f"{name}.json").read_text()
        )
    (tmp_path / "claims_history.json").write_text("{cut off")
    lookups = Lookups(tmp_path, as_of=AS_OF, lookback_years=rulebook.claims_lookback_years)
    return run_case(
        application(CASE),
        llm=fake_from(raw_replies(CASE)),
        lookups=lookups,
        rulebook=rulebook,
        as_of=AS_OF,
    )


def test_drill_unreadable_lookup_data_fails_enrichment_and_refers_under_r5(
    rulebook: Rulebook, tmp_path: Path
) -> None:
    outcome = _unreadable_lookup_run(rulebook, tmp_path)

    record = outcome.record
    assert (record.decision, record.status, record.score) == ("refer", "needs_human_review", None)
    assert [rule.rule_id for rule in record.fired_rules] == ["R5"]
    assert record.failed_step == "enrichment"


def test_drill_unreadable_lookup_data_is_recorded_as_a_lookup_failure_with_no_guessed_facts(
    rulebook: Rulebook, tmp_path: Path
) -> None:
    outcome = _unreadable_lookup_run(rulebook, tmp_path)

    failed = _of(outcome, "step_failed")[0].data
    assert (failed["step"], failed["kind"]) == ("enrichment", "lookup")
    assert failed["error"].startswith("LookupUnavailable: ")
    assert "claims_history" in failed["error"]
    assert not [fact for fact in outcome.record.facts if fact.field.startswith("lookup.")]
    assert [e.data["step"] for e in _of(outcome, "step_started")] == ["intake", "enrichment"]
    assert _entry(outcome, "enrichment").errors[-1] == f"step failed: {failed['error']}"
