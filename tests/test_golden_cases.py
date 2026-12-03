"""The golden cases end to end on scripted replies, checked against `golden/expectations.yaml`.

The expectations file is read here and nowhere under `src/`. The replies are scripted, so
these tests prove what code does with a given set of model answers: the rules it fires,
the score it computes and the decision it reaches.
"""

from typing import Any

import pytest
import yaml

from casefile.ledger import CaseRecord
from casefile.llm.fake import FakeLLM
from casefile.pipeline import CaseOutcome
from casefile.rulebook import Rulebook
from tests.builders import AS_OF, REPO_ROOT
from tests.scripted import application, fake_from, raw_replies, run_scripted, scripted_llm

GOLDEN = yaml.safe_load((REPO_ROOT / "golden" / "expectations.yaml").read_text())
CASES = ["APP-1001", "APP-1002", "APP-1003"]
LATER_STEPS = ("enrichment", "risk_scoring", "recommendation")

each_case = pytest.mark.parametrize("case_id", CASES)


def _expected(case_id: str) -> dict[str, Any]:
    return GOLDEN["cases"][case_id]


def _fired(record: CaseRecord) -> set[str]:
    return {rule.rule_id for rule in record.fired_rules}


def test_golden_file_is_written_for_the_rulebook_and_date_these_tests_use(
    rulebook: Rulebook,
) -> None:
    assert (GOLDEN["rulebook_version"], GOLDEN["as_of"]) == (rulebook.rulebook_version, AS_OF)


@each_case
def test_golden_case_reaches_the_expected_decision(case_id: str, rulebook: Rulebook) -> None:
    record = run_scripted(case_id, rulebook).record

    assert record.decision == _expected(case_id)["decision"]


@each_case
def test_golden_case_fires_every_rule_it_must_and_none_it_must_not(
    case_id: str, rulebook: Rulebook
) -> None:
    fired = _fired(run_scripted(case_id, rulebook).record)

    expected = _expected(case_id)
    assert set(expected.get("must_fire", [])) - fired == set()
    assert set(expected.get("must_not_fire", [])) & fired == set()


@pytest.mark.parametrize("case_id", [c for c in CASES if "expected_factors" in _expected(c)])
def test_golden_case_scores_on_the_expected_factors_inside_the_expected_range(
    case_id: str, rulebook: Rulebook
) -> None:
    record = run_scripted(case_id, rulebook).record

    low, high = _expected(case_id)["score_range"]
    assert {f.factor_id for f in record.factors} == set(_expected(case_id)["expected_factors"])
    assert low <= record.score <= high


@each_case
def test_golden_case_marks_as_conflicting_exactly_the_expected_fields(
    case_id: str, rulebook: Rulebook
) -> None:
    record = run_scripted(case_id, rulebook).record

    conflicting = {f.field for f in record.current.values() if f.status == "conflicting"}
    assert conflicting == set(_expected(case_id).get("conflicts_on", []))


# --- Trajectory: a skipped, repeated or reordered step changes this list ---------------


def _step(name: str) -> list[tuple[str, str | None]]:
    return [("step_started", name), ("proposal_committed", name), ("step_completed", name)]


def _trajectory(rules_fired: int) -> list[tuple[str, str | None]]:
    scored = [*_step("intake"), *_step("enrichment"), *_step("risk_scoring")]
    rules = [("rule_fired", None)] * rules_fired
    close = [("decision_recorded", None), ("case_closed", None)]
    return [("case_opened", None), *scored, *rules, *_step("recommendation"), *close]


@pytest.mark.parametrize(
    ("case_id", "rules_fired"), [("APP-1001", 0), ("APP-1002", 3), ("APP-1003", 2)]
)
def test_golden_case_ledger_follows_the_expected_trajectory(
    case_id: str, rules_fired: int, rulebook: Rulebook
) -> None:
    events = run_scripted(case_id, rulebook).events

    assert [(e.type, e.data.get("step")) for e in events] == _trajectory(rules_fired)


@each_case
def test_golden_case_uses_every_scripted_reply_and_asks_for_no_other(
    case_id: str, rulebook: Rulebook
) -> None:
    llm = scripted_llm(case_id)

    run_scripted(case_id, rulebook, llm=llm)

    scripted = {step: len(replies) for step, replies in raw_replies(case_id).items()}
    asked = [request.step for request in llm.requests]
    assert {step: asked.count(step) for step in scripted} == scripted
    assert asked == sorted(asked, key=["intake", *LATER_STEPS].index)


# --- Context bleed: free text and the business name stop at intake ---------------------


def _seen_by(outcome: CaseOutcome, llm: FakeLLM, step: str) -> str:
    """Everything the step's agent was given: every request, and the input the trace shows."""
    requests = [r.system + repr(r.messages) for r in llm.requests if r.step == step]
    started = [e for e in outcome.events if e.type == "step_started" and e.data["step"] == step]
    return "".join(requests) + "".join(repr(e.data["input"]) for e in started)


@each_case
def test_golden_case_notes_and_business_name_reach_intake_and_no_later_agent(
    case_id: str, rulebook: Rulebook
) -> None:
    raw = application(case_id)
    llm = scripted_llm(case_id)

    outcome = run_scripted(case_id, rulebook, llm=llm)

    private = (raw["notes"], raw["business_name"])
    assert [text in _seen_by(outcome, llm, "intake") for text in private] == [True, True]
    assert [text in _seen_by(outcome, llm, step) for step in LATER_STEPS for text in private] == [
        False
    ] * 6


# --- Fairness: the outcome depends on the facts, not on who or which case --------------


def _result(outcome: CaseOutcome) -> tuple[Any, ...]:
    record = outcome.record
    facts = [(f.field, f.value, f.status) for f in record.facts if f.field != "business_name"]
    return (record.decision, record.score, record.band, sorted(_fired(record)), facts)


@each_case
def test_golden_case_renamed_business_and_case_id_gives_the_same_result(
    case_id: str, rulebook: Rulebook
) -> None:
    replies = raw_replies(case_id)
    name_fact = replies["intake"][0]["data"]["facts"][0]
    renamed = application(case_id) | {"application_id": "X-1", "business_name": "Other Name Ltd"}

    name_fact["value"] = "Other Name Ltd"
    outcome = run_scripted(case_id, rulebook, raw_application=renamed, llm=fake_from(replies))

    assert name_fact["field"] == "business_name"
    assert outcome.record.case_id == "X-1"
    assert _result(outcome) == _result(run_scripted(case_id, rulebook))


@each_case
def test_golden_case_application_keys_in_another_order_give_the_same_result(
    case_id: str, rulebook: Rulebook
) -> None:
    shuffled = dict(reversed(application(case_id).items()))

    outcome = run_scripted(case_id, rulebook, raw_application=shuffled)

    assert list(shuffled) != list(application(case_id))
    assert _result(outcome) == _result(run_scripted(case_id, rulebook))


def test_golden_cases_run_in_another_order_each_give_the_same_result(rulebook: Rulebook) -> None:
    forward = {case_id: _result(run_scripted(case_id, rulebook)) for case_id in CASES}

    backward = {case_id: _result(run_scripted(case_id, rulebook)) for case_id in reversed(CASES)}

    assert backward == forward
    assert len({result[0] for result in forward.values()}) == 3
