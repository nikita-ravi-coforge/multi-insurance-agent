"""The last part of a run: rules fired by code, the recommendation, the decision, the close."""

import copy
from typing import Any

from casefile.llm.fake import FakeLLM
from casefile.pipeline import CaseOutcome, run_case
from casefile.rulebook import Rulebook
from tests.builders import AS_OF
from tests.scripted import application, fake_from, raw_replies, repository_lookups

CASE = "APP-1001"
Replies = dict[str, list[dict[str, Any]]]


def _replies() -> Replies:
    return copy.deepcopy(raw_replies(CASE))


def _run(rulebook: Rulebook, replies: Replies | None = None) -> tuple[CaseOutcome, FakeLLM]:
    llm = fake_from(replies or _replies())
    outcome = run_case(
        application(CASE),
        llm=llm,
        lookups=repository_lookups(rulebook),
        rulebook=rulebook,
        as_of=AS_OF,
    )
    return outcome, llm


def _types(outcome: CaseOutcome) -> list[str]:
    return [event.type for event in outcome.events]


def _data(outcome: CaseOutcome, event_type: str) -> list[dict[str, Any]]:
    return [event.data for event in outcome.events if event.type == event_type]


def _with_a_claims_conflict() -> Replies:
    """The applicant states three prior claims; the lookup finds none."""
    replies = _replies()
    facts = replies["intake"][0]["data"]["facts"]
    next(f for f in facts if f["field"] == "prior_claims_count")["value"] = 3
    replies["recommendation"][0]["data"] |= {"decision": "refer", "rule_ids": ["R1"]}
    return replies


def _rejected_twice(replies: Replies, step: str, change: dict[str, Any]) -> Replies:
    bad = copy.deepcopy(replies[step][0])
    bad["data"] |= change
    replies[step] = [bad, bad]
    return replies


def test_run_case_clean_case_ends_with_recommendation_decision_and_close(
    rulebook: Rulebook,
) -> None:
    outcome, _ = _run(rulebook)

    assert _types(outcome)[10:] == [
        "step_started",
        "proposal_committed",
        "step_completed",
        "decision_recorded",
        "case_closed",
    ]
    assert outcome.events[10].data["step"] == "recommendation"


def test_run_case_recommendation_receives_the_score_band_and_factors_code_recorded(
    rulebook: Rulebook,
) -> None:
    outcome, _ = _run(rulebook)

    received = _data(outcome, "step_started")[3]["input"]
    committed = _data(outcome, "proposal_committed")[2]
    assert (received["score"], received["band"]) == (committed["score"], committed["band"])
    assert received["factors"] == committed["proposal"]["factors"]
    assert received["fired_rules"] == []
    assert {fact["fact_id"] for fact in received["facts"]} == {
        "f-011",
        "f-012",
        "f-019",
        "f-020",
        "f-023",
    }


def test_run_case_clean_case_records_the_decision_code_and_agent_agree_on(
    rulebook: Rulebook,
) -> None:
    outcome, _ = _run(rulebook)

    assert _data(outcome, "decision_recorded") == [
        {
            "decision": "approve",
            "rule_ids": [],
            "code_decision": "approve",
            "proposed_decision": "approve",
            "score": 0.1,
            "band": "approve",
        }
    ]
    assert _data(outcome, "case_closed") == [{"status": "decided"}]
    assert (outcome.record.decision, outcome.record.status) == ("approve", "decided")


def test_run_case_fires_rules_in_code_before_the_recommendation_step(rulebook: Rulebook) -> None:
    outcome, _ = _run(rulebook, _with_a_claims_conflict())

    types = _types(outcome)
    fired = _data(outcome, "rule_fired")
    assert [rule["rule_id"] for rule in fired] == ["R1"]
    assert fired[0] == {
        "rule_id": "R1",
        "description": "Applicant statement and lookup disagree on a material field.",
        "kind": "refer",
    }
    assert types.index("rule_fired") == 10
    assert outcome.events[11].data["input"]["fired_rules"] == fired


def test_run_case_fired_refer_rule_ends_as_refer_for_human_review(rulebook: Rulebook) -> None:
    outcome, _ = _run(rulebook, _with_a_claims_conflict())

    decision = _data(outcome, "decision_recorded")[0]
    assert (decision["decision"], decision["rule_ids"]) == ("refer", ["R1"])
    assert _data(outcome, "case_closed") == [{"status": "needs_human_review"}]


def test_run_case_agent_may_move_an_approve_to_refer_and_code_keeps_the_caution(
    rulebook: Rulebook,
) -> None:
    replies = _replies()
    replies["recommendation"][0]["data"]["decision"] = "refer"

    outcome, _ = _run(rulebook, replies)

    decision = _data(outcome, "decision_recorded")[0]
    assert (decision["code_decision"], decision["proposed_decision"]) == ("approve", "refer")
    assert (decision["decision"], decision["rule_ids"]) == ("refer", [])
    assert outcome.record.status == "needs_human_review"


def test_run_case_failed_step_skips_the_later_steps_and_refers_under_r5(
    rulebook: Rulebook,
) -> None:
    outcome, llm = _run(rulebook, _rejected_twice(_replies(), "risk_scoring", {"factors": []}))

    started = [data["step"] for data in _data(outcome, "step_started")]
    assert started == ["intake", "enrichment", "risk_scoring"]
    assert {request.step for request in llm.requests} == {"intake", "enrichment", "risk_scoring"}
    assert [rule["rule_id"] for rule in _data(outcome, "rule_fired")] == ["R5"]
    assert _types(outcome)[-4:] == ["step_failed", "rule_fired", "decision_recorded", "case_closed"]


def test_run_case_failed_step_decision_is_refer_with_no_score_and_no_guess(
    rulebook: Rulebook,
) -> None:
    outcome, _ = _run(rulebook, _rejected_twice(_replies(), "risk_scoring", {"factors": []}))

    assert _data(outcome, "decision_recorded") == [
        {
            "decision": "refer",
            "rule_ids": ["R5"],
            "code_decision": "refer",
            "proposed_decision": None,
            "score": None,
            "band": None,
        }
    ]
    assert (outcome.record.status, outcome.record.failed_step) == (
        "needs_human_review",
        "risk_scoring",
    )


def test_run_case_recommendation_rejected_twice_refers_under_r5(rulebook: Rulebook) -> None:
    replies = _rejected_twice(_replies(), "recommendation", {"fact_ids": ["f-999"]})

    outcome, _ = _run(rulebook, replies)

    decision = _data(outcome, "decision_recorded")[0]
    assert [rule["rule_id"] for rule in _data(outcome, "rule_fired")] == ["R5"]
    assert (decision["decision"], decision["rule_ids"], decision["proposed_decision"]) == (
        "refer",
        ["R5"],
        None,
    )
    assert _types(outcome)[-4:] == ["step_failed", "rule_fired", "decision_recorded", "case_closed"]
