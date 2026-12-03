import re

import pytest

from casefile.gatekeeper import submit
from casefile.ledger import Ledger, project
from casefile.rulebook import Rulebook
from casefile.schemas import RecommendationProposal
from tests.builders import a_case_after_enrichment, a_scored_case, fire

PROTECTED = {"F_PROTECTED_AND_CLAIM_FREE": -0.05}


def _propose(
    ledger: Ledger,
    rulebook: Rulebook,
    decision: str,
    rule_ids: tuple[str, ...] = (),
    **extra: object,
) -> object:
    fields = {"decision": decision, "rationale": "r", "rule_ids": list(rule_ids), "fact_ids": []}
    proposal = RecommendationProposal(**(fields | extra))
    return submit(ledger, rulebook, "recommendation", proposal)


def _case(rulebook: Rulebook, *fired: str) -> Ledger:
    ledger = a_scored_case(rulebook, PROTECTED)
    for rule_id in fired:
        fire(ledger, rulebook, rule_id)
    return ledger


# fired rules, proposed decision -> committed?
TABLE = [
    ((), "approve", True),
    ((), "refer", True),
    ((), "deny", False),
    (("R1",), "approve", False),
    (("R1",), "refer", True),
    (("R1",), "deny", False),
    (("K1",), "approve", False),
    (("K1",), "refer", False),
    (("K1",), "deny", True),
    (("K1", "R1"), "deny", True),
]
IDS = [
    "clean_approve",
    "clean_escalated_to_refer",
    "clean_deny_without_knockout",
    "refer_rule_fired_but_approve_proposed",
    "refer_rule_fired_refer",
    "refer_rule_fired_but_deny_proposed",
    "knockout_fired_but_approve_proposed",
    "knockout_fired_but_refer_proposed",
    "knockout_fired_deny",
    "knockout_and_refer_rule_deny",
]


@pytest.mark.parametrize("row", TABLE, ids=IDS)
def test_submit_recommendation_is_held_to_the_agent_decision_limits(
    rulebook: Rulebook, row: tuple[tuple[str, ...], str, bool]
) -> None:
    fired, proposed, committed = row
    ledger = _case(rulebook, *fired)

    result = _propose(ledger, rulebook, proposed)

    assert result.committed is committed
    assert (project(ledger.events).recommendation is not None) is committed


def test_submit_recommendation_rejection_names_both_decisions(rulebook: Rulebook) -> None:
    result = _propose(_case(rulebook, "R1"), rulebook, "approve")

    assert re.search("approve.*not allowed.*refer", result.reasons[0])


def test_submit_recommendation_citing_a_rule_that_did_not_fire_is_rejected(
    rulebook: Rulebook,
) -> None:
    result = _propose(_case(rulebook, "R1"), rulebook, "refer", rule_ids=("R1", "R4"))

    assert result.committed is False
    assert re.search("R4.*did not fire", result.reasons[0])


def test_submit_recommendation_citing_an_invented_fact_is_rejected(rulebook: Rulebook) -> None:
    result = _propose(_case(rulebook), rulebook, "approve", fact_ids=["f-999"])

    assert result.committed is False
    assert re.search("f-999.*does not exist", result.reasons[0])


def test_submit_recommendation_citing_real_rules_and_facts_is_committed(rulebook: Rulebook) -> None:
    ledger = _case(rulebook, "R1")
    fact_id = project(ledger.events).current["has_sprinklers"].fact_id

    result = _propose(ledger, rulebook, "refer", rule_ids=("R1",), fact_ids=[fact_id])

    assert result.committed is True


def test_submit_recommendation_empty_rationale_is_rejected(rulebook: Rulebook) -> None:
    result = _propose(_case(rulebook), rulebook, "approve", rationale="  ")

    assert result.committed is False
    assert "rationale" in result.reasons[0]


def test_submit_recommendation_after_a_failed_step_is_rejected(rulebook: Rulebook) -> None:
    ledger = a_case_after_enrichment(rulebook)
    ledger.append("step_failed", {"step": "risk_scoring", "agent": "a", "error": "timeout"})

    result = _propose(ledger, rulebook, "refer")

    assert result.committed is False
    assert re.search("risk_scoring failed", result.reasons[0])


def test_submit_recommendation_before_any_score_is_rejected(rulebook: Rulebook) -> None:
    result = _propose(a_case_after_enrichment(rulebook), rulebook, "approve")

    assert result.committed is False
    assert "no score" in result.reasons[0]
