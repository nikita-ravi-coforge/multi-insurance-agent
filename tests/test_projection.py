from datetime import date
from pathlib import Path

import pytest

from casefile.ledger import Ledger, LedgerError, project, read_events
from casefile.schemas import ChosenFactor, FiredRuleView, RecommendationProposal
from tests.builders import a_fact, an_open_ledger, commit


def test_project_without_case_opened_fails() -> None:
    with pytest.raises(LedgerError, match="case_opened"):
        project([])


def test_project_opened_case_has_its_identity_and_nothing_else() -> None:
    record = project(an_open_ledger({"business_name": "Test Co"}).events)

    assert (record.case_id, record.as_of, record.rulebook_version) == (
        "case-1",
        date(2026, 12, 3),
        "test-version",
    )
    assert record.application == {"business_name": "Test Co"}
    assert (record.facts, record.status, record.decision, record.score) == ([], "open", None, None)


def test_project_committed_facts_appear_in_commit_order() -> None:
    ledger = an_open_ledger()
    first, second = (
        a_fact("year_built", 1990, fact_id="f-001"),
        a_fact("flood_zone", "low", fact_id="f-002"),
    )
    commit(ledger, "intake", [first])
    commit(ledger, "enrichment", [second])

    record = project(ledger.events)

    assert record.facts == [first, second]
    assert record.committed_steps == ["intake", "enrichment"]


def test_project_superseding_fact_replaces_the_old_one_in_current_but_not_in_history() -> None:
    ledger = an_open_ledger()
    old = a_fact("year_built", 1990, "self_reported", fact_id="f-001")
    new = a_fact("year_built", 1978, "conflicting", fact_id="f-002", supersedes="f-001")
    commit(ledger, "intake", [old])
    commit(ledger, "enrichment", [new])

    record = project(ledger.events)

    assert record.current == {"year_built": new}
    assert record.facts == [old, new]


def test_project_rejected_proposal_changes_nothing() -> None:
    ledger = an_open_ledger()
    before = project(ledger.events)
    rejected = {"step": "intake", "agent": "intake_agent", "proposal": {}, "reasons": ["bad"]}
    ledger.append("proposal_rejected", rejected)

    assert project(ledger.events) == before


def test_project_intake_commit_carries_the_injection_flag() -> None:
    ledger = an_open_ledger()
    commit(ledger, "intake", proposal={"facts": [], "injection_flagged": True})

    assert project(ledger.events).injection_flagged is True


def test_project_risk_scoring_commit_carries_factors_score_and_band() -> None:
    ledger = an_open_ledger()
    factor = ChosenFactor(factor_id="F_NO_ALARM", weight=0.04, fact_ids=["f-001"])
    proposal = {"factors": [factor.model_dump()]}
    commit(ledger, "risk_scoring", proposal=proposal, score=0.14, band="approve")

    record = project(ledger.events)

    assert (record.factors, record.score, record.band) == ([factor], 0.14, "approve")


def test_project_recommendation_rules_decision_and_close() -> None:
    ledger = an_open_ledger()
    rule = {"rule_id": "R1", "description": "Disagreement.", "kind": "refer"}
    proposal = RecommendationProposal(decision="refer", rationale="r", rule_ids=["R1"], fact_ids=[])
    ledger.append("rule_fired", rule)
    commit(ledger, "recommendation", proposal=proposal.model_dump())
    ledger.append("decision_recorded", {"decision": "refer", "rule_ids": ["R1"]})
    ledger.append("case_closed", {"status": "decided"})

    record = project(ledger.events)

    assert record.fired_rules == [FiredRuleView(**rule)]
    assert record.recommendation == proposal
    assert (record.decision, record.decision_rule_ids, record.status) == (
        "refer",
        ["R1"],
        "decided",
    )


def test_project_failed_step_is_recorded_and_first_failure_is_kept() -> None:
    ledger = an_open_ledger()
    ledger.append("step_failed", {"step": "risk_scoring", "agent": "a", "error": "timeout"})
    ledger.append("step_failed", {"step": "recommendation", "agent": "b", "error": "skipped"})

    assert project(ledger.events).failed_step == "risk_scoring"


def test_project_from_the_file_equals_project_from_memory(tmp_path: Path) -> None:
    path = tmp_path / "case-1.jsonl"
    ledger = an_open_ledger(path=path)
    commit(ledger, "intake", [a_fact("year_built", 1990, fact_id="f-001")])

    assert project(read_events(path)) == project(ledger.events)


def test_project_two_cases_share_nothing() -> None:
    first, second = an_open_ledger({"business_name": "One"}), Ledger("case-2")
    commit(first, "intake", [a_fact("year_built", 1990, fact_id="f-001")])
    second.append(
        "case_opened", {"application": {}, "as_of": "2026-12-03", "rulebook_version": "v"}
    )

    assert project(second.events).facts == []
