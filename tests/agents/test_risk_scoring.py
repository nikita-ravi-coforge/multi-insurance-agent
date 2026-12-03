"""Unit tests for `risk_scoring_agent` against the scripted client.

The hardcoded input is one case after enrichment: no sprinklers, two verified prior
claims and a high flood zone. Code finds exactly three factors applicable to it.
"""

from typing import Any

import pytest

from casefile.agents.risk_scoring import risk_scoring_agent
from casefile.gatekeeper import CommitResult, submit
from casefile.ledger import Ledger, project
from casefile.llm.fake import Content, FakeLLM
from casefile.rulebook import Rulebook
from casefile.schemas import RiskScoringProposal, RiskScoringView
from casefile.views import risk_scoring_view
from tests.builders import a_case_after_enrichment, chosen

CASE_INTAKE: dict[str, Any] = {"has_sprinklers": False, "prior_claims_count": 2}
CASE_LOOKUPS: dict[str, dict[str, Any]] = {
    "property_record": {"has_sprinklers": False},
    "claims_history": {"prior_claims_count": 2},
    "location_hazard": {"flood_zone": "high"},
}
WEIGHTS = {"F_PRIOR_CLAIM": 0.10, "F_NO_SPRINKLERS": 0.12, "F_FLOOD_HIGH": 0.18}


def _case(rulebook: Rulebook) -> Ledger:
    return a_case_after_enrichment(rulebook, CASE_INTAKE, CASE_LOOKUPS)


def _view(ledger: Ledger, rulebook: Rulebook) -> RiskScoringView:
    return risk_scoring_view(project(ledger.events), rulebook)


def _reply(
    ledger: Ledger, weights: dict[str, float] = WEIGHTS, extra: tuple[dict[str, Any], ...] = ()
) -> dict[str, Any]:
    """A reply choosing each factor with the facts it depends on, plus raw extra choices."""
    factors = [chosen(ledger, factor, weight).model_dump() for factor, weight in weights.items()]
    return {"factors": factors + list(extra)}


def _fake(reply: Content) -> FakeLLM:
    return FakeLLM({"risk_scoring": [reply]})


def test_risk_scoring_agent_good_reply_returns_proposal_that_commits_with_code_computed_score(
    rulebook: Rulebook,
) -> None:
    ledger = _case(rulebook)
    expected = RiskScoringProposal.model_validate(_reply(ledger))
    llm = _fake(_reply(ledger))

    proposal = risk_scoring_agent(_view(ledger, rulebook), llm=llm)

    result = submit(ledger, rulebook, "risk_scoring", proposal)
    record = project(ledger.events)
    assert proposal == expected
    assert len(llm.requests) == 1
    assert result == CommitResult(committed=True)
    assert (record.score, record.band) == (pytest.approx(0.60), "refer")
