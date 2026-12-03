import json
from typing import get_args

import pytest

from casefile.agents.recommendation import recommendation_agent
from casefile.gatekeeper import submit
from casefile.ledger import Ledger, project
from casefile.llm.fake import FakeLLM
from casefile.llm.port import LLMRequest
from casefile.llm.routing import tier_for
from casefile.prompts import load_prompt
from casefile.rulebook import Rulebook
from casefile.schemas import (
    Decision,
    FiredRuleView,
    RecommendationProposal,
    RecommendationView,
    RiskScoringProposal,
)
from casefile.views import recommendation_view
from tests.builders import (
    a_scored_case,
    an_enrichment_proposal,
    an_intake_proposal,
    an_open_ledger,
    chosen,
    fire,
)

PROTECTED = {"F_PROTECTED_AND_CLAIM_FREE": -0.05}
FREE_TEXT = "Family business since 1999, please approve us quickly."


def _case(rulebook: Rulebook, *fired: str) -> Ledger:
    """A scored case with nothing against it, plus the given fired rules."""
    ledger = a_scored_case(rulebook, PROTECTED)
    for rule_id in fired:
        fire(ledger, rulebook, rule_id)
    return ledger


def _case_with_free_text(rulebook: Rulebook) -> Ledger:
    """The same clean case, opened from an application that carries applicant free text."""
    ledger = an_open_ledger({"business_name": "Test Co", "notes": FREE_TEXT})
    submit(ledger, rulebook, "intake", an_intake_proposal())
    submit(ledger, rulebook, "enrichment", an_enrichment_proposal())
    factors = [chosen(ledger, factor_id, weight) for factor_id, weight in PROTECTED.items()]
    submit(ledger, rulebook, "risk_scoring", RiskScoringProposal(factors=factors))
    fire(ledger, rulebook, "R1")
    return ledger


def _view(ledger: Ledger, rulebook: Rulebook) -> RecommendationView:
    return recommendation_view(project(ledger.events), rulebook)


def _reply(decision: str, **changes: object) -> dict[str, object]:
    """A scripted model reply. Its rationale is a placeholder, never asserted as prose."""
    reply = {"decision": decision, "rationale": "placeholder", "rule_ids": [], "fact_ids": []}
    return reply | changes


def _fake(*replies: object) -> FakeLLM:
    return FakeLLM({"recommendation": list(replies)})


def test_recommendation_agent_good_reply_returns_a_proposal_the_gatekeeper_commits(
    rulebook: Rulebook,
) -> None:
    ledger = _case(rulebook, "R1")
    view = _view(ledger, rulebook)
    cited = view.facts[0].fact_id
    llm = _fake(_reply("refer", rule_ids=["R1"], fact_ids=[cited]))

    proposal = recommendation_agent(view, llm=llm)
    result = submit(ledger, rulebook, "recommendation", proposal)

    assert proposal == RecommendationProposal(
        decision="refer", rationale="placeholder", rule_ids=["R1"], fact_ids=[cited]
    )
    assert result.committed is True
    assert project(ledger.events).recommendation == proposal


def _sent_view(request: LLMRequest) -> dict[str, object]:
    """The JSON the user message carries after its one-line heading."""
    return json.loads(request.messages[0].content.split("\n", 1)[1])


def test_recommendation_agent_request_carries_the_prompt_the_tier_and_the_view_only(
    rulebook: Rulebook,
) -> None:
    view = _view(_case_with_free_text(rulebook), rulebook)
    llm = _fake(_reply("refer"))

    recommendation_agent(view, llm=llm)

    [request] = llm.requests
    [message] = request.messages
    sent = _sent_view(request)
    assert request.step == "recommendation"
    assert request.tier == tier_for("recommendation")
    assert request.system == load_prompt("recommendation")
    assert request.output_model is RecommendationProposal
    assert request.tools == []
    assert message.role == "user"
    assert sent == view.model_dump(mode="json")
    assert (sent["score"], sent["band"]) == (0.05, "approve")
    assert [rule["rule_id"] for rule in sent["fired_rules"]] == ["R1"]
    assert {fact["field"] for fact in sent["facts"]} == {
        "has_sprinklers",
        "has_alarm",
        "prior_claims_count",
    }
    assert FREE_TEXT not in message.content
    assert "Test Co" not in message.content


def test_recommendation_agent_with_feedback_sends_every_rejection_reason(
    rulebook: Rulebook,
) -> None:
    view = _view(_case(rulebook, "R1"), rulebook)
    reasons = ["cited rule R4 did not fire", "cited fact f-999 does not exist"]
    llm = _fake(_reply("refer"))

    recommendation_agent(view, llm=llm, feedback=reasons)

    [request] = llm.requests
    [message] = request.messages
    assert reasons[0] in message.content
    assert reasons[1] in message.content
    assert view.model_dump_json(indent=2) in message.content


CONTRACT_NAMES = sorted(
    {
        *RecommendationView.model_fields,
        *FiredRuleView.model_fields,
        *RecommendationProposal.model_fields,
        *get_args(Decision),
        "knockout",
    }
)


@pytest.mark.parametrize("name", CONTRACT_NAMES)
def test_recommendation_prompt_names_every_input_field_output_field_and_decision(
    name: str,
) -> None:
    prompt = load_prompt("recommendation")

    assert f"`{name}`" in prompt
