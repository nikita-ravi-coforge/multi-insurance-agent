from casefile.agents.recommendation import recommendation_agent
from casefile.gatekeeper import submit
from casefile.ledger import Ledger, project
from casefile.llm.fake import FakeLLM
from casefile.rulebook import Rulebook
from casefile.schemas import RecommendationProposal, RecommendationView
from casefile.views import recommendation_view
from tests.builders import a_scored_case, fire

PROTECTED = {"F_PROTECTED_AND_CLAIM_FREE": -0.05}


def _case(rulebook: Rulebook, *fired: str) -> Ledger:
    """A scored case with nothing against it, plus the given fired rules."""
    ledger = a_scored_case(rulebook, PROTECTED)
    for rule_id in fired:
        fire(ledger, rulebook, rule_id)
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
