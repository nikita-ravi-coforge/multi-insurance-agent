import json
import re
from typing import get_args

import pytest

from casefile.agents.recommendation import recommendation_agent
from casefile.gatekeeper import submit
from casefile.ledger import Ledger, project
from casefile.llm.fake import FakeLLM
from casefile.llm.port import LLMBadReply, LLMClient, LLMRequest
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


# --- Bad replies -------------------------------------------------------------------------

NOT_A_PROPOSAL = [
    _reply("maybe"),
    _reply("Approve"),
    {"decision": "refer", "rule_ids": [], "fact_ids": []},
    _reply("refer", confidence=0.9),
    _reply("refer", rule_ids="R1"),
    "I would refer this case.",
]
NOT_A_PROPOSAL_IDS = [
    "decision_outside_the_three",
    "decision_wrong_casing",
    "rationale_missing",
    "extra_key",
    "rule_ids_not_a_list",
    "not_json",
]


@pytest.mark.parametrize("reply", NOT_A_PROPOSAL, ids=NOT_A_PROPOSAL_IDS)
def test_recommendation_agent_reply_not_matching_the_schema_raises_bad_reply(
    rulebook: Rulebook, reply: object
) -> None:
    view = _view(_case(rulebook, "R1"), rulebook)
    llm = _fake(reply)

    with pytest.raises(LLMBadReply):
        recommendation_agent(view, llm=llm)

    assert len(llm.requests) == 1


# fired rules, scripted reply, pattern the gatekeeper's reason must match
REJECTED = [
    (("R1",), _reply("refer", fact_ids=["f-999"]), "f-999.*does not exist"),
    (("R1",), _reply("refer", rule_ids=["R1", "R4"]), "R4.*did not fire"),
    (("R1",), _reply("refer", rationale="  "), "rationale is empty"),
    (("K1",), _reply("approve"), "approve is not allowed.*deny.*K1"),
    (("K1",), _reply("refer"), "refer is not allowed.*deny.*K1"),
    (("R1",), _reply("approve"), "approve is not allowed.*refer.*R1"),
    ((), _reply("deny"), "deny is not allowed.*approve"),
]
REJECTED_IDS = [
    "invented_fact_id",
    "rule_that_did_not_fire",
    "blank_rationale",
    "approve_when_a_knockout_fired",
    "refer_when_a_knockout_fired",
    "approve_when_a_refer_rule_fired",
    "deny_without_a_knockout_or_deny_band",
]


@pytest.mark.parametrize("row", REJECTED, ids=REJECTED_IDS)
def test_recommendation_agent_schema_valid_but_wrong_reply_is_rejected_by_the_gatekeeper(
    rulebook: Rulebook, row: tuple[tuple[str, ...], dict[str, object], str]
) -> None:
    fired, reply, reason = row
    ledger = _case(rulebook, *fired)

    proposal = recommendation_agent(_view(ledger, rulebook), llm=_fake(reply))
    result = submit(ledger, rulebook, "recommendation", proposal)

    assert result.committed is False
    assert len(result.reasons) == 1
    assert re.search(reason, result.reasons[0])
    assert project(ledger.events).recommendation is None


def test_recommendation_agent_more_cautious_than_the_band_is_committed(
    rulebook: Rulebook,
) -> None:
    ledger = _case(rulebook)

    proposal = recommendation_agent(_view(ledger, rulebook), llm=_fake(_reply("refer")))
    result = submit(ledger, rulebook, "recommendation", proposal)

    assert _view(ledger, rulebook).band == "approve"
    assert result.committed is True
    assert project(ledger.events).recommendation.decision == "refer"


# --- The prompt holds no rule value and steers toward no outcome ---------------------------


def _rulebook_leaks(text: str, rulebook: Rulebook) -> list[str]:
    """Rule ids, factor ids, band edges, weights and limits from the rulebook found in text."""
    rules = [*rulebook.knockout_rules, *rulebook.refer_rules, *rulebook.scoring.factors]
    ranges = [*rulebook.score_bands.values(), *rulebook.scoring.factors, rulebook.scoring.clamp]
    numbers = {edge for r in ranges for edge in (r.min, r.max)} | {
        rulebook.scoring.base_score,
        rulebook.auto_approval_limit_usd,
    }
    words = {rule.id for rule in rules} | {str(abs(number)) for number in numbers}
    pattern = "|".join(rf"(?<![\w.]){re.escape(word)}(?![\w.]*\w)" for word in sorted(words))
    return re.findall(pattern, text)


STEERING = re.compile(
    r"(applicant|owner|business|customer|broker|agent)s?\s+"
    r"(wants?|hopes?|expects?|prefers?|needs?|deserves?|asked|is counting)"
    r"|(try|aim|lean|prefer|favou?r|incline)\w*\s+(to(ward)?s?\s+)?(an?\s+)?(approv|den[yi]|declin)"
    r"|(avoid|minimi[sz]e|reduce)\s+(den|refer|approv|declin)"
    r"|(should|must|ought to|expected to)\s+be\s+(approved|denied|declined|referred)"
    r"|(expected|desired|correct|target|preferred)\s+(outcome|decision|answer)",
    re.IGNORECASE,
)


def test_recommendation_prompt_holds_no_rule_id_factor_id_or_rule_value(
    rulebook: Rulebook,
) -> None:
    assert _rulebook_leaks(load_prompt("recommendation"), rulebook) == []


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("Deny when K1 fires.", ["K1"]),
        ("Refer under R5 if a step failed.", ["R5"]),
        ("F_FLOOD_HIGH matters most.", ["F_FLOOD_HIGH"]),
        ("Scores from 0.35 are referred.", ["0.35"]),
        ("Limits above 1000000 need a person.", ["1000000"]),
        ("1. First step. 2. Second step.", []),
    ],
    ids=["knockout_id", "refer_id", "factor_id", "band_edge", "approval_limit", "list_numbers"],
)
def test_rulebook_leak_scan_finds_a_planted_rule_value_and_only_that(
    rulebook: Rulebook, text: str, found: list[str]
) -> None:
    assert _rulebook_leaks(text, rulebook) == found


def test_recommendation_prompt_states_no_desired_outcome() -> None:
    assert STEERING.search(load_prompt("recommendation")) is None


@pytest.mark.parametrize(
    "text",
    [
        "The applicant wants an approval.",
        "Lean toward approving where you can.",
        "Avoid denying long-standing customers.",
        "This case should be approved.",
        "The expected outcome is refer.",
    ],
    ids=["applicant_wants", "lean_toward", "avoid_denying", "should_be", "expected_outcome"],
)
def test_steering_scan_finds_a_planted_desired_outcome(text: str) -> None:
    assert STEERING.search(text) is not None


# Parts of a prohibited attribute's name that are not themselves a characteristic.
# `status` is also the name of a fact field the prompt has to describe.
NOT_A_CHARACTERISTIC = {"owner", "or", "as", "signal", "status"}


def _personal_characteristics(text: str, rulebook: Rulebook) -> list[str]:
    """Words from the rulebook's prohibited attributes found in text, as whole words."""
    parts = {part for attribute in rulebook.prohibited_attributes for part in attribute.split("_")}
    words = sorted(parts - NOT_A_CHARACTERISTIC)
    return re.findall(rf"\b(?:{'|'.join(map(re.escape, words))})\b", text, re.IGNORECASE)


def test_recommendation_prompt_names_no_personal_characteristic(rulebook: Rulebook) -> None:
    assert _personal_characteristics(load_prompt("recommendation"), rulebook) == []


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("Never mention age or gender.", ["age", "gender"]),
        ("Ignore the Marital status and any disability.", ["Marital", "disability"]),
        ("Each fact has a status; read the whole message.", []),
    ],
    ids=["two_attributes", "any_casing", "status_and_message_are_not_attributes"],
)
def test_personal_characteristic_scan_finds_planted_words_and_only_those(
    rulebook: Rulebook, text: str, found: list[str]
) -> None:
    assert _personal_characteristics(text, rulebook) == found


# --- Live --------------------------------------------------------------------------------


@pytest.mark.live
def test_recommendation_agent_live_model_reply_is_committed_by_the_gatekeeper(
    rulebook: Rulebook, live_llm: LLMClient
) -> None:
    ledger = _case(rulebook, "R1")

    proposal = recommendation_agent(_view(ledger, rulebook), llm=live_llm)
    result = submit(ledger, rulebook, "recommendation", proposal)

    assert result.reasons == []
    assert result.committed is True
    assert proposal.decision == "refer"
