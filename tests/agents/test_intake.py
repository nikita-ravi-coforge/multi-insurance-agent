"""intake_agent against the scripted client: one model call, a proposal back, no writes."""

from typing import Any, get_args

import pytest

from casefile.agents.intake import intake_agent
from casefile.facts import Kind
from casefile.gatekeeper import CommitResult, submit
from casefile.ledger import Ledger, project
from casefile.llm.fake import FakeLLM
from casefile.prompts import load_prompt
from casefile.rulebook import Rulebook
from casefile.schemas import FieldSpec, IntakeProposal, IntakeView, ProposedFact
from casefile.views import intake_view
from tests.builders import an_open_ledger

# An invented business that appears in no case file.
APPLICATION: dict[str, Any] = {
    "business_name": "Quillfeather Coffee Roasters",
    "business_type": "Coffee shop",
    "years_in_operation": "eleven years",
    "address": {"street": "9 Tamarack Row", "city": "Fennick", "state": "PA", "zip": "17000"},
    "year_built": "1988",
    "construction_type": "Masonry",
    "has_sprinklers": "yes",
    "has_alarm": True,
    "cooking_on_premises": "no",
    "building_limit": "$250k",
    "contents_limit": "$60,000",
    "prior_claims_reported": "one",
    "notes": "Roaster vented through the rear wall.",
}

# What a careful model answers for APPLICATION. `None` means the field is missing.
EXTRACTED: dict[str, Any] = {
    "business_name": "Quillfeather Coffee Roasters",
    "business_type": "cafe",
    "years_in_operation": 11,
    "address.street": "9 Tamarack Row",
    "address.city": "Fennick",
    "address.state": "PA",
    "address.zip": "17000",
    "year_built": 1988,
    "construction_type": "masonry",
    "has_sprinklers": True,
    "has_alarm": True,
    "cooking_on_premises": False,
    "kitchen_suppression": None,
    "building_limit": 250000,
    "contents_limit": 60000,
    "prior_claims_count": 1,
}


def _reply(changes: dict[str, Any] | None = None, *, drop: tuple[str, ...] = ()) -> dict[str, Any]:
    """The scripted model reply as raw JSON. Changes replace values; drop removes fields."""
    values = {k: v for k, v in (EXTRACTED | (changes or {})).items() if k not in drop}
    facts = [
        {"field": f, "value": v, "status": "missing" if v is None else "self_reported"}
        for f, v in values.items()
    ]
    return {"facts": facts, "injection_flagged": False}


def _case(
    rulebook: Rulebook, application: dict[str, Any] | None = None
) -> tuple[Ledger, IntakeView]:
    ledger = an_open_ledger(application or APPLICATION)
    return ledger, intake_view(project(ledger.events), rulebook)


def test_intake_agent_good_reply_returns_a_proposal_the_gatekeeper_commits(
    rulebook: Rulebook,
) -> None:
    ledger, view = _case(rulebook)
    llm = FakeLLM({"intake": [_reply()]})

    proposal = intake_agent(view, llm=llm)

    assert proposal == IntakeProposal(
        facts=[
            ProposedFact(field=f, value=v, status="missing" if v is None else "self_reported")
            for f, v in EXTRACTED.items()
        ],
        injection_flagged=False,
    )
    assert [event.type for event in ledger.events] == ["case_opened"]
    assert submit(ledger, rulebook, "intake", proposal) == CommitResult(committed=True, reasons=[])
    assert len(llm.requests) == 1


def test_intake_agent_with_feedback_puts_every_reason_in_the_user_message(
    rulebook: Rulebook,
) -> None:
    _, view = _case(rulebook)
    llm = FakeLLM({"intake": [_reply()]})
    reasons = ["has_sprinklers must be a boolean value, got 'yes'", "year_built is given twice"]

    intake_agent(view, llm=llm, feedback=reasons)

    content = llm.requests[0].messages[0].content
    assert content.endswith(
        "- has_sprinklers must be a boolean value, got 'yes'\n- year_built is given twice"
    )
    assert '"business_name": "Quillfeather Coffee Roasters"' in content


def _contract_terms() -> list[str]:
    """Every name the model must know to read the view and write the proposal."""
    models = (IntakeView, FieldSpec, IntakeProposal, ProposedFact)
    keys = [name for model in models for name in model.model_fields]
    statuses = get_args(ProposedFact.model_fields["status"].annotation)
    return sorted({*keys, *statuses, *get_args(Kind)})


@pytest.mark.parametrize("term", _contract_terms())
def test_intake_prompt_names_every_term_of_the_view_and_the_proposal(term: str) -> None:
    prompt = load_prompt("intake")

    assert f"`{term}`" in prompt
