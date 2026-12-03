"""Builders for test inputs. A test should show only the fields that matter to it."""

from datetime import date
from pathlib import Path
from typing import Any

from casefile.facts import Fact, FactStatus
from casefile.ledger import Ledger, open_case
from casefile.schemas import IntakeProposal, ProposedFact

REPO_ROOT = Path(__file__).resolve().parents[1]
RULEBOOK_PATH = REPO_ROOT / "config" / "underwriting_rules.yaml"


def a_fact(field: str, value: Any, status: str = "verified", **overrides: Any) -> Fact:  # noqa: ANN401
    defaults: dict[str, Any] = {
        "fact_id": f"f-{field}",
        "field": field,
        "value": value,
        "status": FactStatus(status),
        "source": "test",
        "written_by": "test",
        "supersedes": None,
    }
    return Fact(**(defaults | overrides))


def facts_by_field(*facts: Fact) -> dict[str, Fact]:
    return {fact.field: fact for fact in facts}


def verified(**values: Any) -> dict[str, Fact]:  # noqa: ANN401
    """Verified facts keyed by field, for example verified(flood_zone="high")."""
    return facts_by_field(*(a_fact(field, value) for field, value in values.items()))


def self_reported(**values: Any) -> dict[str, Fact]:  # noqa: ANN401
    return facts_by_field(*(a_fact(f, v, "self_reported") for f, v in values.items()))


AS_OF = date(2026, 12, 3)


def an_open_ledger(application: dict[str, Any] | None = None, path: Path | None = None) -> Ledger:
    """A ledger with its case_opened event already written."""
    ledger = Ledger("case-1", path)
    open_case(ledger, application or {"business_name": "Test Co"}, AS_OF, "test-version")
    return ledger


def commit(ledger: Ledger, step: str, facts: list[Fact] | None = None, **extra: Any) -> None:  # noqa: ANN401
    """Append a proposal_committed event directly, bypassing the gatekeeper."""
    data = {"step": step, "agent": f"{step}_agent", "proposal": {}, "facts": []}
    data["facts"] = [fact.model_dump(mode="json") for fact in facts or []]
    ledger.append("proposal_committed", data | extra)


CLEAN_INTAKE_VALUES: dict[str, Any] = {
    "business_name": "Test Co",
    "business_type": "retail",
    "years_in_operation": 6,
    "address.street": "1 Test Street",
    "address.city": "Testville",
    "address.state": "NJ",
    "address.zip": "00001",
    "year_built": 2003,
    "construction_type": "masonry",
    "has_sprinklers": True,
    "has_alarm": True,
    "cooking_on_premises": False,
    "kitchen_suppression": False,
    "building_limit": 180000,
    "contents_limit": 90000,
    "prior_claims_count": 0,
}


def an_intake_proposal(
    changes: dict[str, Any] | None = None, *, drop: tuple[str, ...] = (), flagged: bool = False
) -> IntakeProposal:
    """A complete, clean intake proposal. A value of None makes that field `missing`."""
    values = {k: v for k, v in (CLEAN_INTAKE_VALUES | (changes or {})).items() if k not in drop}
    facts = [
        ProposedFact(field=f, value=v, status="missing" if v is None else "self_reported")
        for f, v in values.items()
    ]
    return IntakeProposal(facts=facts, injection_flagged=flagged)
