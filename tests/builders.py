"""Builders for test inputs. A test should show only the fields that matter to it."""

from datetime import date
from pathlib import Path
from typing import Any

from casefile.facts import Fact, FactStatus
from casefile.gatekeeper import submit
from casefile.ledger import Ledger, open_case, project
from casefile.rulebook import Rulebook, factor_fields
from casefile.schemas import (
    ChosenFactor,
    EnrichmentProposal,
    IntakeProposal,
    LookupResult,
    ProposedFact,
    RiskScoringProposal,
)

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


CLEAN_LOOKUPS: dict[str, dict[str, Any]] = {
    "property_record": {
        "year_built": 2003,
        "construction_type": "masonry",
        "has_sprinklers": True,
        "kitchen_suppression": False,
        "inspection_result": "pass",
        "open_violations": 0,
    },
    "claims_history": {"prior_claims_count": 0, "fire_claims_count": 0},
    "location_hazard": {"flood_zone": "low", "fire_protection_class": 3, "crime_index": "low"},
}


def a_lookup(
    tool: str, values: dict[str, Any] | None = None, *, found: bool = True
) -> LookupResult:
    """A lookup result. Given values replace the clean defaults for that tool."""
    merged = (CLEAN_LOOKUPS[tool] | (values or {})) if found else {}
    return LookupResult(tool=tool, arguments={"zip": "00001"}, found=found, values=merged)


def an_enrichment_proposal(
    changes: dict[str, dict[str, Any]] | None = None, *, skip: tuple[str, ...] = ()
) -> EnrichmentProposal:
    """All three lookups, clean, matching `an_intake_proposal`. Changes are per tool."""
    tools = [tool for tool in CLEAN_LOOKUPS if tool not in skip]
    lookups = [a_lookup(tool, (changes or {}).get(tool)) for tool in tools]
    return EnrichmentProposal(lookups=lookups, conflicting_fields=[])


def a_case_after_intake(rulebook: Rulebook, changes: dict[str, Any] | None = None) -> Ledger:
    ledger = an_open_ledger()
    result = submit(ledger, rulebook, "intake", an_intake_proposal(changes))
    assert result.committed, result.reasons
    return ledger


def a_case_after_enrichment(
    rulebook: Rulebook,
    intake: dict[str, Any] | None = None,
    lookups: dict[str, dict[str, Any]] | None = None,
) -> Ledger:
    ledger = a_case_after_intake(rulebook, intake)
    result = submit(ledger, rulebook, "enrichment", an_enrichment_proposal(lookups))
    assert result.committed, result.reasons
    return ledger


def chosen(ledger: Ledger, factor_id: str, weight: float) -> ChosenFactor:
    """A factor choice citing the current facts that factor depends on."""
    current = project(ledger.events).current
    fact_ids = [current[field].fact_id for field in factor_fields(factor_id) if field in current]
    return ChosenFactor(factor_id=factor_id, weight=weight, fact_ids=fact_ids)


def a_scored_case(
    rulebook: Rulebook,
    factors: dict[str, float],
    intake: dict[str, Any] | None = None,
    lookups: dict[str, dict[str, Any]] | None = None,
) -> Ledger:
    ledger = a_case_after_enrichment(rulebook, intake, lookups)
    proposal = RiskScoringProposal(factors=[chosen(ledger, f, w) for f, w in factors.items()])
    result = submit(ledger, rulebook, "risk_scoring", proposal)
    assert result.committed, result.reasons
    return ledger


def fire(ledger: Ledger, rulebook: Rulebook, rule_id: str) -> None:
    """Record a fired rule the way the pipeline will."""
    rules = {r.id: (r, "knockout") for r in rulebook.knockout_rules}
    rules |= {r.id: (r, "refer") for r in rulebook.refer_rules}
    rule, kind = rules[rule_id]
    ledger.append("rule_fired", {"rule_id": rule_id, "description": rule.description, "kind": kind})
