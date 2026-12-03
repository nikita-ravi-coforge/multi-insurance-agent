"""What each agent is allowed to read. A view holds the declared fields and nothing else.

Only the intake view carries the raw application. Every later view is built from facts,
so applicant free text and the business name never reach another agent.
"""

from collections.abc import Callable, Iterable
from typing import Any

from casefile.facts import INTAKE_FIELDS, Fact, FactStatus, canonical_field, form_keys
from casefile.ledger import CaseRecord
from casefile.rulebook import Rulebook, risk_fields
from casefile.schemas import (
    EnrichmentView,
    FactorView,
    FactView,
    FieldSpec,
    IntakeView,
    RecommendationView,
    RiskScoringView,
)

_ADDRESS_AND_TYPE = (
    "address.street",
    "address.city",
    "address.state",
    "address.zip",
    "business_type",
)
_ATTENTION = (FactStatus.CONFLICTING, FactStatus.MISSING)
_CASE_ID_KEY = "application_id"  # names the case; no model is shown it


def _fact_views(facts: Iterable[Fact]) -> list[FactView]:
    return [FactView(**fact.model_dump(exclude={"written_by", "supersedes"})) for fact in facts]


def _only(record: CaseRecord, fields: Iterable[str]) -> list[FactView]:
    allowed = set(fields)
    return _fact_views(fact for fact in record.current.values() if fact.field in allowed)


def intake_view(record: CaseRecord, rulebook: Rulebook) -> IntakeView:
    required = {canonical_field(name) for name in rulebook.required_fields}
    fields = [
        FieldSpec(name=name, kind=kind, required=name in required, also_called=form_keys(name))
        for name, kind in INTAKE_FIELDS.items()
    ]
    business_types = rulebook.allowed_business_types + rulebook.excluded_business_types
    application = {k: v for k, v in record.application.items() if k != _CASE_ID_KEY}
    return IntakeView(application=application, fields=fields, business_types=business_types)


def enrichment_view(record: CaseRecord, rulebook: Rulebook) -> EnrichmentView:
    material = list(rulebook.material_fields)
    return EnrichmentView(
        facts=_only(record, [*_ADDRESS_AND_TYPE, *material]), material_fields=material
    )


def _building_age(record: CaseRecord) -> int | None:
    fact = record.current.get("year_built")
    known = fact is not None and isinstance(fact.value, int) and not isinstance(fact.value, bool)
    return record.as_of.year - fact.value if known else None


def risk_scoring_view(record: CaseRecord, rulebook: Rulebook) -> RiskScoringView:
    catalog = [
        FactorView(
            factor_id=factor.id,
            description=factor.description,
            min_weight=factor.min,
            max_weight=factor.max,
            per_occurrence=factor.per_occurrence,
        )
        for factor in rulebook.scoring.factors
    ]
    return RiskScoringView(
        facts=_only(record, risk_fields(rulebook)),
        factor_catalog=catalog,
        building_age_years=_building_age(record),
    )


def recommendation_view(record: CaseRecord, rulebook: Rulebook) -> RecommendationView:
    """Facts shown: those a chosen factor cites, and any that are conflicting or missing."""
    cited = {fact_id for factor in record.factors for fact_id in factor.fact_ids}
    facts = [
        fact
        for fact in record.current.values()
        if fact.fact_id in cited or fact.status in _ATTENTION
    ]
    return RecommendationView(
        score=record.score,
        band=record.band,
        fired_rules=record.fired_rules,
        factors=record.factors,
        facts=_fact_views(f for f in facts if f.field != "business_name"),
        injection_flagged=record.injection_flagged,
    )


_BUILDERS: dict[str, Callable[[CaseRecord, Rulebook], Any]] = {
    "intake": intake_view,
    "enrichment": enrichment_view,
    "risk_scoring": risk_scoring_view,
    "recommendation": recommendation_view,
}


def build_view(step: str, record: CaseRecord, rulebook: Rulebook) -> Any:  # noqa: ANN401
    """The view for a step, built from the record as it stands when the step starts."""
    return _BUILDERS[step](record, rulebook)
