"""Contracts shared by the agents, the gatekeeper and the pipeline.

Proposals are what an agent returns. Views are what an agent is allowed to read.
Every model is closed (`extra="forbid"`) and immutable.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue

from casefile.facts import FactStatus, FactValue, Kind

Decision = Literal["approve", "deny", "refer"]
StepName = Literal["intake", "enrichment", "risk_scoring", "recommendation"]
LookupTool = Literal["property_record", "claims_history", "location_hazard"]

# Fixed by the assignment.
AGENT_NAMES: dict[str, str] = {
    "intake": "intake_agent",
    "enrichment": "enrichment_agent",
    "risk_scoring": "risk_scoring_agent",
    "recommendation": "recommendation_agent",
}

# Enrichment may call lookup tools at most this many times per case.
MAX_LOOKUP_CALLS = 4


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- Proposals -------------------------------------------------------------------


class ProposedFact(Strict):
    """A fact an agent asks to record. Only code may stamp a fact `verified`."""

    field: str
    value: FactValue
    status: Literal["self_reported", "missing"]


class IntakeProposal(Strict):
    """A field the application lacks is a fact with status `missing`; there is no
    separate list that could disagree with the facts."""

    facts: list[ProposedFact]
    injection_flagged: bool


class LookupResult(Strict):
    """One lookup tool call and what it returned, in canonical fact fields."""

    tool: LookupTool
    arguments: dict[str, str]
    found: bool
    values: dict[str, FactValue]


class EnrichmentFindings(Strict):
    """The model's closing answer in the enrichment tool loop."""

    conflicting_fields: list[str]


class EnrichmentProposal(Strict):
    lookups: list[LookupResult]
    conflicting_fields: list[str]


class ChosenFactor(Strict):
    factor_id: str
    weight: float
    fact_ids: list[str]


class RiskScoringProposal(Strict):
    factors: list[ChosenFactor]


class RecommendationProposal(Strict):
    decision: Decision
    rationale: str
    rule_ids: list[str]
    fact_ids: list[str]


Proposal = IntakeProposal | EnrichmentProposal | RiskScoringProposal | RecommendationProposal


# --- Views -----------------------------------------------------------------------


class FactView(Strict):
    fact_id: str
    field: str
    value: FactValue
    status: FactStatus
    source: str


class FieldSpec(Strict):
    """One fact field intake must account for."""

    name: str
    kind: Kind
    required: bool
    # Keys the application form uses for this field when they differ from `name`.
    also_called: list[str]


class IntakeView(Strict):
    """The only view that carries the raw application and its free text."""

    application: dict[str, JsonValue]
    fields: list[FieldSpec]
    business_types: list[str]


class EnrichmentView(Strict):
    facts: list[FactView]
    material_fields: list[str]


class FactorView(Strict):
    factor_id: str
    description: str
    min_weight: float
    max_weight: float
    per_occurrence: bool


class RiskScoringView(Strict):
    facts: list[FactView]
    factor_catalog: list[FactorView]
    building_age_years: int | None  # computed in code from year_built and the as-of date


class FiredRuleView(Strict):
    rule_id: str
    description: str
    kind: Literal["knockout", "refer"]


class RecommendationView(Strict):
    score: float | None
    band: Decision | None
    fired_rules: list[FiredRuleView]
    factors: list[ChosenFactor]
    facts: list[FactView]
    injection_flagged: bool
