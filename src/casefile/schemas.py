"""Contracts shared by the agents, the gatekeeper and the pipeline.

Proposals are what an agent returns. Views are what an agent is allowed to read.
Every model is closed (`extra="forbid"`) and immutable.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue

from casefile.facts import FactStatus, FactValue

Decision = Literal["approve", "deny", "refer"]
StepName = Literal["intake", "enrichment", "risk_scoring", "recommendation"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- Proposals -------------------------------------------------------------------


class ProposedFact(Strict):
    """A fact an agent asks to record. Only code may stamp a fact `verified`."""

    field: str
    value: FactValue
    status: Literal["self_reported", "missing"]


class IntakeProposal(Strict):
    facts: list[ProposedFact]
    missing_fields: list[str]
    injection_flagged: bool


class LookupResult(Strict):
    """One lookup tool call and what it returned, in canonical fact fields."""

    tool: str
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


# --- Views -----------------------------------------------------------------------


class FactView(Strict):
    fact_id: str
    field: str
    value: FactValue
    status: FactStatus
    source: str


class IntakeView(Strict):
    """The only view that carries the raw application and its free text."""

    application: dict[str, JsonValue]
    required_fields: list[str]
    allowed_business_types: list[str]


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
