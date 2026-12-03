"""The rulebook: loaded from YAML, evaluated by pure functions.

Every rule value is read from the rulebook file. Nothing here repeats one.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from casefile.schemas import Decision


class RulebookError(Exception):
    """The rulebook file is missing, malformed or inconsistent."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Range(_Strict):
    min: float
    max: float


class MaterialField(_Strict):
    tolerance: int


class KnockoutRule(_Strict):
    id: str
    description: str
    requires_verified_facts: bool
    threshold: int | None = None
    verified_inputs: list[str] = []
    self_reported_inputs: list[str] = []


class ReferRule(_Strict):
    id: str
    description: str


class Factor(_Strict):
    id: str
    description: str
    min: float
    max: float
    per_occurrence: bool = False
    total_cap: float | None = None
    building_age_over_years: int | None = None
    class_at_least: int | None = None
    years_under: int | None = None


class Scoring(_Strict):
    base_score: float
    clamp: Range
    factors: list[Factor]


class PrecedenceRow(_Strict):
    when: Literal["step_failed", "knockout_fired", "refer_rule_fired", "score_band"]
    decision: Literal["approve", "deny", "refer", "from_band"]
    rule: str | None = None


class AgentDecisionLimits(_Strict):
    may_escalate_approve_to_refer: bool
    may_approve_when_rule_fired: bool
    may_deny_without_knockout_or_deny_band: bool


class Rulebook(_Strict):
    rulebook_version: str
    product: str
    required_fields: list[str]
    allowed_business_types: list[str]
    excluded_business_types: list[str]
    material_fields: dict[str, MaterialField]
    prohibited_attributes: list[str]
    claims_lookback_years: int
    auto_approval_limit_usd: int
    knockout_rules: list[KnockoutRule]
    refer_rules: list[ReferRule]
    score_bands: dict[Decision, Range]
    scoring: Scoring
    decision_precedence: list[PrecedenceRow]
    agent_decision_limits: AgentDecisionLimits


def load_rulebook(path: Path) -> Rulebook:
    try:
        raw = yaml.safe_load(path.read_text())
        return Rulebook.model_validate(raw)
    except OSError as error:
        raise RulebookError(f"cannot read rulebook {path}: {error}") from error
    except (yaml.YAMLError, ValidationError) as error:
        raise RulebookError(f"invalid rulebook {path}: {error}") from error
