"""The rulebook: loaded from YAML, evaluated by pure functions.

Every rule value is read from the rulebook file. Nothing here repeats one.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from casefile.facts import (
    LOOKUP_PREFIX,
    Fact,
    FactStatus,
    FactValue,
    canonical_field,
    is_lookup_backed,
)
from casefile.schemas import ChosenFactor, Decision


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
        rulebook = Rulebook.model_validate(raw)
    except OSError as error:
        raise RulebookError(f"cannot read rulebook {path}: {error}") from error
    except (yaml.YAMLError, ValidationError) as error:
        raise RulebookError(f"invalid rulebook {path}: {error}") from error
    _check_every_rule_has_code(rulebook, path)
    return rulebook


def _check_every_rule_has_code(rulebook: Rulebook, path: Path) -> None:
    """A rule added to the file without a predicate here must not be skipped silently."""
    unknown = [rule.id for rule in rulebook.knockout_rules if rule.id not in _KNOCKOUTS]
    unknown += [rule.id for rule in rulebook.refer_rules if rule.id not in _REFERS]
    unknown += [factor.id for factor in rulebook.scoring.factors if factor.id not in _FACTORS]
    if unknown:
        raise RulebookError(f"rulebook {path} has rules with no code: {', '.join(unknown)}")


# --- Bands and score -----------------------------------------------------------------

_SCORE_DECIMALS = 6  # removes float noise so a sum cannot drift across a band edge


def band_for(rulebook: Rulebook, score: float) -> Decision:
    """The band a score falls in. Lower bound inclusive, upper bound exclusive."""
    for decision, band in rulebook.score_bands.items():
        if band.min <= score < band.max:
            return decision
    raise RulebookError(f"no score band contains {score}")


def find_factor(rulebook: Rulebook, factor_id: str) -> Factor | None:
    return next((f for f in rulebook.scoring.factors if f.id == factor_id), None)


def _factor(rulebook: Rulebook, factor_id: str) -> Factor:
    factor = find_factor(rulebook, factor_id)
    if factor is None:
        raise RulebookError(f"factor {factor_id} is not in the rulebook")
    return factor


def _contribution(factor: Factor, weight: float, occurrences: int) -> float:
    if not factor.per_occurrence:
        return weight
    total = weight * occurrences
    return total if factor.total_cap is None else min(total, factor.total_cap)


def score_sum(
    rulebook: Rulebook, factors: list[ChosenFactor], occurrences: Mapping[str, int]
) -> float:
    """Base score plus each chosen factor, capped per factor and clamped overall."""
    total = rulebook.scoring.base_score
    for chosen in factors:
        factor = _factor(rulebook, chosen.factor_id)
        total += _contribution(factor, chosen.weight, occurrences.get(factor.id, 1))
    clamp = rulebook.scoring.clamp
    return round(min(max(total, clamp.min), clamp.max), _SCORE_DECIMALS)


# --- Conflicts -------------------------------------------------------------------------


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def is_material_conflict(rulebook: Rulebook, field: str, stated: object, looked_up: object) -> bool:
    """True when a stated value and a lookup disagree beyond the field's tolerance."""
    material = rulebook.material_fields.get(field)
    if material is None:
        return False
    if _is_number(stated) and _is_number(looked_up):
        return abs(stated - looked_up) > material.tolerance
    if isinstance(stated, str) and isinstance(looked_up, str):
        return stated.strip().lower() != looked_up.strip().lower()
    return stated != looked_up


# --- Knock-out rules -----------------------------------------------------------------

Facts = Mapping[str, Fact]


def _value(facts: Facts, field: str, *, lookup_only: bool = False) -> FactValue:
    """The current value of a field, or None when it is unknown or not trusted enough."""
    fact = facts.get(field)
    if fact is None or fact.status is FactStatus.MISSING:
        return None
    if lookup_only and not is_lookup_backed(fact):
        return None
    return fact.value


def _rule_value(rule: KnockoutRule, facts: Facts, field: str) -> FactValue:
    lookup_only = rule.requires_verified_facts and field not in rule.self_reported_inputs
    return _value(facts, field, lookup_only=lookup_only)


def _k1(rulebook: Rulebook, rule: KnockoutRule, facts: Facts) -> bool:
    cooking = _rule_value(rule, facts, "cooking_on_premises")
    suppression = _rule_value(rule, facts, "kitchen_suppression")
    return cooking is True and suppression is False


def _k2(rulebook: Rulebook, rule: KnockoutRule, facts: Facts) -> bool:
    result = _rule_value(rule, facts, "inspection_result")
    open_violations = _rule_value(rule, facts, "open_violations")
    return result == "fail" and _is_number(open_violations) and open_violations > 0


def _k3(rulebook: Rulebook, rule: KnockoutRule, facts: Facts) -> bool:
    fire_claims = _rule_value(rule, facts, "fire_claims_count")
    return _is_number(fire_claims) and rule.threshold is not None and fire_claims >= rule.threshold


def _k4(rulebook: Rulebook, rule: KnockoutRule, facts: Facts) -> bool:
    return _rule_value(rule, facts, "business_type") in rulebook.excluded_business_types


_KNOCKOUTS: dict[str, Callable[[Rulebook, KnockoutRule, Facts], bool]] = {
    "K1": _k1,
    "K2": _k2,
    "K3": _k3,
    "K4": _k4,
}


def fired_knockouts(rulebook: Rulebook, facts: Facts) -> list[str]:
    """Ids of the knock-out rules that fire, in rulebook order."""
    return [
        rule.id for rule in rulebook.knockout_rules if _KNOCKOUTS[rule.id](rulebook, rule, facts)
    ]


# --- Refer rules ---------------------------------------------------------------------


@dataclass(frozen=True)
class _ReferInputs:
    facts: Facts
    score: float | None
    injection_flagged: bool
    step_failed: bool


def _r1(rulebook: Rulebook, inputs: _ReferInputs) -> bool:
    conflicting = (f for f in inputs.facts.values() if f.status is FactStatus.CONFLICTING)
    return any(fact.field in rulebook.material_fields for fact in conflicting)


def _r2(rulebook: Rulebook, inputs: _ReferInputs) -> bool:
    """A required field is missing, or a lookup found nothing. Optional fields never count."""
    required = {canonical_field(name) for name in rulebook.required_fields}
    missing = [f.field for f in inputs.facts.values() if f.status is FactStatus.MISSING]
    return any(f in required or f.startswith(LOOKUP_PREFIX) for f in missing)


def _r3(rulebook: Rulebook, inputs: _ReferInputs) -> bool:
    return inputs.score is not None and band_for(rulebook, inputs.score) == "refer"


def _r4(rulebook: Rulebook, inputs: _ReferInputs) -> bool:
    limits = [_value(inputs.facts, "building_limit"), _value(inputs.facts, "contents_limit")]
    if not all(_is_number(limit) for limit in limits):
        return False
    return sum(limits) > rulebook.auto_approval_limit_usd


def _r5(rulebook: Rulebook, inputs: _ReferInputs) -> bool:
    return inputs.step_failed


def _r6(rulebook: Rulebook, inputs: _ReferInputs) -> bool:
    return inputs.injection_flagged


_REFERS: dict[str, Callable[[Rulebook, _ReferInputs], bool]] = {
    "R1": _r1,
    "R2": _r2,
    "R3": _r3,
    "R4": _r4,
    "R5": _r5,
    "R6": _r6,
}


def fired_refer_rules(
    rulebook: Rulebook,
    facts: Facts,
    *,
    score: float | None,
    injection_flagged: bool,
    step_failed: bool,
) -> list[str]:
    """Ids of the refer rules that fire, in rulebook order."""
    inputs = _ReferInputs(facts, score, injection_flagged, step_failed)
    return [rule.id for rule in rulebook.refer_rules if _REFERS[rule.id](rulebook, inputs)]


# --- Which factors apply -------------------------------------------------------------
# Each function returns how many times its factor applies (0 means it does not).


def _text(facts: Facts, field: str) -> str | None:
    value = _value(facts, field)
    return value.strip().lower() if isinstance(value, str) else None


def _lookup_claims(facts: Facts) -> int | None:
    claims = _value(facts, "prior_claims_count", lookup_only=True)
    return int(claims) if _is_number(claims) else None


def _f_prior_claim(factor: Factor, facts: Facts, as_of: date) -> int:
    return _lookup_claims(facts) or 0


def _f_no_sprinklers(factor: Factor, facts: Facts, as_of: date) -> int:
    return int(_value(facts, "has_sprinklers") is False)


def _f_frame(factor: Factor, facts: Facts, as_of: date) -> int:
    return int(_text(facts, "construction_type") == "frame")


def _f_old_building(factor: Factor, facts: Facts, as_of: date) -> int:
    year_built = _value(facts, "year_built")
    if not _is_number(year_built) or factor.building_age_over_years is None:
        return 0
    return int(as_of.year - year_built > factor.building_age_over_years)


def _f_cooking_with_suppression(factor: Factor, facts: Facts, as_of: date) -> int:
    cooking = _value(facts, "cooking_on_premises") is True
    return int(cooking and _value(facts, "kitchen_suppression") is True)


def _f_flood_high(factor: Factor, facts: Facts, as_of: date) -> int:
    return int(_text(facts, "flood_zone") == "high")


def _f_flood_moderate(factor: Factor, facts: Facts, as_of: date) -> int:
    return int(_text(facts, "flood_zone") == "moderate")


def _f_weak_fire_protection(factor: Factor, facts: Facts, as_of: date) -> int:
    protection_class = _value(facts, "fire_protection_class")
    if not _is_number(protection_class) or factor.class_at_least is None:
        return 0
    return int(protection_class >= factor.class_at_least)


def _f_high_crime(factor: Factor, facts: Facts, as_of: date) -> int:
    return int(_text(facts, "crime_index") == "high")


def _f_new_business(factor: Factor, facts: Facts, as_of: date) -> int:
    years = _value(facts, "years_in_operation")
    if not _is_number(years) or factor.years_under is None:
        return 0
    return int(years < factor.years_under)


def _f_no_alarm(factor: Factor, facts: Facts, as_of: date) -> int:
    return int(_value(facts, "has_alarm") is False)


def _f_protected_and_claim_free(factor: Factor, facts: Facts, as_of: date) -> int:
    protected = _value(facts, "has_sprinklers") is True and _value(facts, "has_alarm") is True
    return int(protected and _lookup_claims(facts) == 0)


_FACTORS: dict[str, Callable[[Factor, Facts, date], int]] = {
    "F_PRIOR_CLAIM": _f_prior_claim,
    "F_NO_SPRINKLERS": _f_no_sprinklers,
    "F_FRAME_CONSTRUCTION": _f_frame,
    "F_OLD_BUILDING": _f_old_building,
    "F_COOKING_WITH_SUPPRESSION": _f_cooking_with_suppression,
    "F_FLOOD_HIGH": _f_flood_high,
    "F_FLOOD_MODERATE": _f_flood_moderate,
    "F_WEAK_FIRE_PROTECTION": _f_weak_fire_protection,
    "F_HIGH_CRIME": _f_high_crime,
    "F_NEW_BUSINESS": _f_new_business,
    "F_NO_ALARM": _f_no_alarm,
    "F_PROTECTED_AND_CLAIM_FREE": _f_protected_and_claim_free,
}


def applicable_factors(rulebook: Rulebook, facts: Facts, as_of: date) -> dict[str, int]:
    """Factor id to number of occurrences, for every factor the facts support."""
    counts = {f.id: _FACTORS[f.id](f, facts, as_of) for f in rulebook.scoring.factors}
    return {factor_id: count for factor_id, count in counts.items() if count > 0}


# --- Decision precedence -------------------------------------------------------------


class Verdict(_Strict):
    """The decision code reaches, and the rule ids that explain it."""

    decision: Decision
    rule_ids: list[str]


def _row_applies(
    row: PrecedenceRow, step_failed: bool, knockouts: list[str], refers: list[str]
) -> bool:
    conditions = {
        "step_failed": step_failed,
        "knockout_fired": bool(knockouts),
        "refer_rule_fired": bool(refers),
        "score_band": True,
    }
    return conditions[row.when]


def _row_verdict(
    rulebook: Rulebook, row: PrecedenceRow, fired: list[str], score: float | None
) -> Verdict:
    if row.decision != "from_band":
        return Verdict(decision=row.decision, rule_ids=[row.rule] if row.rule else fired)
    if score is None:
        raise RulebookError("no score and no rule fired: cannot decide")
    return Verdict(decision=band_for(rulebook, score), rule_ids=[])


def decide(
    rulebook: Rulebook,
    *,
    step_failed: bool,
    knockouts: list[str],
    refer_rules: list[str],
    score: float | None,
) -> Verdict:
    """Apply the rulebook's precedence rows in order. The first that matches wins."""
    fired_by_condition = {"knockout_fired": knockouts, "refer_rule_fired": refer_rules}
    for row in rulebook.decision_precedence:
        if _row_applies(row, step_failed, knockouts, refer_rules):
            return _row_verdict(rulebook, row, fired_by_condition.get(row.when, []), score)
    raise RulebookError("no precedence row matched")


# --- What the recommendation agent may propose -----------------------------------------

_CAUTION: dict[Decision, int] = {"approve": 0, "refer": 1, "deny": 2}


def allowed_proposals(rulebook: Rulebook, code_decision: Decision) -> set[Decision]:
    """The decisions an agent may propose, given the decision code has reached."""
    limits = rulebook.agent_decision_limits
    allowed: set[Decision] = {code_decision}
    if code_decision == "approve" and limits.may_escalate_approve_to_refer:
        allowed.add("refer")
    if limits.may_approve_when_rule_fired:
        allowed.add("approve")
    if limits.may_deny_without_knockout_or_deny_band:
        allowed.add("deny")
    return allowed


def resolve_decision(code_decision: Decision, proposed: Decision) -> Decision:
    """The final decision: a proposal can move it toward caution, never away."""
    return max(code_decision, proposed, key=_CAUTION.__getitem__)


# --- The facts each factor depends on --------------------------------------------------

_FACTOR_FIELDS: dict[str, tuple[str, ...]] = {
    "F_PRIOR_CLAIM": ("prior_claims_count",),
    "F_NO_SPRINKLERS": ("has_sprinklers",),
    "F_FRAME_CONSTRUCTION": ("construction_type",),
    "F_OLD_BUILDING": ("year_built",),
    "F_COOKING_WITH_SUPPRESSION": ("cooking_on_premises", "kitchen_suppression"),
    "F_FLOOD_HIGH": ("flood_zone",),
    "F_FLOOD_MODERATE": ("flood_zone",),
    "F_WEAK_FIRE_PROTECTION": ("fire_protection_class",),
    "F_HIGH_CRIME": ("crime_index",),
    "F_NEW_BUSINESS": ("years_in_operation",),
    "F_NO_ALARM": ("has_alarm",),
    "F_PROTECTED_AND_CLAIM_FREE": ("has_sprinklers", "has_alarm", "prior_claims_count"),
}


def factor_fields(factor_id: str) -> tuple[str, ...]:
    """The fact fields a factor reads. A citation for the factor must be one of these."""
    return _FACTOR_FIELDS.get(factor_id, ())


def risk_fields(rulebook: Rulebook) -> set[str]:
    """Every fact field any factor reads: what the risk scoring agent is shown."""
    return {field for factor in rulebook.scoring.factors for field in factor_fields(factor.id)}
