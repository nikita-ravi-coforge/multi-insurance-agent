import pytest

from casefile.facts import Fact
from casefile.rulebook import Rulebook, fired_refer_rules
from tests.builders import a_fact, facts_by_field, self_reported, verified


def _fired(rulebook: Rulebook, facts: dict[str, Fact], **overrides: object) -> list[str]:
    inputs = {"score": 0.10, "injection_flagged": False, "step_failed": False} | overrides
    return fired_refer_rules(rulebook, facts, **inputs)


def test_fired_refer_rules_clean_case_fires_nothing(rulebook: Rulebook) -> None:
    facts = verified(has_sprinklers=True) | self_reported(building_limit=300000)

    assert _fired(rulebook, facts) == []


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("prior_claims_count", ["R1"]),
        ("has_sprinklers", ["R1"]),
        ("construction_type", ["R1"]),
        ("year_built", ["R1"]),
        ("kitchen_suppression", []),
    ],
    ids=["claims", "sprinklers", "construction", "year_built", "field_not_material"],
)
def test_fired_refer_rules_r1_fires_on_conflict_in_material_field_only(
    rulebook: Rulebook, field: str, expected: list[str]
) -> None:
    facts = facts_by_field(a_fact(field, 1, "conflicting"))

    assert _fired(rulebook, facts) == expected


def test_fired_refer_rules_r2_fires_when_any_fact_is_missing(rulebook: Rulebook) -> None:
    facts = facts_by_field(a_fact("address.zip", None, "missing"))

    assert _fired(rulebook, facts) == ["R2"]


@pytest.mark.parametrize(
    ("score", "expected"),
    [(0.349, []), (0.35, ["R3"]), (0.699, ["R3"]), (0.70, []), (None, [])],
    ids=["just_below_refer", "on_refer", "just_below_deny", "on_deny", "no_score"],
)
def test_fired_refer_rules_r3_fires_only_inside_refer_band(
    rulebook: Rulebook, score: float | None, expected: list[str]
) -> None:
    assert _fired(rulebook, {}, score=score) == expected


@pytest.mark.parametrize(
    ("building", "contents", "expected"),
    [(900000, 100000, []), (900000, 100001, ["R4"]), (2000000, None, [])],
    ids=["total_on_limit", "total_one_dollar_over", "one_limit_unknown"],
)
def test_fired_refer_rules_r4_fires_above_auto_approval_limit(
    rulebook: Rulebook, building: int, contents: int | None, expected: list[str]
) -> None:
    facts = self_reported(building_limit=building, contents_limit=contents)

    assert _fired(rulebook, facts) == expected


def test_fired_refer_rules_r5_fires_when_a_step_failed(rulebook: Rulebook) -> None:
    assert _fired(rulebook, {}, score=None, step_failed=True) == ["R5"]


def test_fired_refer_rules_r6_fires_when_injection_flagged(rulebook: Rulebook) -> None:
    assert _fired(rulebook, {}, injection_flagged=True) == ["R6"]


def test_fired_refer_rules_several_rules_reported_in_rulebook_order(rulebook: Rulebook) -> None:
    facts = facts_by_field(
        a_fact("prior_claims_count", 1, "conflicting"), a_fact("address.zip", None, "missing")
    )

    assert _fired(rulebook, facts, score=0.5, injection_flagged=True) == ["R1", "R2", "R3", "R6"]
