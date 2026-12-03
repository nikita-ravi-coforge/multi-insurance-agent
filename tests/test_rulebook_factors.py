from datetime import date

import pytest

from casefile.facts import Fact
from casefile.rulebook import Rulebook, applicable_factors
from tests.builders import a_fact, facts_by_field, self_reported, verified

AS_OF = date(2026, 12, 3)
PROTECTED = verified(has_sprinklers=True, prior_claims_count=0) | self_reported(has_alarm=True)


def test_applicable_factors_no_facts_applies_nothing(rulebook: Rulebook) -> None:
    assert applicable_factors(rulebook, {}, AS_OF) == {}


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        (verified(has_sprinklers=False), {"F_NO_SPRINKLERS": 1}),
        (verified(construction_type="frame"), {"F_FRAME_CONSTRUCTION": 1}),
        (self_reported(construction_type="Frame"), {"F_FRAME_CONSTRUCTION": 1}),
        (verified(construction_type="masonry"), {}),
        (verified(flood_zone="high"), {"F_FLOOD_HIGH": 1}),
        (verified(flood_zone="moderate"), {"F_FLOOD_MODERATE": 1}),
        (verified(flood_zone="low"), {}),
        (verified(crime_index="high"), {"F_HIGH_CRIME": 1}),
        (verified(crime_index="medium"), {}),
        (self_reported(has_alarm=False), {"F_NO_ALARM": 1}),
        (
            self_reported(cooking_on_premises=True) | verified(kitchen_suppression=True),
            {"F_COOKING_WITH_SUPPRESSION": 1},
        ),
        (self_reported(cooking_on_premises=True) | verified(kitchen_suppression=False), {}),
    ],
    ids=[
        "no_sprinklers",
        "frame",
        "frame_any_casing",
        "masonry",
        "flood_high",
        "flood_moderate",
        "flood_low",
        "crime_high",
        "crime_medium",
        "no_alarm",
        "cooking_with_suppression",
        "cooking_without_suppression",
    ],
)
def test_applicable_factors_by_fact_value(
    rulebook: Rulebook, facts: dict[str, Fact], expected: dict[str, int]
) -> None:
    assert applicable_factors(rulebook, facts, AS_OF) == expected


@pytest.mark.parametrize(
    ("year_built", "expected"),
    [(1976, {}), (1975, {"F_OLD_BUILDING": 1})],
    ids=["exactly_50_years_old", "51_years_old"],
)
def test_applicable_factors_old_building_only_above_age_threshold(
    rulebook: Rulebook, year_built: int, expected: dict[str, int]
) -> None:
    assert applicable_factors(rulebook, verified(year_built=year_built), AS_OF) == expected


@pytest.mark.parametrize(
    ("years", "expected"),
    [(1, {"F_NEW_BUSINESS": 1}), (2, {}), (0, {"F_NEW_BUSINESS": 1})],
    ids=["one_year", "exactly_two_years", "brand_new"],
)
def test_applicable_factors_new_business_only_under_year_threshold(
    rulebook: Rulebook, years: int, expected: dict[str, int]
) -> None:
    facts = self_reported(years_in_operation=years)

    assert applicable_factors(rulebook, facts, AS_OF) == expected


@pytest.mark.parametrize(
    ("protection_class", "expected"),
    [(7, {}), (8, {"F_WEAK_FIRE_PROTECTION": 1}), (10, {"F_WEAK_FIRE_PROTECTION": 1})],
    ids=["class_7", "class_8", "class_10"],
)
def test_applicable_factors_weak_fire_protection_from_class_threshold(
    rulebook: Rulebook, protection_class: int, expected: dict[str, int]
) -> None:
    facts = verified(fire_protection_class=protection_class)

    assert applicable_factors(rulebook, facts, AS_OF) == expected


@pytest.mark.parametrize(
    ("fact", "expected"),
    [
        (a_fact("prior_claims_count", 2, "verified"), {"F_PRIOR_CLAIM": 2}),
        (a_fact("prior_claims_count", 1, "conflicting"), {"F_PRIOR_CLAIM": 1}),
        (a_fact("prior_claims_count", 1, "self_reported"), {}),
        (a_fact("prior_claims_count", 0, "verified"), {}),
    ],
    ids=["two_verified", "lookup_found_one_applicant_said_none", "only_stated", "none"],
)
def test_applicable_factors_prior_claims_count_only_lookup_backed_claims(
    rulebook: Rulebook, fact: Fact, expected: dict[str, int]
) -> None:
    assert applicable_factors(rulebook, facts_by_field(fact), AS_OF) == expected


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        (PROTECTED, {"F_PROTECTED_AND_CLAIM_FREE": 1}),
        (PROTECTED | self_reported(prior_claims_count=0), {}),
        (PROTECTED | self_reported(has_alarm=False), {"F_NO_ALARM": 1}),
        (PROTECTED | verified(has_sprinklers=False), {"F_NO_SPRINKLERS": 1}),
        (PROTECTED | verified(prior_claims_count=1), {"F_PRIOR_CLAIM": 1}),
    ],
    ids=["all_three", "claim_free_not_verified", "no_alarm", "no_sprinklers", "one_claim"],
)
def test_applicable_factors_protected_needs_sprinklers_alarm_and_verified_no_claims(
    rulebook: Rulebook, facts: dict[str, Fact], expected: dict[str, int]
) -> None:
    assert applicable_factors(rulebook, facts, AS_OF) == expected
