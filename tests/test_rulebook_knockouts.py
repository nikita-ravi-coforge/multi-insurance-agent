from pathlib import Path

import pytest
import yaml

from casefile.facts import Fact
from casefile.rulebook import Rulebook, RulebookError, fired_knockouts, load_rulebook
from tests.builders import RULEBOOK_PATH, a_fact, facts_by_field, self_reported, verified


def _k1(cooking_status: str, suppression: object, suppression_status: str) -> dict[str, Fact]:
    return facts_by_field(
        a_fact("cooking_on_premises", True, cooking_status),
        a_fact("kitchen_suppression", suppression, suppression_status),
    )


def test_fired_knockouts_clean_facts_fires_nothing(rulebook: Rulebook) -> None:
    facts = verified(kitchen_suppression=True, inspection_result="pass", open_violations=0)

    assert fired_knockouts(rulebook, facts) == []


def test_fired_knockouts_no_facts_fires_nothing(rulebook: Rulebook) -> None:
    assert fired_knockouts(rulebook, {}) == []


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        (_k1("self_reported", False, "verified"), ["K1"]),
        (_k1("self_reported", False, "conflicting"), ["K1"]),
        (_k1("self_reported", False, "self_reported"), []),
        (_k1("self_reported", None, "missing"), []),
        (_k1("self_reported", True, "verified"), []),
        (verified(kitchen_suppression=False) | self_reported(cooking_on_premises=False), []),
    ],
    ids=[
        "cooking_stated_and_no_suppression_verified",
        "applicant_claimed_suppression_but_lookup_says_none",
        "no_suppression_only_self_reported",
        "suppression_unknown",
        "suppression_present",
        "no_cooking",
    ],
)
def test_fired_knockouts_k1_needs_verified_suppression_and_stated_cooking(
    rulebook: Rulebook, facts: dict[str, Fact], expected: list[str]
) -> None:
    assert fired_knockouts(rulebook, facts) == expected


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        (verified(inspection_result="fail", open_violations=1), ["K2"]),
        (verified(inspection_result="fail", open_violations=0), []),
        (verified(inspection_result="pass", open_violations=2), []),
        (self_reported(inspection_result="fail", open_violations=2), []),
    ],
    ids=["failed_with_one_open", "failed_none_open", "passed_with_open", "not_verified"],
)
def test_fired_knockouts_k2_needs_failed_inspection_with_open_violations(
    rulebook: Rulebook, facts: dict[str, Fact], expected: list[str]
) -> None:
    assert fired_knockouts(rulebook, facts) == expected


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        (verified(fire_claims_count=2), []),
        (verified(fire_claims_count=3), ["K3"]),
        (verified(fire_claims_count=4), ["K3"]),
        (self_reported(fire_claims_count=3), []),
    ],
    ids=["two_fire_claims", "three_fire_claims", "four_fire_claims", "not_verified"],
)
def test_fired_knockouts_k3_fires_at_threshold_of_verified_fire_claims(
    rulebook: Rulebook, facts: dict[str, Fact], expected: list[str]
) -> None:
    assert fired_knockouts(rulebook, facts) == expected


@pytest.mark.parametrize(
    ("facts", "expected"),
    [
        (self_reported(business_type="fireworks_storage"), ["K4"]),
        (self_reported(business_type="vacant_building"), ["K4"]),
        (self_reported(business_type="bakery"), []),
    ],
    ids=["fireworks_self_reported", "vacant_self_reported", "allowed_type"],
)
def test_fired_knockouts_k4_fires_on_excluded_type_without_verification(
    rulebook: Rulebook, facts: dict[str, Fact], expected: list[str]
) -> None:
    assert fired_knockouts(rulebook, facts) == expected


def test_fired_knockouts_several_rules_reported_in_rulebook_order(rulebook: Rulebook) -> None:
    facts = verified(
        kitchen_suppression=False, inspection_result="fail", open_violations=2
    ) | self_reported(cooking_on_premises=True)

    assert fired_knockouts(rulebook, facts) == ["K1", "K2"]


def test_load_rulebook_knockout_without_predicate_fails_at_load(tmp_path: Path) -> None:
    raw = yaml.safe_load(RULEBOOK_PATH.read_text())
    raw["knockout_rules"].append(
        {"id": "K9", "description": "New rule.", "requires_verified_facts": True}
    )
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump(raw))

    with pytest.raises(RulebookError, match="K9"):
        load_rulebook(path)
