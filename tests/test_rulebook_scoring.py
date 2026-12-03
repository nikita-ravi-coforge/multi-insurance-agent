import pytest

from casefile.rulebook import Rulebook, RulebookError, band_for, is_material_conflict, score_sum
from casefile.schemas import ChosenFactor


def _chosen(factor_id: str, weight: float) -> ChosenFactor:
    return ChosenFactor(factor_id=factor_id, weight=weight, fact_ids=[])


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, "approve"),
        (0.349, "approve"),
        (0.35, "refer"),
        (0.699, "refer"),
        (0.70, "deny"),
        (1.0, "deny"),
    ],
    ids=["zero", "just_below_refer", "on_refer", "just_below_deny", "on_deny", "max"],
)
def test_band_for_score_at_boundary_returns_band(
    rulebook: Rulebook, score: float, expected: str
) -> None:
    assert band_for(rulebook, score) == expected


@pytest.mark.parametrize("score", [-0.01, 1.5], ids=["below_all_bands", "above_all_bands"])
def test_band_for_score_outside_every_band_raises(rulebook: Rulebook, score: float) -> None:
    with pytest.raises(RulebookError, match="no score band"):
        band_for(rulebook, score)


def test_score_sum_no_factors_returns_base_score(rulebook: Rulebook) -> None:
    assert score_sum(rulebook, [], {}) == pytest.approx(0.10)


def test_score_sum_adds_each_chosen_weight_to_base(rulebook: Rulebook) -> None:
    factors = [_chosen("F_NO_SPRINKLERS", 0.15), _chosen("F_FLOOD_MODERATE", 0.05)]

    assert score_sum(rulebook, factors, {}) == pytest.approx(0.30)


def test_score_sum_float_noise_does_not_cross_a_band_edge(rulebook: Rulebook) -> None:
    factors = [_chosen("F_NO_SPRINKLERS", 0.10), _chosen("F_FRAME_CONSTRUCTION", 0.10)]
    factors.append(_chosen("F_FLOOD_MODERATE", 0.05))

    assert score_sum(rulebook, factors, {}) == 0.35


@pytest.mark.parametrize(
    ("occurrences", "expected"),
    [(1, 0.20), (2, 0.30), (3, 0.40), (4, 0.40)],
    ids=["one_claim", "two_claims", "three_claims_at_cap", "four_claims_capped"],
)
def test_score_sum_per_occurrence_factor_multiplies_then_caps(
    rulebook: Rulebook, occurrences: int, expected: float
) -> None:
    factors = [_chosen("F_PRIOR_CLAIM", 0.10)]

    assert score_sum(rulebook, factors, {"F_PRIOR_CLAIM": occurrences}) == pytest.approx(expected)


def test_score_sum_negative_total_clamped_to_minimum(rulebook: Rulebook) -> None:
    factors = [_chosen("F_PROTECTED_AND_CLAIM_FREE", -0.10)] * 2

    assert score_sum(rulebook, factors, {}) == 0.0


def test_score_sum_large_total_clamped_to_maximum(rulebook: Rulebook) -> None:
    factors = [_chosen("F_FLOOD_HIGH", 0.20)] * 6

    assert score_sum(rulebook, factors, {}) == 1.0


def test_score_sum_unknown_factor_raises(rulebook: Rulebook) -> None:
    with pytest.raises(RulebookError, match="F_INVENTED"):
        score_sum(rulebook, [_chosen("F_INVENTED", 0.1)], {})


@pytest.mark.parametrize(
    ("field", "stated", "looked_up", "expected"),
    [
        ("year_built", 1990, 1995, False),
        ("year_built", 1990, 1996, True),
        ("year_built", 1996, 1990, True),
        ("prior_claims_count", 0, 0, False),
        ("prior_claims_count", 0, 1, True),
        ("has_sprinklers", True, True, False),
        ("has_sprinklers", True, False, True),
        ("construction_type", "Frame", "frame", False),
        ("construction_type", "masonry", "frame", True),
        ("kitchen_suppression", True, False, False),
    ],
    ids=[
        "year_5_apart_within_tolerance",
        "year_6_apart_conflict",
        "year_6_apart_other_direction",
        "claims_equal",
        "claims_differ_by_one",
        "sprinklers_agree",
        "sprinklers_disagree",
        "construction_differs_only_by_case",
        "construction_differs",
        "field_not_material",
    ],
)
def test_is_material_conflict_by_field_and_tolerance(
    rulebook: Rulebook, field: str, stated: object, looked_up: object, expected: bool
) -> None:
    assert is_material_conflict(rulebook, field, stated, looked_up) is expected
