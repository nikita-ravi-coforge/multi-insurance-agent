import re

import pytest

from casefile.gatekeeper import submit
from casefile.ledger import Ledger, project
from casefile.rulebook import Rulebook
from casefile.schemas import ChosenFactor, RiskScoringProposal
from tests.builders import a_case_after_enrichment, chosen

PROTECTED = "F_PROTECTED_AND_CLAIM_FREE"


def _submit(ledger: Ledger, rulebook: Rulebook, *factors: ChosenFactor) -> object:
    return submit(ledger, rulebook, "risk_scoring", RiskScoringProposal(factors=list(factors)))


def test_submit_valid_risk_scoring_commits_and_code_computes_score_and_band(
    rulebook: Rulebook,
) -> None:
    ledger = a_case_after_enrichment(rulebook)

    result = _submit(ledger, rulebook, chosen(ledger, PROTECTED, -0.05))

    record = project(ledger.events)
    assert result.committed is True
    assert (record.score, record.band) == (0.05, "approve")
    assert [f.factor_id for f in record.factors] == [PROTECTED]


def test_submit_risk_scoring_per_claim_factor_is_multiplied_by_the_verified_count(
    rulebook: Rulebook,
) -> None:
    claims = {"claims_history": {"prior_claims_count": 2}}
    ledger = a_case_after_enrichment(rulebook, {"prior_claims_count": 2}, claims)

    _submit(ledger, rulebook, chosen(ledger, "F_PRIOR_CLAIM", 0.10))

    assert project(ledger.events).score == pytest.approx(0.30)


@pytest.mark.parametrize("weight", [-0.10, -0.05], ids=["on_minimum", "on_maximum"])
def test_submit_risk_scoring_weight_on_the_edge_of_its_range_is_accepted(
    rulebook: Rulebook, weight: float
) -> None:
    ledger = a_case_after_enrichment(rulebook)

    assert _submit(ledger, rulebook, chosen(ledger, PROTECTED, weight)).committed is True


@pytest.mark.parametrize("weight", [-0.101, -0.049, 0.0], ids=["below_min", "above_max", "zero"])
def test_submit_risk_scoring_weight_outside_range_rejects_proposal(
    rulebook: Rulebook, weight: float
) -> None:
    ledger = a_case_after_enrichment(rulebook)

    result = _submit(ledger, rulebook, chosen(ledger, PROTECTED, weight))

    assert result.committed is False
    assert re.search(f"{PROTECTED}.*outside", result.reasons[0])
    assert project(ledger.events).score is None


def _cases() -> list[tuple[str, str]]:
    return [
        ("invented_fact_id", "f-999.*does not exist"),
        ("no_citation", "cites no fact"),
        ("fact_that_does_not_support_the_factor", "flood_zone.*does not support"),
        ("superseded_fact", "f-010.*does not exist"),
    ]


@pytest.mark.parametrize(("case", "names"), _cases(), ids=[c for c, _ in _cases()])
def test_submit_risk_scoring_bad_citation_rejects_proposal(
    rulebook: Rulebook, case: str, names: str
) -> None:
    ledger = a_case_after_enrichment(rulebook)
    current = project(ledger.events).current
    citations = {
        "invented_fact_id": ["f-999"],
        "no_citation": [],
        "fact_that_does_not_support_the_factor": [current["flood_zone"].fact_id],
        "superseded_fact": ["f-010"],
    }
    factor = ChosenFactor(factor_id=PROTECTED, weight=-0.05, fact_ids=citations[case])

    result = _submit(ledger, rulebook, factor)

    assert result.committed is False
    assert re.search(names, result.reasons[0])


def test_submit_risk_scoring_unknown_factor_rejects_proposal(rulebook: Rulebook) -> None:
    ledger = a_case_after_enrichment(rulebook)
    invented = ChosenFactor(factor_id="F_INVENTED", weight=0.1, fact_ids=["f-001"])

    result = _submit(ledger, rulebook, chosen(ledger, PROTECTED, -0.05), invented)

    assert result.committed is False
    assert re.search("F_INVENTED.*not in the rulebook", result.reasons[0])


def test_submit_risk_scoring_omitting_a_factor_code_finds_applicable_rejects_proposal(
    rulebook: Rulebook,
) -> None:
    ledger = a_case_after_enrichment(rulebook)

    result = _submit(ledger, rulebook)

    assert result.committed is False
    assert re.search(f"{PROTECTED}.*applies.*missing", result.reasons[0])


def test_submit_risk_scoring_factor_code_finds_not_applicable_rejects_proposal(
    rulebook: Rulebook,
) -> None:
    ledger = a_case_after_enrichment(rulebook)
    extra = chosen(ledger, "F_FLOOD_HIGH", 0.15)

    result = _submit(ledger, rulebook, chosen(ledger, PROTECTED, -0.05), extra)

    assert result.committed is False
    assert re.search("F_FLOOD_HIGH.*does not apply", result.reasons[0])


def test_submit_risk_scoring_same_factor_twice_rejects_proposal(rulebook: Rulebook) -> None:
    ledger = a_case_after_enrichment(rulebook)
    factor = chosen(ledger, PROTECTED, -0.05)

    result = _submit(ledger, rulebook, factor, factor)

    assert result.committed is False
    assert re.search(f"{PROTECTED}.*more than once", result.reasons[0])
