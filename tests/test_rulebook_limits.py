import pytest

from casefile.rulebook import (
    Rulebook,
    allowed_proposals,
    factor_fields,
    resolve_decision,
    risk_fields,
)


@pytest.mark.parametrize(
    ("code_decision", "expected"),
    [("approve", {"approve", "refer"}), ("refer", {"refer"}), ("deny", {"deny"})],
    ids=["approve_may_be_escalated", "refer_is_fixed", "deny_is_fixed"],
)
def test_allowed_proposals_follow_the_agent_decision_limits(
    rulebook: Rulebook, code_decision: str, expected: set[str]
) -> None:
    assert allowed_proposals(rulebook, code_decision) == expected


def test_allowed_proposals_escalation_switched_off_leaves_only_the_code_decision(
    rulebook: Rulebook,
) -> None:
    limits = rulebook.agent_decision_limits.model_copy(
        update={"may_escalate_approve_to_refer": False}
    )
    strict = rulebook.model_copy(update={"agent_decision_limits": limits})

    assert allowed_proposals(strict, "approve") == {"approve"}


@pytest.mark.parametrize(
    ("code_decision", "proposed", "expected"),
    [
        ("approve", "approve", "approve"),
        ("approve", "refer", "refer"),
        ("refer", "approve", "refer"),
        ("deny", "refer", "deny"),
        ("refer", "deny", "deny"),
    ],
    ids=["agree", "agent_escalates", "agent_too_lenient", "code_denies", "agent_denies"],
)
def test_resolve_decision_takes_the_more_cautious_of_code_and_proposal(
    code_decision: str, proposed: str, expected: str
) -> None:
    assert resolve_decision(code_decision, proposed) == expected


def test_factor_fields_every_factor_names_the_fields_it_depends_on(rulebook: Rulebook) -> None:
    fields = {factor.id: factor_fields(factor.id) for factor in rulebook.scoring.factors}

    assert all(fields.values())
    assert fields["F_PROTECTED_AND_CLAIM_FREE"] == (
        "has_sprinklers",
        "has_alarm",
        "prior_claims_count",
    )


def test_risk_fields_leave_out_identity_and_address(rulebook: Rulebook) -> None:
    fields = risk_fields(rulebook)

    assert {"has_sprinklers", "flood_zone", "year_built"} <= fields
    assert fields & {"business_name", "address.street", "address.zip"} == set()
