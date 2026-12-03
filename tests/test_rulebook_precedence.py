import pytest

from casefile.rulebook import Rulebook, RulebookError, Verdict, decide

APPROVE, REFER, DENY = 0.10, 0.50, 0.80

# step_failed, knock-outs, refer rules, score -> decision, rules that explain it
TABLE = [
    (True, [], ["R5"], None, "refer", ["R5"]),
    (True, ["K1"], ["R5"], None, "refer", ["R5"]),
    (True, ["K1"], ["R1", "R5"], DENY, "refer", ["R5"]),
    (False, ["K1"], [], APPROVE, "deny", ["K1"]),
    (False, ["K1", "K2"], ["R1"], REFER, "deny", ["K1", "K2"]),
    (False, ["K4"], ["R2"], DENY, "deny", ["K4"]),
    (False, [], ["R1"], APPROVE, "refer", ["R1"]),
    (False, [], ["R1", "R3"], REFER, "refer", ["R1", "R3"]),
    (False, [], ["R6"], DENY, "refer", ["R6"]),
    (False, [], [], APPROVE, "approve", []),
    (False, [], [], REFER, "refer", []),
    (False, [], [], DENY, "deny", []),
]
IDS = [
    "failed_alone",
    "failed_beats_knockout",
    "failed_beats_everything",
    "knockout_beats_approve_band",
    "knockout_beats_refer_rule",
    "knockout_with_deny_band",
    "refer_rule_beats_approve_band",
    "refer_rule_in_refer_band",
    "refer_rule_beats_deny_band",
    "band_approve",
    "band_refer",
    "band_deny_without_knockout",
]


@pytest.mark.parametrize(
    ("step_failed", "knockouts", "refer_rules", "score", "decision", "rule_ids"), TABLE, ids=IDS
)
def test_decide_precedence_row_gives_decision_and_explaining_rules(  # noqa: PLR0913
    rulebook: Rulebook,
    step_failed: bool,
    knockouts: list[str],
    refer_rules: list[str],
    score: float | None,
    decision: str,
    rule_ids: list[str],
) -> None:
    verdict = decide(
        rulebook,
        step_failed=step_failed,
        knockouts=knockouts,
        refer_rules=refer_rules,
        score=score,
    )

    assert verdict == Verdict(decision=decision, rule_ids=rule_ids)


def test_decide_no_score_and_nothing_fired_raises_instead_of_guessing(rulebook: Rulebook) -> None:
    with pytest.raises(RulebookError, match="no score"):
        decide(rulebook, step_failed=False, knockouts=[], refer_rules=[], score=None)
