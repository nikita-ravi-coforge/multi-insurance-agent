from collections.abc import Sequence

from casefile.ledger import project
from casefile.pipeline import run_step
from casefile.rulebook import Rulebook
from casefile.schemas import IntakeProposal
from tests.builders import an_intake_proposal, an_open_ledger

GOOD = an_intake_proposal()
BAD = an_intake_proposal({"year_built": "nineteen ninety"})
ALSO_BAD = an_intake_proposal({"business_type": "florist"})


class ScriptedAgent:
    """Returns the scripted proposals in order and records the feedback it was given."""

    def __init__(self, *proposals: IntakeProposal) -> None:
        self._proposals = list(proposals)
        self.feedback: list[list[str]] = []

    def __call__(self, feedback: Sequence[str]) -> IntakeProposal:
        self.feedback.append(list(feedback))
        return self._proposals.pop(0)


def _types(ledger: object) -> list[str]:
    return [event.type for event in ledger.events[1:]]


def test_run_step_accepted_first_time_calls_the_agent_once(rulebook: Rulebook) -> None:
    ledger, agent = an_open_ledger(), ScriptedAgent(GOOD)

    completed = run_step("intake", agent, ledger=ledger, rulebook=rulebook)

    assert completed is True
    assert agent.feedback == [[]]
    assert _types(ledger) == ["step_started", "proposal_committed"]


def test_run_step_rejected_once_reruns_the_agent_with_the_rejection_reasons(
    rulebook: Rulebook,
) -> None:
    ledger, agent = an_open_ledger(), ScriptedAgent(BAD, GOOD)

    completed = run_step("intake", agent, ledger=ledger, rulebook=rulebook)

    rejection = ledger.events[2].data["reasons"]
    assert completed is True
    assert agent.feedback == [[], rejection]
    assert "year_built" in rejection[0]
    assert _types(ledger) == ["step_started", "proposal_rejected", "proposal_committed"]


def test_run_step_rejected_twice_fails_the_step_without_a_third_try(rulebook: Rulebook) -> None:
    ledger, agent = an_open_ledger(), ScriptedAgent(BAD, ALSO_BAD, GOOD)

    completed = run_step("intake", agent, ledger=ledger, rulebook=rulebook)

    record = project(ledger.events)
    assert completed is False
    assert len(agent.feedback) == 2
    assert _types(ledger) == [
        "step_started",
        "proposal_rejected",
        "proposal_rejected",
        "step_failed",
    ]
    assert (record.failed_step, record.facts) == ("intake", [])


def test_run_step_failure_records_why_and_how_many_attempts(rulebook: Rulebook) -> None:
    ledger = an_open_ledger()

    run_step("intake", ScriptedAgent(BAD, ALSO_BAD), ledger=ledger, rulebook=rulebook)

    failure = ledger.events[-1].data
    assert (failure["step"], failure["agent"], failure["attempts"]) == ("intake", "intake_agent", 2)
    assert "rejected" in failure["error"]
    assert "business_type" in failure["reasons"][0]
