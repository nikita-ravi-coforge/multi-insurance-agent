from collections.abc import Sequence

from casefile.ledger import project
from casefile.llm.fake import FakeLLM
from casefile.pipeline import run_step
from casefile.rulebook import Rulebook
from casefile.schemas import IntakeProposal, IntakeView
from casefile.tracing import Tracer
from casefile.views import intake_view
from tests.builders import an_intake_proposal, an_open_ledger

GOOD = an_intake_proposal()
BAD = an_intake_proposal({"year_built": "nineteen ninety"})
ALSO_BAD = an_intake_proposal({"business_type": "florist"})


class ScriptedAgent:
    """Returns the scripted proposals in order and records what it was given."""

    def __init__(self, *proposals: IntakeProposal) -> None:
        self._proposals = list(proposals)
        self.views: list[IntakeView] = []
        self.feedback: list[list[str]] = []

    def __call__(self, view: IntakeView, feedback: Sequence[str]) -> IntakeProposal:
        self.views.append(view)
        self.feedback.append(list(feedback))
        return self._proposals.pop(0)


def _tracer(*seconds: float) -> Tracer:
    """A tracer with no model behind it. Its timer returns the readings, then zeros."""
    readings = iter(seconds)
    return Tracer(FakeLLM({}), timer=lambda: next(readings, 0.0))


def _types(ledger: object) -> list[str]:
    return [event.type for event in ledger.events[1:]]


def test_run_step_accepted_first_time_calls_the_agent_once(rulebook: Rulebook) -> None:
    ledger, agent = an_open_ledger(), ScriptedAgent(GOOD)

    completed = run_step("intake", agent, ledger=ledger, rulebook=rulebook, tracer=_tracer())

    assert completed is True
    assert agent.feedback == [[]]
    assert _types(ledger) == ["step_started", "proposal_committed", "step_completed"]


def test_run_step_rejected_once_reruns_the_agent_with_the_rejection_reasons(
    rulebook: Rulebook,
) -> None:
    ledger, agent = an_open_ledger(), ScriptedAgent(BAD, GOOD)

    completed = run_step("intake", agent, ledger=ledger, rulebook=rulebook, tracer=_tracer())

    rejection = ledger.events[2].data["reasons"]
    assert completed is True
    assert agent.feedback == [[], rejection]
    assert "year_built" in rejection[0]
    assert _types(ledger) == [
        "step_started",
        "proposal_rejected",
        "proposal_committed",
        "step_completed",
    ]


def test_run_step_rejected_twice_fails_the_step_without_a_third_try(rulebook: Rulebook) -> None:
    ledger, agent = an_open_ledger(), ScriptedAgent(BAD, ALSO_BAD, GOOD)

    completed = run_step("intake", agent, ledger=ledger, rulebook=rulebook, tracer=_tracer())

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

    run_step(
        "intake", ScriptedAgent(BAD, ALSO_BAD), ledger=ledger, rulebook=rulebook, tracer=_tracer()
    )

    failure = ledger.events[-1].data
    assert (failure["step"], failure["agent"], failure["attempts"]) == ("intake", "intake_agent", 2)
    assert "rejected" in failure["error"]
    assert "business_type" in failure["reasons"][0]


def test_run_step_gives_the_agent_its_view_and_records_that_view_as_the_step_input(
    rulebook: Rulebook,
) -> None:
    ledger, agent = an_open_ledger({"business_name": "Test Co", "notes": "n"}), ScriptedAgent(GOOD)
    view = intake_view(project(ledger.events), rulebook)

    run_step("intake", agent, ledger=ledger, rulebook=rulebook, tracer=_tracer())

    started = ledger.events[1]
    assert agent.views == [view]
    assert (started.type, started.data["input"]) == ("step_started", view.model_dump(mode="json"))


def test_run_step_rerun_gives_the_agent_the_same_view_again(rulebook: Rulebook) -> None:
    ledger, agent = an_open_ledger(), ScriptedAgent(BAD, GOOD)

    run_step("intake", agent, ledger=ledger, rulebook=rulebook, tracer=_tracer())

    assert agent.views[0] == agent.views[1]


def test_run_step_completed_records_the_attempts_and_what_the_tracer_measured(
    rulebook: Rulebook,
) -> None:
    ledger, agent = an_open_ledger(), ScriptedAgent(BAD, GOOD)

    run_step("intake", agent, ledger=ledger, rulebook=rulebook, tracer=_tracer(1.0, 1.75))

    assert ledger.events[-1].data == {
        "step": "intake",
        "agent": "intake_agent",
        "attempts": 2,
        "duration_ms": 750,
        "tokens_used": {"input": 0, "output": 0, "total": 0},
        "model_calls": [],
    }


def test_run_step_failed_records_what_the_tracer_measured(rulebook: Rulebook) -> None:
    ledger, agent = an_open_ledger(), ScriptedAgent(BAD, ALSO_BAD)

    run_step("intake", agent, ledger=ledger, rulebook=rulebook, tracer=_tracer(2.0, 2.2))

    failure = ledger.events[-1].data
    assert (failure["duration_ms"], failure["model_calls"]) == (200, [])
    assert failure["tokens_used"] == {"input": 0, "output": 0, "total": 0}
