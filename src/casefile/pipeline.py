"""Orchestration: plain, sequential Python.

So far this holds the step runner. `run_case` is added when the agents are wired in.
"""

from collections.abc import Callable, Sequence

from pydantic import BaseModel

from casefile.gatekeeper import submit
from casefile.ledger import Ledger, project
from casefile.rulebook import Rulebook
from casefile.schemas import AGENT_NAMES, Proposal, StepName
from casefile.tracing import Tracer
from casefile.views import build_view

# Given its view and the reasons its last proposal was rejected (empty the first time),
# an agent call returns a proposal.
AgentCall = Callable[[BaseModel, Sequence[str]], Proposal]

# The one retry allowed outside llm/resilient.py and lookups/: a proposal the gatekeeper
# rejects goes back to its agent once, with the reasons attached.
_ATTEMPTS = 2


def run_step(
    step: StepName, call_agent: AgentCall, *, ledger: Ledger, rulebook: Rulebook, tracer: Tracer
) -> bool:
    """Run one agent step. True when its proposal was committed, False when the step failed.

    The view is built here, from the ledger as it stands, and recorded as the step's
    input: what the trace shows is exactly what the agent was given.
    """
    entry = {"step": step, "agent": AGENT_NAMES[step]}
    view = build_view(step, project(ledger.events), rulebook)
    ledger.append("step_started", entry | {"input": view.model_dump(mode="json")})
    tracer.start()
    reasons: list[str] = []
    for attempt in range(1, _ATTEMPTS + 1):
        result = submit(ledger, rulebook, step, call_agent(view, reasons))
        if result.committed:
            ledger.append("step_completed", entry | {"attempts": attempt} | tracer.measured())
            return True
        reasons = result.reasons
    error = f"proposal rejected by the gatekeeper {_ATTEMPTS} times"
    failure = {"error": error, "reasons": reasons, "attempts": _ATTEMPTS}
    ledger.append("step_failed", entry | failure | tracer.measured())
    return False
