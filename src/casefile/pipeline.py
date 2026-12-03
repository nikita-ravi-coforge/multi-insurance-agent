"""Orchestration: plain, sequential Python.

So far this holds the step runner. `run_case` is added when the agents are wired in.
"""

from collections.abc import Callable, Sequence

from casefile.gatekeeper import submit
from casefile.ledger import Ledger
from casefile.rulebook import Rulebook
from casefile.schemas import AGENT_NAMES, Proposal, StepName

# Given the reasons its last proposal was rejected (empty the first time), an agent
# call returns a proposal.
AgentCall = Callable[[Sequence[str]], Proposal]

# The one retry allowed outside llm/resilient.py and lookups/: a proposal the gatekeeper
# rejects goes back to its agent once, with the reasons attached.
_ATTEMPTS = 2


def run_step(step: StepName, call_agent: AgentCall, *, ledger: Ledger, rulebook: Rulebook) -> bool:
    """Run one agent step. True when its proposal was committed, False when the step failed."""
    entry = {"step": step, "agent": AGENT_NAMES[step]}
    ledger.append("step_started", entry)
    reasons: list[str] = []
    for _ in range(_ATTEMPTS):
        result = submit(ledger, rulebook, step, call_agent(reasons))
        if result.committed:
            return True
        reasons = result.reasons
    error = f"proposal rejected by the gatekeeper {_ATTEMPTS} times"
    ledger.append(
        "step_failed", entry | {"error": error, "reasons": reasons, "attempts": _ATTEMPTS}
    )
    return False
