"""Orchestration: plain, sequential Python.

`run_case` opens a ledger and runs the agent steps in order. Agents never call each
other and never read the ledger: each gets a view built from it and returns a proposal.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from functools import partial
from pathlib import Path

from pydantic import BaseModel, JsonValue

from casefile.agents.enrichment import LookupTools, enrichment_agent
from casefile.agents.intake import intake_agent
from casefile.agents.recommendation import recommendation_agent
from casefile.agents.risk_scoring import risk_scoring_agent
from casefile.gatekeeper import code_verdict, submit
from casefile.ledger import CaseRecord, Event, Ledger, open_case, project
from casefile.llm.port import LLMClient, LLMError, LLMRequestRejected
from casefile.lookups import LookupUnavailable
from casefile.rulebook import Rulebook, fired_knockouts, fired_refer_rules, resolve_decision
from casefile.schemas import AGENT_NAMES, Proposal, StepName
from casefile.tracing import Timer, Tracer, failure_summary
from casefile.views import build_view

# Given its view and the reasons its last proposal was rejected (empty the first time),
# an agent call returns a proposal.
AgentCall = Callable[[BaseModel, Sequence[str]], Proposal]

# The one retry allowed outside llm/resilient.py and lookups/: a proposal the gatekeeper
# rejects goes back to its agent once, with the reasons attached.
_ATTEMPTS = 2


def _model_failure(error: LLMError, attempt: int) -> dict[str, JsonValue]:
    """How a step ends when its model call failed for good. Nothing is guessed in its place.

    A request the provider rejected outright is a configuration error, not bad luck.
    """
    kind = "configuration" if isinstance(error, LLMRequestRejected) else "model"
    return {
        "error": f"{type(error).__name__}: {error}",
        "kind": kind,
        "failure": failure_summary(error.attempts),
        "attempts": attempt,
    }


def _propose(
    step: StepName, call_agent: AgentCall, view: BaseModel, *, ledger: Ledger, rulebook: Rulebook
) -> dict[str, JsonValue]:
    """Ask the agent for a proposal until one is committed. Returns how the step ended.

    Retries of the model call happen inside the client. What reaches this function is
    a call that already used every attempt it was allowed, so the step fails. Lookup
    data that cannot be read fails the step the same way. Any other exception is a bug
    in our own code and is left to surface.
    """
    reasons: list[str] = []
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            proposal = call_agent(view, reasons)
        except LLMError as error:
            return _model_failure(error, attempt)
        except LookupUnavailable as error:
            return {"error": f"LookupUnavailable: {error}", "kind": "lookup", "attempts": attempt}
        result = submit(ledger, rulebook, step, proposal)
        if result.committed:
            return {"attempts": attempt}
        reasons = result.reasons
    error = f"proposal rejected by the gatekeeper {_ATTEMPTS} times"
    return {"error": error, "kind": "rejected", "reasons": reasons, "attempts": _ATTEMPTS}


def run_step(
    step: StepName, call_agent: AgentCall, *, ledger: Ledger, rulebook: Rulebook, tracer: Tracer
) -> bool:
    """Run one agent step. True when its proposal was committed, False when the step failed.

    The view is built here, from the ledger as it stands, and recorded as the step's
    input: what the trace shows is exactly what the agent was given. A failed step never
    raises: it is recorded, and the caller refers the case to a person.
    """
    entry = {"step": step, "agent": AGENT_NAMES[step]}
    view = build_view(step, project(ledger.events), rulebook)
    ledger.append("step_started", entry | {"input": view.model_dump(mode="json")})
    tracer.start()
    end = _propose(step, call_agent, view, ledger=ledger, rulebook=rulebook)
    failed = "error" in end
    ledger.append("step_failed" if failed else "step_completed", entry | end | tracer.measured())
    return not failed


@dataclass(frozen=True)
class CaseOutcome:
    """What a run produced: the record rebuilt from the ledger, and the events themselves."""

    record: CaseRecord
    events: tuple[Event, ...]


def _agent_calls(llm: LLMClient, lookups: LookupTools) -> dict[StepName, AgentCall]:
    """The steps in the order they run. Every agent gets the same client and nothing else."""
    return {
        "intake": lambda view, feedback: intake_agent(view, llm=llm, feedback=feedback),
        "enrichment": lambda view, feedback: enrichment_agent(
            view, llm=llm, lookups=lookups, feedback=feedback
        ),
        "risk_scoring": lambda view, feedback: risk_scoring_agent(view, llm=llm, feedback=feedback),
        "recommendation": lambda view, feedback: recommendation_agent(
            view, llm=llm, feedback=feedback
        ),
    }


# The steps that build the facts and the score. The recommendation runs after the rules.
_SCORED_STEPS: tuple[StepName, ...] = ("intake", "enrichment", "risk_scoring")


def _fire(ledger: Ledger, rulebook: Rulebook, rule_ids: Sequence[str]) -> None:
    """Record each rule once, with the description the rulebook gives it."""
    known = {r.id: (r.description, "knockout") for r in rulebook.knockout_rules}
    known |= {r.id: (r.description, "refer") for r in rulebook.refer_rules}
    already = {rule.rule_id for rule in project(ledger.events).fired_rules}
    for rule_id in rule_ids:
        if rule_id not in already:
            description, kind = known[rule_id]
            entry = {"rule_id": rule_id, "description": description, "kind": kind}
            ledger.append("rule_fired", entry)


def _fire_rules(ledger: Ledger, rulebook: Rulebook) -> None:
    """Evaluate the rules in code on the record as it stands.

    After a failed step the facts are incomplete, so only the rule the rulebook names
    for a failed step is fired; the others are not judged on partial data.
    """
    record = project(ledger.events)
    if record.failed_step is not None:
        rows = [row for row in rulebook.decision_precedence if row.when == "step_failed"]
        return _fire(ledger, rulebook, [row.rule for row in rows if row.rule])
    refers = fired_refer_rules(
        rulebook,
        record.current,
        score=record.score,
        injection_flagged=record.injection_flagged,
        step_failed=False,
    )
    return _fire(ledger, rulebook, [*fired_knockouts(rulebook, record.current), *refers])


def _close(ledger: Ledger, rulebook: Rulebook) -> None:
    """Record the final decision and close the case.

    Code decides from the fired rules and the score. A committed proposal can only
    move that decision toward caution. A refer goes to a human underwriter.
    """
    record = project(ledger.events)
    verdict = code_verdict(record, rulebook)
    proposed = record.recommendation.decision if record.recommendation else None
    decision = resolve_decision(verdict.decision, proposed) if proposed else verdict.decision
    recorded = {"decision": decision, "rule_ids": verdict.rule_ids}
    recorded |= {"code_decision": verdict.decision, "proposed_decision": proposed}
    ledger.append("decision_recorded", recorded | {"score": record.score, "band": record.band})
    status = "needs_human_review" if decision == "refer" else "decided"
    ledger.append("case_closed", {"status": status})


def case_id_of(raw_application: dict[str, JsonValue]) -> str:
    """The id the application gives itself. It names the ledger; no model is shown it."""
    return str(raw_application.get("application_id", "unidentified"))


def run_case(  # noqa: PLR0913 - keyword-only options, each with a default
    raw_application: dict[str, JsonValue],
    *,
    llm: LLMClient,
    lookups: LookupTools,
    rulebook: Rulebook,
    as_of: date | None = None,
    ledger_path: Path | None = None,
    timer: Timer = time.perf_counter,
) -> CaseOutcome:
    """Run one application to a decision. A failed step skips the steps after it."""
    ledger = Ledger(case_id_of(raw_application), ledger_path)
    open_case(ledger, raw_application, as_of or date.today(), rulebook.rulebook_version)
    tracer = Tracer(llm, timer)
    calls = _agent_calls(tracer, lookups)
    run = partial(run_step, ledger=ledger, rulebook=rulebook, tracer=tracer)
    scored = all(run(step, calls[step]) for step in _SCORED_STEPS)
    _fire_rules(ledger, rulebook)
    if scored and not run("recommendation", calls["recommendation"]):
        _fire_rules(ledger, rulebook)
    _close(ledger, rulebook)
    return CaseOutcome(record=project(ledger.events), events=ledger.events)
