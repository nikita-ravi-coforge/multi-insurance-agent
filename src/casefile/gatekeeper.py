"""The only writer of case state.

An agent hands in a proposal. The gatekeeper checks it against the case record and the
rulebook, then either commits it (stamping fact ids, statuses and sources) or rejects it
with every reason it found. A rejected proposal is logged and never applied.
"""

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict

from casefile.facts import (
    INTAKE_FIELDS,
    LOOKUP_FIELDS,
    Fact,
    FactStatus,
    FactValue,
    canonical_field,
    lookup_field,
    matches_kind,
)
from casefile.ledger import CaseRecord, Ledger, project
from casefile.rulebook import Rulebook, is_material_conflict
from casefile.schemas import (
    AGENT_NAMES,
    MAX_LOOKUP_CALLS,
    EnrichmentProposal,
    IntakeProposal,
    LookupResult,
    Proposal,
    RecommendationProposal,
    RiskScoringProposal,
    StepName,
)

_MAX_TEXT_LENGTH = 80  # a field value is a short label, never a passage of free text

_PROPOSAL_TYPES: dict[str, type] = {
    "intake": IntakeProposal,
    "enrichment": EnrichmentProposal,
    "risk_scoring": RiskScoringProposal,
    "recommendation": RecommendationProposal,
}


class CommitResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    committed: bool
    reasons: list[str] = []


class _Stamper:
    """Assigns fact ids in commit order and links each new fact to the one it replaces."""

    def __init__(self, record: CaseRecord, written_by: str) -> None:
        self._count = len(record.facts)
        self._current = dict(record.current)
        self._written_by = written_by
        self.facts: list[Fact] = []

    def add(self, field: str, value: FactValue, status: str, source: str) -> None:
        self._count += 1
        replaced = self._current.get(field)
        fact = Fact(
            fact_id=f"f-{self._count:03d}",
            field=field,
            value=value,
            status=FactStatus(status),
            source=source,
            written_by=self._written_by,
            supersedes=replaced.fact_id if replaced else None,
        )
        self._current[field] = fact
        self.facts.append(fact)


# --- Intake ----------------------------------------------------------------------------


def _intake_value_problem(rulebook: Rulebook, field: str, value: FactValue) -> str | None:
    kind = INTAKE_FIELDS[field]
    if not matches_kind(value, kind):
        return f"{field} must be a {kind} value, got {value!r}"
    if isinstance(value, str) and len(value) > _MAX_TEXT_LENGTH:
        return f"{field} is too long to be a field value ({len(value)} characters)"
    known_types = rulebook.allowed_business_types + rulebook.excluded_business_types
    if field == "business_type" and value not in known_types:
        return f"business_type {value!r} is not a type in the rulebook"
    return None


def _intake_fact_problem(
    rulebook: Rulebook, field: str, value: FactValue, status: str
) -> str | None:
    if field not in INTAKE_FIELDS:
        return f"intake may not write field {field!r}"
    if status == "missing":
        return None if value is None else f"{field} is marked missing but has a value"
    return _intake_value_problem(rulebook, field, value)


def _check_intake(record: CaseRecord, rulebook: Rulebook, proposal: IntakeProposal) -> list[str]:
    fields = [fact.field for fact in proposal.facts]
    repeated = sorted({field for field in fields if fields.count(field) > 1})
    reasons = [f"{field} is given more than once" for field in repeated]
    problems = [_intake_fact_problem(rulebook, f.field, f.value, f.status) for f in proposal.facts]
    reasons += [problem for problem in problems if problem]
    required = [canonical_field(name) for name in rulebook.required_fields]
    reasons += [
        f"required field {field} is not accounted for: give its value or mark it missing"
        for field in required
        if field not in fields
    ]
    return reasons


def _stamp_intake(
    record: CaseRecord, rulebook: Rulebook, proposal: IntakeProposal
) -> tuple[list[Fact], dict[str, Any]]:
    stamper = _Stamper(record, AGENT_NAMES["intake"])
    for fact in proposal.facts:
        stamper.add(fact.field, fact.value, fact.status, "application")
    return stamper.facts, {}


# --- Enrichment ------------------------------------------------------------------------


def _lookup_problems(lookup: LookupResult) -> list[str]:
    owned = LOOKUP_FIELDS[lookup.tool]
    if not lookup.found:
        return [f"{lookup.tool} was not found but has values"] if lookup.values else []
    reasons = [
        f"{lookup.tool} may not write field {field!r}"
        for field in lookup.values
        if field not in owned
    ]
    reasons += [
        f"{field} from {lookup.tool} must be a {owned[field]} value, got {value!r}"
        for field, value in lookup.values.items()
        if field in owned and not matches_kind(value, owned[field])
    ]
    return reasons


def _check_enrichment(
    record: CaseRecord, rulebook: Rulebook, proposal: EnrichmentProposal
) -> list[str]:
    reasons = []
    if len(proposal.lookups) > MAX_LOOKUP_CALLS:
        reasons.append(f"at most {MAX_LOOKUP_CALLS} lookup calls are allowed per case")
    for lookup in proposal.lookups:
        reasons += _lookup_problems(lookup)
    return reasons


def _lookup_status(record: CaseRecord, rulebook: Rulebook, field: str, value: FactValue) -> str:
    """Whether a looked-up value confirms or contradicts what the applicant stated."""
    stated = record.current.get(field)
    if stated is None or stated.status is not FactStatus.SELF_REPORTED:
        return "verified"
    conflict = is_material_conflict(rulebook, field, stated.value, value)
    return "conflicting" if conflict else "verified"


def _stamp_enrichment(
    record: CaseRecord, rulebook: Rulebook, proposal: EnrichmentProposal
) -> tuple[list[Fact], dict[str, Any]]:
    stamper = _Stamper(record, AGENT_NAMES["enrichment"])
    last = {lookup.tool: lookup for lookup in proposal.lookups}  # a repeated tool: last wins
    found = [lookup for lookup in last.values() if lookup.found]
    values = [
        (lookup.tool, field, value) for lookup in found for field, value in lookup.values.items()
    ]
    for tool, field, value in values:
        stamper.add(field, value, _lookup_status(record, rulebook, field, value), tool)
    for tool in LOOKUP_FIELDS:
        if tool not in last or not last[tool].found:
            stamper.add(lookup_field(tool), None, "missing", tool)
    conflicts = [f.field for f in stamper.facts if f.status is FactStatus.CONFLICTING]
    return stamper.facts, {"conflicts": conflicts}


# --- Submit ----------------------------------------------------------------------------

Check = Callable[[CaseRecord, Rulebook, Any], list[str]]
Stamp = Callable[[CaseRecord, Rulebook, Any], tuple[list[Fact], dict[str, Any]]]

_CHECKS: dict[str, Check] = {"intake": _check_intake, "enrichment": _check_enrichment}
_STAMPS: dict[str, Stamp] = {"intake": _stamp_intake, "enrichment": _stamp_enrichment}


def _reasons(record: CaseRecord, rulebook: Rulebook, step: str, proposal: Proposal) -> list[str]:
    if not isinstance(proposal, _PROPOSAL_TYPES[step]):
        return [f"step {step} may not submit a {type(proposal).__name__}"]
    return _CHECKS[step](record, rulebook, proposal)


def submit(ledger: Ledger, rulebook: Rulebook, step: StepName, proposal: Proposal) -> CommitResult:
    """Commit the proposal to the ledger, or reject it with every reason found."""
    record = project(ledger.events)
    reasons = _reasons(record, rulebook, step, proposal)
    entry = {"step": step, "agent": AGENT_NAMES[step], "proposal": proposal.model_dump(mode="json")}
    if reasons:
        ledger.append("proposal_rejected", entry | {"reasons": reasons})
        return CommitResult(committed=False, reasons=reasons)
    facts, extra = _STAMPS[step](record, rulebook, proposal)
    entry["facts"] = [fact.model_dump(mode="json") for fact in facts]
    ledger.append("proposal_committed", entry | extra)
    return CommitResult(committed=True)
