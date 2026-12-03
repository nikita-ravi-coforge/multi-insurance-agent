"""The append-only ledger of one case, and the case record rebuilt from it.

Nothing is ever edited or removed. The only write is `Ledger.append`.
"""

from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from casefile.facts import Fact, current_facts
from casefile.schemas import ChosenFactor, Decision, FiredRuleView, RecommendationProposal

EventType = Literal[
    "case_opened",
    "step_started",
    "proposal_committed",
    "proposal_rejected",
    "step_completed",
    "step_failed",
    "issue_raised",
    "rule_fired",
    "decision_recorded",
    "case_closed",
]


class LedgerError(Exception):
    """The ledger cannot be opened or read, or does not describe a case."""


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seq: int
    case_id: str
    type: EventType
    timestamp: str
    data: dict[str, JsonValue]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class Ledger:
    def __init__(
        self, case_id: str, path: Path | None = None, clock: Callable[[], datetime] = _utc_now
    ) -> None:
        if path is not None and path.exists():
            raise LedgerError(f"{path} already exists; a ledger is never overwritten")
        self.case_id = case_id
        self._path = path
        self._clock = clock
        self._events: list[Event] = []

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._events)

    def append(self, event_type: str, data: dict[str, JsonValue]) -> Event:
        event = Event(
            seq=len(self._events) + 1,
            case_id=self.case_id,
            type=event_type,
            timestamp=self._clock().isoformat(),
            data=data,
        )
        self._events.append(event)
        self._write(event)
        return event

    def _write(self, event: Event) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a") as file:
            file.write(event.model_dump_json() + "\n")


def read_events(path: Path) -> list[Event]:
    try:
        lines = path.read_text().splitlines()
        return [Event.model_validate_json(line) for line in lines if line.strip()]
    except (OSError, ValidationError) as error:
        raise LedgerError(f"cannot read ledger {path}: {error}") from error


# --- The case record -------------------------------------------------------------------


class CaseRecord(BaseModel):
    """Everything known about one case. Rebuilt from the ledger, never stored or edited."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    as_of: date
    rulebook_version: str
    application: dict[str, JsonValue]
    facts: list[Fact] = []  # full history, in commit order
    committed_steps: list[str] = []
    injection_flagged: bool = False
    factors: list[ChosenFactor] = []
    score: float | None = None
    band: Decision | None = None
    fired_rules: list[FiredRuleView] = []
    recommendation: RecommendationProposal | None = None
    failed_step: str | None = None
    decision: Decision | None = None
    decision_rule_ids: list[str] = []
    status: Literal["open", "decided", "needs_human_review"] = "open"

    @property
    def current(self) -> dict[str, Fact]:
        """The facts that have not been superseded, keyed by field."""
        return current_facts(self.facts)


def open_case(
    ledger: Ledger, application: dict[str, JsonValue], as_of: date, rulebook_version: str
) -> None:
    data = {"application": application, "as_of": as_of.isoformat()}
    ledger.append("case_opened", data | {"rulebook_version": rulebook_version})


State = dict[str, Any]


def _on_opened(state: State, data: State) -> None:
    state.update(data)


def _on_committed(state: State, data: State) -> None:
    state.setdefault("facts", []).extend(data["facts"])
    state.setdefault("committed_steps", []).append(data["step"])
    proposal = data["proposal"]
    if data["step"] == "intake":
        state["injection_flagged"] = proposal.get("injection_flagged", False)
    if data["step"] == "risk_scoring":
        state.update(factors=proposal["factors"], score=data["score"], band=data["band"])
    if data["step"] == "recommendation":
        state["recommendation"] = proposal


def _on_failed(state: State, data: State) -> None:
    state.setdefault("failed_step", data["step"])


def _on_rule(state: State, data: State) -> None:
    state.setdefault("fired_rules", []).append(data)


def _on_decision(state: State, data: State) -> None:
    state.update(decision=data["decision"], decision_rule_ids=data["rule_ids"])


def _on_closed(state: State, data: State) -> None:
    state["status"] = data["status"]


_HANDLERS: dict[str, Callable[[State, State], None]] = {
    "case_opened": _on_opened,
    "proposal_committed": _on_committed,
    "step_failed": _on_failed,
    "rule_fired": _on_rule,
    "decision_recorded": _on_decision,
    "case_closed": _on_closed,
}


def project(events: Iterable[Event]) -> CaseRecord:
    """Fold the events of one case into its record. Events that change no state are skipped."""
    events = list(events)
    if not events or events[0].type != "case_opened":
        raise LedgerError("a ledger must start with case_opened")
    state: State = {"case_id": events[0].case_id}
    for event in events:
        handler = _HANDLERS.get(event.type)
        if handler:
            handler(state, event.data)
    return CaseRecord.model_validate(state)
