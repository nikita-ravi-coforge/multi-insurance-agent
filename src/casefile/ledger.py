"""The append-only ledger of one case, and the case record rebuilt from it.

Nothing is ever edited or removed. The only write is `Ledger.append`.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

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
