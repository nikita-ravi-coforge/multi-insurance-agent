import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from casefile.ledger import Event, Ledger, LedgerError, read_events

NOW = datetime(2026, 12, 3, 9, 30, tzinfo=UTC)


def _ledger(path: Path | None = None) -> Ledger:
    return Ledger("case-1", path, clock=lambda: NOW)


def test_ledger_append_stamps_sequence_case_and_time() -> None:
    ledger = _ledger()

    ledger.append("case_opened", {"a": 1})
    second = ledger.append("step_started", {"step": "intake"})

    assert second == Event(
        seq=2,
        case_id="case-1",
        type="step_started",
        timestamp="2026-12-03T09:30:00+00:00",
        data={"step": "intake"},
    )


def test_ledger_events_cannot_be_reordered_removed_or_edited() -> None:
    ledger = _ledger()
    event = ledger.append("case_opened", {})

    with pytest.raises(ValidationError, match="frozen"):
        event.type = "case_closed"

    assert isinstance(ledger.events, tuple)


def test_ledger_unknown_event_type_rejected() -> None:
    with pytest.raises(ValidationError, match="type"):
        _ledger().append("fact_deleted", {})


def test_ledger_writes_one_json_line_per_event_as_it_grows(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "case-1.jsonl"
    ledger = _ledger(path)

    ledger.append("case_opened", {"a": 1})
    after_one = path.read_text().splitlines()
    ledger.append("case_closed", {"status": "decided"})
    after_two = path.read_text().splitlines()

    assert (len(after_one), len(after_two)) == (1, 2)
    assert after_two[0] == after_one[0]
    assert json.loads(after_two[1])["type"] == "case_closed"


def test_read_events_returns_what_the_ledger_wrote(tmp_path: Path) -> None:
    path = tmp_path / "case-1.jsonl"
    ledger = _ledger(path)
    ledger.append("case_opened", {"a": 1})
    ledger.append("case_closed", {"status": "decided"})

    assert read_events(path) == list(ledger.events)


def test_ledger_existing_file_is_never_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "case-1.jsonl"
    path.write_text("{}\n")

    with pytest.raises(LedgerError, match="already exists"):
        _ledger(path)

    assert path.read_text() == "{}\n"


def test_read_events_missing_file_fails_with_path(tmp_path: Path) -> None:
    with pytest.raises(LedgerError, match="absent.jsonl"):
        read_events(tmp_path / "absent.jsonl")
