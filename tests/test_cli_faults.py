"""The `run` command with a fault injected from outside. Scripted model, fake clock."""

from pathlib import Path

import pytest

from casefile.cli import main
from casefile.ledger import Event, read_events
from tests.scripted import APPLICATIONS, scripted_llm

CASE = "APP-1004"
APPLICATION = str(APPLICATIONS / f"{CASE}.json")


def _run(tmp_path: Path, *extra: str) -> tuple[int, list[float]]:
    waits: list[float] = []
    arguments = ["run", APPLICATION, "--as-of", "2026-12-03", "--runs-dir", str(tmp_path), *extra]
    return main(arguments, llm=scripted_llm(CASE), sleep=waits.append), waits


def _events(tmp_path: Path) -> list[Event]:
    return read_events(tmp_path / f"{CASE}.jsonl")


def _calls(tmp_path: Path, step: str) -> list[dict[str, object]]:
    ends = [e for e in _events(tmp_path) if e.type in ("step_completed", "step_failed")]
    return next(e.data["model_calls"] for e in ends if e.data["step"] == step)


def test_run_without_a_fault_makes_one_attempt_per_model_call_and_never_waits(
    tmp_path: Path,
) -> None:
    code, waits = _run(tmp_path)

    assert (code, waits) == (0, [])
    assert [call["attempt"] for call in _calls(tmp_path, "risk_scoring")] == [1]


def test_run_with_one_injected_timeout_retries_once_and_the_step_completes(
    tmp_path: Path,
) -> None:
    code, waits = _run(tmp_path, "--inject-fault", "risk_scoring:timeout:1")

    calls = _calls(tmp_path, "risk_scoring")
    assert (code, waits) == (0, [0.5])
    assert [(call["attempt"], call.get("error")) for call in calls] == [
        (1, "LLMTimeout: injected timeout"),
        (2, None),
    ]
    assert [e.type for e in _events(tmp_path)].count("step_failed") == 0


def test_run_with_one_injected_timeout_reaches_the_same_decision_as_without(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path / "clean")
    clean = capsys.readouterr().out.splitlines()[-1]

    _run(tmp_path / "faulty", "--inject-fault", "risk_scoring:timeout:1")

    assert capsys.readouterr().out.splitlines()[-1] == clean
    assert clean.startswith("DECISION approve | score 0.03, approve band | rules fired: none")


def test_run_with_a_retry_prints_each_attempt_under_its_step(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, "--inject-fault", "risk_scoring:timeout:1")

    lines = capsys.readouterr().out.splitlines()
    step = next(n for n, line in enumerate(lines) if line.split()[:1] == ["risk_scoring"])
    assert [line.split()[:2] for line in lines[1 : step + 1]] == [
        ["intake", "completed"],
        ["enrichment", "completed"],
        ["risk_scoring", "completed"],
    ]
    assert "attempt 1  waited     0 ms  failed  LLMTimeout: injected timeout" in lines[step + 1]
    assert "attempt 2  waited   500 ms  ok" in lines[step + 2]


def test_run_with_a_fault_it_cannot_read_exits_two_before_anything_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = _run(tmp_path, "--inject-fault", "risk_scoring:meteor")

    assert code == 2
    assert "unknown fault kind 'meteor'" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_run_with_the_primary_out_of_retries_completes_the_step_on_the_fallback(
    tmp_path: Path,
) -> None:
    code, waits = _run(tmp_path, "--inject-fault", "risk_scoring:timeout:3")

    calls = _calls(tmp_path, "risk_scoring")
    assert (code, waits) == (0, [0.5, 1.0])
    assert [(call["role"], call["attempt"], "error" in call) for call in calls] == [
        ("primary", 1, True),
        ("primary", 2, True),
        ("primary", 3, True),
        ("fallback", 4, False),
    ]
    assert [e.type for e in _events(tmp_path)].count("step_failed") == 0


def test_run_on_the_fallback_prints_which_model_answered_and_keeps_the_decision(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, "--inject-fault", "risk_scoring:timeout:3")

    lines = capsys.readouterr().out.splitlines()
    answered = next(line for line in lines if "attempt 4" in line)
    assert answered.split()[:2] == ["4", "fallback"]
    assert "ok" in answered.split()
    assert lines[-1].startswith("DECISION approve | score 0.03, approve band")


def test_run_prints_the_wait_before_every_attempt_including_the_failed_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, "--inject-fault", "risk_scoring:timeout:3")

    lines = [line for line in capsys.readouterr().out.splitlines() if " attempt " in line]
    assert [line.split("waited")[1].split()[:3] for line in lines] == [
        ["0", "ms", "failed"],
        ["500", "ms", "failed"],
        ["1,000", "ms", "failed"],
        ["0", "ms", "ok"],
    ]
