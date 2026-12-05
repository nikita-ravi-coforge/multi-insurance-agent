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


# --- Everything fails: the case goes to a person ----------------------------------------


def test_run_with_every_attempt_failing_exits_zero_with_a_referral_and_no_score(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, waits = _run(tmp_path, "--inject-fault", "risk_scoring:timeout")

    captured = capsys.readouterr()
    last = captured.out.splitlines()[-1]
    assert (code, waits, captured.err) == (0, [0.5, 1.0], "")
    assert last.startswith(
        "DECISION refer | no score | rules fired: R5 | status: needs_human_review | "
    )


def test_run_with_every_attempt_failing_ends_with_the_attempts_counted_per_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, "--inject-fault", "risk_scoring:timeout")

    last = capsys.readouterr().out.splitlines()[-1]
    calls = _calls(tmp_path, "risk_scoring")
    primary, fallback = calls[0]["model"], calls[-1]["model"]
    assert [call["role"] for call in calls] == ["primary", "primary", "primary", "fallback"]
    assert last.endswith(
        f"| risk_scoring failed after 4 attempts (3 on {primary}, 1 on fallback {fallback})"
    )


def test_run_with_every_attempt_failing_lists_the_failed_step_and_skips_the_next(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, "--inject-fault", "risk_scoring:timeout")

    out = capsys.readouterr().out
    steps = [line.split()[:2] for line in out.splitlines() if line.startswith("  ")]
    assert ["risk_scoring", "failed"] in steps
    assert not any(step[0] == "recommendation" for step in steps)


def test_trace_of_a_failed_step_says_why_and_shows_no_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, "--inject-fault", "risk_scoring:timeout")
    capsys.readouterr()

    main(["trace", str(tmp_path / f"{CASE}.jsonl")])

    trace = capsys.readouterr().out
    calls = _calls(tmp_path, "risk_scoring")
    counted = f"(3 on {calls[0]['model']}, 1 on fallback {calls[-1]['model']})"
    assert "step failed: LLMTimeout: injected timeout; failed after 4 attempts" in trace
    assert counted in " ".join(trace.split())
    assert max(len(line) for line in trace.splitlines()) <= 108
    assert "DECISION   refer" in trace
    assert "STATUS     needs_human_review" in trace
    assert "no score" in trace


# --- A request the provider rejects: a configuration error ------------------------------


@pytest.fixture
def same_provider_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fallback on the primary's own provider: the other tier's model."""
    for name in ("CASEFILE_FALLBACK_MODEL_FAST", "CASEFILE_FALLBACK_MODEL_STRONG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CASEFILE_FALLBACK_PROVIDER", "anthropic")
    monkeypatch.setenv("CASEFILE_FALLBACK_MODEL_FAST", "spare-fast")
    monkeypatch.setenv("CASEFILE_FALLBACK_MODEL_STRONG", "spare-strong")


@pytest.mark.usefixtures("same_provider_fallback")
def test_run_with_a_rejected_request_and_a_same_provider_fallback_makes_one_attempt_only(
    tmp_path: Path,
) -> None:
    _, waits = _run(tmp_path, "--inject-fault", "risk_scoring:rejected")

    calls = _calls(tmp_path, "risk_scoring")
    assert waits == []
    assert [(call["role"], call["attempt"]) for call in calls] == [("primary", 1)]
    assert calls[0]["error"] == "LLMRequestRejected: injected rejected"


def test_run_with_a_rejected_request_is_never_retried_but_the_other_provider_gets_its_attempt(
    tmp_path: Path,
) -> None:
    # The repository default puts the fallback on another provider, which has its own
    # key and model ids and may still answer. Here the drill rejects that attempt too.
    _, waits = _run(tmp_path, "--inject-fault", "risk_scoring:rejected")

    calls = _calls(tmp_path, "risk_scoring")
    assert waits == []
    assert [(call["role"], call["attempt"]) for call in calls] == [("primary", 1), ("fallback", 2)]
    assert {call["error"] for call in calls} == {"LLMRequestRejected: injected rejected"}


def test_run_with_a_rejected_request_refers_the_case_and_exits_three(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = _run(tmp_path, "--inject-fault", "risk_scoring:rejected")

    last = capsys.readouterr().out.splitlines()[-1]
    failed = next(e.data for e in _events(tmp_path) if e.type == "step_failed")
    primary, fallback = (call["model"] for call in failed["model_calls"])
    assert code == 3
    assert failed["kind"] == "configuration"
    assert last.startswith(
        "DECISION refer | no score | rules fired: R5 | status: needs_human_review"
    )
    assert last.endswith(
        f"| risk_scoring failed after 2 attempts (1 on {primary}, 1 on fallback {fallback})"
    )


def test_run_with_a_rejected_request_says_on_stderr_that_the_configuration_is_wrong(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, "--inject-fault", "risk_scoring:rejected")

    err = capsys.readouterr().err
    assert err.startswith(
        "configuration error: the primary provider (anthropic) rejected the risk_scoring request"
    )
    assert "LLMRequestRejected: injected rejected" in err
    assert "It was not retried" in err
    assert ".env" in err


def test_run_with_an_ordinary_failure_does_not_report_a_configuration_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = _run(tmp_path, "--inject-fault", "risk_scoring:server_error")

    assert (code, capsys.readouterr().err) == (0, "")


# --- The primary rejects the request, the other vendor answers: never quietly -------------

REJECTED_ONCE = ("--inject-fault", "risk_scoring:rejected:1")


def test_run_with_the_primary_rejecting_the_request_completes_the_case_on_the_fallback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, *REJECTED_ONCE)

    calls = _calls(tmp_path, "risk_scoring")
    last = capsys.readouterr().out.splitlines()[-1]
    assert [(call["role"], "error" in call) for call in calls] == [
        ("primary", True),
        ("fallback", False),
    ]
    assert [e.type for e in _events(tmp_path)].count("step_failed") == 0
    assert last.startswith("DECISION approve | score 0.03, approve band | rules fired: none")


def test_run_with_the_primary_rejecting_the_request_exits_three_although_the_case_completed(
    tmp_path: Path,
) -> None:
    code, _ = _run(tmp_path, *REJECTED_ONCE)

    assert code == 3


def test_run_with_the_primary_rejecting_the_request_names_the_variables_to_check_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, *REJECTED_ONCE)

    err = capsys.readouterr().err
    assert err.startswith(
        "configuration error: the primary provider (anthropic) rejected the risk_scoring request"
    )
    assert "LLMRequestRejected: injected rejected" in err
    assert "ANTHROPIC_API_KEY, CASEFILE_MODEL_FAST, CASEFILE_MODEL_STRONG" in err
    assert "The fallback answered, so the case was completed." in err
    assert "referred" not in err
    assert err.count("configuration error:") == 1


def test_run_with_the_primary_rejecting_the_request_shows_it_on_the_attempt_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, *REJECTED_ONCE)

    lines = capsys.readouterr().out.splitlines()
    step = next(n for n, line in enumerate(lines) if line.split()[:1] == ["risk_scoring"])
    assert lines[step + 1].split()[:3] == ["1", "primary", "anthropic"]
    assert "  failed  LLMRequestRejected" in lines[step + 1]
    assert lines[step + 2].split()[1:3] == ["fallback", "openai_compatible"]
    assert "  ok  " in lines[step + 2]


def test_trace_of_a_step_the_fallback_completed_lists_the_rejection_under_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, *REJECTED_ONCE)
    capsys.readouterr()

    main(["trace", str(tmp_path / f"{CASE}.jsonl")])

    lines = capsys.readouterr().out.splitlines()
    start = lines.index("STEP 3  risk_scoring  (risk_scoring_agent)  completed")
    end = next(n for n in range(start, len(lines)) if lines[n].startswith("STEP 4"))
    block = lines[start:end]
    assert "  ERRORS" in block
    assert "    - model call 1 failed: LLMRequestRejected: injected rejected" in block


def test_run_with_both_vendors_rejecting_reports_each_with_its_own_variables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = _run(tmp_path, "--inject-fault", "risk_scoring:rejected")

    captured = capsys.readouterr()
    assert code == 3
    assert captured.err.count("configuration error:") == 2
    assert (
        "the fallback provider (openai_compatible) rejected the risk_scoring request"
        in captured.err
    )
    assert (
        "OPENAI_API_KEY, CASEFILE_FALLBACK_MODEL_FAST, CASEFILE_FALLBACK_MODEL_STRONG"
        in captured.err
    )
    assert "CASEFILE_FALLBACK_BASE_URL" in captured.err
    assert captured.err.count("The case was referred for human review.") == 2
    assert "rules fired: R5" in captured.out.splitlines()[-1]


def test_run_with_the_same_request_rejected_in_two_steps_reports_the_provider_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Enrichment makes several model calls; a wrong key fails each the same way.
    _run(tmp_path, "--inject-fault", "enrichment:rejected:2")

    assert capsys.readouterr().err.count("configuration error:") <= 2
