"""The `run` command, on scripted model replies. No real model."""

from datetime import date
from pathlib import Path

import pytest

from casefile.cli import main
from casefile.ledger import read_events
from casefile.llm.fake import FakeLLM
from casefile.llm.port import LLMTimeout
from tests.scripted import APPLICATIONS, fake_from, raw_replies, scripted_llm

CASE = "APP-1001"
APPLICATION = str(APPLICATIONS / f"{CASE}.json")


def _run(tmp_path: Path, *extra: str, llm: FakeLLM | None = None) -> int:
    arguments = ["run", APPLICATION, "--runs-dir", str(tmp_path), *extra]
    return main(arguments, llm=llm or scripted_llm(CASE), sleep=lambda _: None)


def test_run_command_writes_the_ledger_named_after_the_case_and_exits_zero(tmp_path: Path) -> None:
    code = _run(tmp_path, "--as-of", "2026-12-03")

    events = read_events(tmp_path / f"{CASE}.jsonl")
    assert code == 0
    assert (events[0].type, events[0].case_id) == ("case_opened", CASE)
    assert [e.data["step"] for e in events if e.type == "step_completed"][:2] == [
        "intake",
        "enrichment",
    ]


def test_run_command_as_of_sets_the_date_the_case_is_evaluated_on(tmp_path: Path) -> None:
    _run(tmp_path, "--as-of", "2026-12-03")

    assert read_events(tmp_path / f"{CASE}.jsonl")[0].data["as_of"] == "2026-12-03"


def test_run_command_without_as_of_evaluates_the_case_as_of_today(tmp_path: Path) -> None:
    _run(tmp_path)

    assert read_events(tmp_path / f"{CASE}.jsonl")[0].data["as_of"] == date.today().isoformat()


def test_run_command_as_of_that_is_not_a_date_is_refused_before_anything_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        _run(tmp_path, "--as-of", "next tuesday")

    assert stopped.value.code == 2
    assert "--as-of" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_run_command_prints_each_step_and_where_the_ledger_is(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path, "--as-of", "2026-12-03")

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"CASE {CASE}   as of 2026-12-03"
    assert lines[1].split()[:4] == ["intake", "completed", "3,520", "tokens"]
    assert lines[2].split()[:4] == ["enrichment", "completed", "6,565", "tokens"]
    assert f"LEDGER {tmp_path / CASE}.jsonl" in lines


def test_run_command_never_replaces_the_ledger_of_an_earlier_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tmp_path)
    before = (tmp_path / f"{CASE}.jsonl").read_text()
    capsys.readouterr()

    code = _run(tmp_path)

    captured = capsys.readouterr()
    assert code == 2
    assert "already exists" in captured.err
    assert (tmp_path / f"{CASE}.jsonl").read_text() == before


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "cannot read application"),
        ("{not json", "cannot read application"),
        ("[1]", "object"),
    ],
    ids=["missing_file", "not_json", "not_an_object"],
)
def test_run_command_unreadable_application_exits_two_with_a_clear_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str | None, message: str
) -> None:
    path = tmp_path / "application.json"
    if content is not None:
        path.write_text(content)

    code = main(["run", str(path), "--runs-dir", str(tmp_path / "runs")], llm=FakeLLM({}))

    assert code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_run_command_model_error_on_every_attempt_refers_the_case_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(tmp_path, llm=FakeLLM({"intake": [LLMTimeout("no answer in 30 s")] * 4}))

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.splitlines()[-1].startswith("DECISION refer | no score | rules fired: R5")
    assert (tmp_path / f"{CASE}.jsonl").exists()


def test_run_command_without_a_client_reads_the_provider_from_the_env_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # delenv records the starting state, so whatever the .env file sets is undone afterwards.
    monkeypatch.delenv("CASEFILE_LLM_PROVIDER", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("CASEFILE_LLM_PROVIDER=carrier-pigeon\n")

    code = main(["run", APPLICATION, "--runs-dir", str(tmp_path / "runs")])

    assert code == 2
    assert "unknown provider 'carrier-pigeon'" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_run_command_last_line_is_the_decision_with_score_rules_and_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(tmp_path, "--as-of", "2026-12-03")

    last = capsys.readouterr().out.splitlines()[-1]
    assert code == 0
    assert (
        last == "DECISION approve | score 0.10, approve band | rules fired: none | status: decided"
    )


def test_run_command_decision_line_of_a_failed_step_names_the_rule_and_has_no_score(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    replies = raw_replies(CASE)
    replies["risk_scoring"] = [{"data": {"factors": []}}, {"data": {"factors": []}}]

    code = _run(tmp_path, llm=fake_from(replies))

    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    assert lines[3].split()[:2] == ["risk_scoring", "failed"]
    assert lines[-1] == (
        "DECISION refer | no score | rules fired: R5 | status: needs_human_review"
        " | risk_scoring failed: proposal rejected by the gatekeeper 2 times"
    )


def test_run_command_decision_line_lists_every_fired_rule_not_only_the_deciding_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    application = str(APPLICATIONS / "APP-1002.json")

    main(["run", application, "--runs-dir", str(tmp_path)], llm=scripted_llm("APP-1002"))

    last = capsys.readouterr().out.splitlines()[-1]
    assert (
        last == "DECISION deny | score 0.40, refer band | rules fired: K1, K2, R3 | status: decided"
    )
