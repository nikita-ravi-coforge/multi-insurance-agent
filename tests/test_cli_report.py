"""The `report` command: a readable cost and latency table from a directory of ledgers."""

import json
from pathlib import Path

import pytest
import yaml

from casefile.cli import main
from casefile.ledger import Ledger, open_case
from tests.builders import AS_OF
from tests.test_report import PRICING, _close, _ok, _step, full_case, short_case


@pytest.fixture
def prices(tmp_path: Path) -> Path:
    path = tmp_path / "prices.yaml"
    path.write_text(yaml.safe_dump(PRICING.model_dump(mode="json", exclude_none=True)))
    return path


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    """Two ledgers, written in the opposite order to their names."""
    directory = tmp_path / "runs"
    directory.mkdir()
    short_case("case-b", directory / "case-b.jsonl")
    full_case("case-a", directory / "case-a.jsonl")
    return directory


def _report(capsys: pytest.CaptureFixture[str], runs: Path, prices: Path, *extra: str) -> list[str]:
    assert main(["report", str(runs), "--pricing", str(prices), *extra]) == 0
    return capsys.readouterr().out.splitlines()


def _row(lines: list[str], first_word: str, after: str = "") -> list[str]:
    start = next(n for n, line in enumerate(lines) if line.startswith(after))
    return next(line.split() for line in lines[start:] if line.split()[:1] == [first_word])


def test_report_header_says_how_many_runs_from_where_and_which_prices(
    capsys: pytest.CaptureFixture[str], runs: Path, prices: Path
) -> None:
    lines = _report(capsys, runs, prices)

    assert lines[0].startswith(f"COST AND LATENCY   2 runs from {runs}")
    assert "prices checked 2026-12-03" in lines[1]
    assert "https://example.test/prices" in lines[1]


def test_report_lists_the_cases_in_file_name_order_with_decision_and_status(
    capsys: pytest.CaptureFixture[str], runs: Path, prices: Path
) -> None:
    lines = _report(capsys, runs, prices)

    assert [line.split() for line in lines if line.startswith("CASE ")] == [
        ["CASE", "case-a", "approve", "decided"],
        ["CASE", "case-b", "refer", "needs_human_review"],
    ]


def test_report_step_row_shows_model_calls_retries_attempts_tokens_cost_duration_and_share(
    capsys: pytest.CaptureFixture[str], runs: Path, prices: Path
) -> None:
    lines = _report(capsys, runs, prices)

    assert _row(lines, "recommendation") == [
        *["recommendation", "dear", "1", "1", "2"],
        *["2,000", "300", "$0.0260", "2,000", "ms", "20%"],
    ]
    assert _row(lines, "enrichment") == [
        *["enrichment", "cheap", "2", "0", "1"],
        *["5,000", "250", "$0.0055", "2,000", "ms", "20%"],
    ]


def test_report_step_answered_by_a_fallback_names_both_models(
    capsys: pytest.CaptureFixture[str], runs: Path, prices: Path
) -> None:
    lines = _report(capsys, runs, prices)

    row = next(n for n, line in enumerate(lines) if line.split()[:2] == ["risk_scoring", "dear"])
    assert lines[row + 1].strip() == "also called: cheap"


def test_report_case_total_row_and_slowest_step_line(
    capsys: pytest.CaptureFixture[str], runs: Path, prices: Path
) -> None:
    lines = _report(capsys, runs, prices)

    assert _row(lines, "total", after="CASE case-a") == [
        *["total", "6", "2", "12,000", "2,050", "$0.0395", "10,000", "ms", "100%"],
    ]
    assert "  slowest step: risk_scoring, 5,000 ms, 50% of the case" in lines


def test_report_scale_section_states_the_mean_its_run_count_and_both_volumes(
    capsys: pytest.CaptureFixture[str], runs: Path, prices: Path
) -> None:
    lines = _report(capsys, runs, prices)

    start = next(n for n, line in enumerate(lines) if line.startswith("SCALE"))
    # The mean cost is 0.02075: only its unambiguous digits are pinned.
    assert lines[start].startswith("SCALE   mean of 2 runs: $0.020")
    assert lines[start].endswith(" and 5.5 s per case")
    assert [line.split()[:6] for line in lines[start + 1 : start + 3]] == [
        ["1,000", "cases", "$20.75", "1.5", "h", "one"],
        ["10,000", "cases", "$207.50", "15.3", "h", "one"],
    ]


def test_report_mean_per_agent_section_has_one_row_per_agent_with_its_run_count(
    capsys: pytest.CaptureFixture[str], runs: Path, prices: Path
) -> None:
    lines = _report(capsys, runs, prices)

    assert _row(lines, "intake", after="MEAN PER AGENT") == [
        *["intake", "2", "1,000", "500", "$0.0020", "1,000", "ms"],
    ]
    assert _row(lines, "enrichment", after="MEAN PER AGENT")[:4] == [
        "enrichment",
        "2",
        "2,500",
        "125",
    ]
    assert _row(lines, "recommendation", after="MEAN PER AGENT")[1] == "1"


def test_report_with_a_model_that_has_no_price_prints_no_cost_instead_of_zero(
    capsys: pytest.CaptureFixture[str], runs: Path, tmp_path: Path
) -> None:
    only_cheap = tmp_path / "only-cheap.yaml"
    only_cheap.write_text(
        "checked_on: 2026-12-03\nsource_url: https://example.test/prices\n"
        "models:\n  cheap: {input_per_mtok: 1.0, output_per_mtok: 2.0}\n"
    )

    lines = _report(capsys, runs, only_cheap)

    assert _row(lines, "recommendation")[7] == "n/a"
    assert _row(lines, "total", after="CASE case-a")[5] == "n/a"
    assert "  cost is the mean of the 1 run in which every model had a price" in lines


def test_report_lines_fit_the_screenshot_width(
    capsys: pytest.CaptureFixture[str], runs: Path, prices: Path
) -> None:
    # The first line holds the directory as given, which is as long as the caller made it.
    assert max(len(line) for line in _report(capsys, runs, prices)[1:]) <= 108


def test_report_json_prints_the_same_numbers_as_data(
    capsys: pytest.CaptureFixture[str], runs: Path, prices: Path
) -> None:
    data = json.loads("\n".join(_report(capsys, runs, prices, "--json")))

    assert (data["runs"], data["priced_runs"]) == (2, 2)
    assert data["cases"][0]["cost_usd"] == pytest.approx(0.0395)
    assert [scale["cases"] for scale in data["scale"]] == [1_000, 10_000]


def test_report_reads_only_ledger_files_directly_inside_the_directory(
    capsys: pytest.CaptureFixture[str], runs: Path, prices: Path
) -> None:
    (runs / "notes.txt").write_text("not a ledger")
    (runs / "older").mkdir()
    full_case("case-z", runs / "older" / "case-z.jsonl")

    lines = _report(capsys, runs, prices)

    assert lines[0].startswith("COST AND LATENCY   2 runs")


@pytest.mark.parametrize("make", [False, True], ids=["no such directory", "no ledgers in it"])
def test_report_with_nothing_to_read_exits_two_and_says_so(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, prices: Path, make: bool
) -> None:
    empty = tmp_path / "empty"
    if make:
        empty.mkdir()

    code = main(["report", str(empty), "--pricing", str(prices)])

    assert code == 2
    assert f"no ledger files (*.jsonl) in {empty}" in capsys.readouterr().err


def test_report_with_a_price_file_it_cannot_use_exits_two(
    capsys: pytest.CaptureFixture[str], runs: Path, tmp_path: Path
) -> None:
    code = main(["report", str(runs), "--pricing", str(tmp_path / "missing.yaml")])

    assert code == 2
    assert "missing.yaml" in capsys.readouterr().err


def test_report_without_pricing_option_uses_the_repository_price_file(
    capsys: pytest.CaptureFixture[str], runs: Path
) -> None:
    assert main(["report", str(runs)]) == 0

    assert "https://platform.claude.com" in capsys.readouterr().out.splitlines()[1]


def test_report_shows_reasoning_tokens_under_the_step_only_when_a_call_reported_them(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, prices: Path
) -> None:
    directory = tmp_path / "reasoned"
    directory.mkdir()
    ledger = Ledger("case-r", directory / "case-r.jsonl")
    open_case(ledger, {"business_name": "Test Co"}, AS_OF, "test-version")
    _step(ledger, "intake", [_ok("cheap", 1_000, 500)], 1_000)
    _step(ledger, "risk_scoring", [_ok("dear", 1_000, 500) | {"reasoning_tokens": 120}], 1_000)
    _close(ledger, "approve", "decided")

    lines = _report(capsys, directory, prices)

    row = next(n for n, line in enumerate(lines) if line.split()[:1] == ["risk_scoring"])
    assert lines[row + 1].strip() == "reasoning: 120 of the 500 output tokens"
    assert sum("reasoning:" in line for line in lines) == 1
