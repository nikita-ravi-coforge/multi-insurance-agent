"""The readable trace and the `trace` command."""

import json
from pathlib import Path

import pytest

from casefile.cli import main
from casefile.ledger import read_events
from casefile.llm.fake import FaultInjector, parse_fault
from casefile.llm.resilient import Resilient, Route
from casefile.pipeline import run_case, run_step
from casefile.rulebook import Rulebook
from casefile.tracing import attempt_lines, render_trace, trace_entries
from tests.builders import AS_OF, REPO_ROOT, an_intake_proposal, an_open_ledger
from tests.scripted import (
    application,
    fake_from,
    raw_replies,
    repository_lookups,
    scripted_llm,
)
from tests.test_pipeline_step import ScriptedAgent, _tracer

CASE = "APP-1001"


@pytest.fixture
def ledger_path(rulebook: Rulebook, tmp_path: Path) -> Path:
    path = tmp_path / f"{CASE}.jsonl"
    run_case(
        application(CASE),
        llm=scripted_llm(CASE),
        lookups=repository_lookups(rulebook),
        rulebook=rulebook,
        as_of=AS_OF,
        ledger_path=path,
        timer=lambda: 0.0,
    )
    return path


def _text(path: Path) -> str:
    return render_trace(read_events(path))


def test_render_trace_starts_with_the_case_its_date_and_the_rulebook_version(
    ledger_path: Path, rulebook: Rulebook
) -> None:
    first = _text(ledger_path).splitlines()[0]

    assert first == f"CASE {CASE}   as of 2026-12-03   rulebook {rulebook.rulebook_version}"


def test_render_trace_heads_each_step_with_its_number_name_agent_and_status(
    ledger_path: Path,
) -> None:
    lines = _text(ledger_path).splitlines()

    assert "STEP 1  intake  (intake_agent)  completed" in lines
    assert "STEP 2  enrichment  (enrichment_agent)  completed" in lines


def test_render_trace_shows_tokens_duration_model_calls_and_retries_of_a_step(
    ledger_path: Path,
) -> None:
    text = _text(ledger_path)

    assert "  tokens    6,565 total = 6,310 in + 255 out" in text
    assert "  took      0 ms, 3 model calls (scripted-fast), 0 retries" in text


def test_render_trace_shows_the_same_fact_row_in_intake_output_and_enrichment_input(
    ledger_path: Path,
) -> None:
    lines = _text(ledger_path).splitlines()

    rows = [line.split() for line in lines if line.split()[:2] == ["f-004", "address.street"]]
    assert (
        rows
        == [["f-004", "address.street", "14", "Alder", "Street", "self_reported", "application"]]
        * 2
    )


def test_render_trace_lines_fit_a_screenshot(ledger_path: Path) -> None:
    assert max(len(line) for line in _text(ledger_path).splitlines()) <= 110


def test_render_trace_of_a_failed_step_lists_its_errors_and_no_output(rulebook: Rulebook) -> None:
    ledger = an_open_ledger()
    bad = an_intake_proposal({"business_type": "florist"})
    run_step("intake", ScriptedAgent(bad, bad), ledger=ledger, rulebook=rulebook, tracer=_tracer())

    text = render_trace(ledger.events)

    assert "STEP 1  intake  (intake_agent)  failed" in text
    assert "  OUTPUT    none: nothing was committed" in text
    assert "    - attempt 2 rejected by the gatekeeper: " in text
    assert "    - step failed: proposal rejected by the gatekeeper 2 times" in text


def test_trace_command_prints_the_readable_trace(
    ledger_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["trace", str(ledger_path)])

    assert code == 0
    assert capsys.readouterr().out.rstrip("\n") == _text(ledger_path)


def test_trace_command_with_json_prints_the_entries_in_the_course_format(
    ledger_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["trace", str(ledger_path), "--json"])

    printed = json.loads(capsys.readouterr().out)
    expected = [e.model_dump(mode="json") for e in trace_entries(read_events(ledger_path))]
    assert (code, printed) == (0, expected)


def test_trace_command_on_a_missing_ledger_exits_non_zero_with_a_clear_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["trace", str(tmp_path / "nothing.jsonl")])

    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert "cannot read ledger" in captured.err


def test_render_trace_keeps_a_long_label_apart_from_its_value(ledger_path: Path) -> None:
    lines = _text(ledger_path).splitlines()

    assert "    proposed injection_flagged  false" in lines
    assert "    proposed conflicting_fields  none" in lines


def test_render_trace_lists_small_records_by_name_on_wrapped_lines(ledger_path: Path) -> None:
    lines = _text(ledger_path).splitlines()

    start = next(n for n, line in enumerate(lines) if line.startswith("    fields "))
    assert lines[start].startswith(
        "    fields              16 items: business_name, business_type,"
    )
    assert not any(line.lstrip().startswith('{"name"') for line in lines)


def test_render_trace_shows_the_score_and_band_code_computed_for_risk_scoring(
    ledger_path: Path,
) -> None:
    lines = _text(ledger_path).splitlines()

    start = lines.index("STEP 3  risk_scoring  (risk_scoring_agent)  completed")
    assert "    score               0.1" in lines[start:]
    assert "    band                approve" in lines[start:]


def test_render_trace_ends_with_the_rules_code_fired_the_decision_and_the_status(
    ledger_path: Path,
) -> None:
    lines = _text(ledger_path).splitlines()

    assert lines[-5:-1] == [
        "RULES FIRED BY CODE   none",
        "DECISION   approve   (code: approve, agent proposed: approve)   score 0.10, approve band",
        "STATUS     decided",
        "=" * 108,
    ]
    assert lines[-1].startswith("TOTAL  4 steps   ")


def test_render_trace_lists_each_fired_rule_with_its_kind_and_description(
    rulebook: Rulebook,
) -> None:
    replies = raw_replies(CASE)
    replies["risk_scoring"] = [{"data": {"factors": []}}, {"data": {"factors": []}}]
    outcome = run_case(
        application(CASE),
        llm=fake_from(replies),
        lookups=repository_lookups(rulebook),
        rulebook=rulebook,
        as_of=AS_OF,
    )

    lines = render_trace(outcome.events).splitlines()

    assert lines[-6:-2] == [
        "RULES FIRED BY CODE",
        "  R5  refer     A pipeline step failed after its retries.",
        "DECISION   refer   (code: refer, agent proposed: nothing)   no score",
        "STATUS     needs_human_review",
    ]


def test_render_trace_of_a_retried_step_lists_each_attempt_with_its_error_and_wait(
    rulebook: Rulebook,
) -> None:
    replies = raw_replies(CASE)
    route = Route(fake_from(replies), {"fast": "model-fast", "strong": "model-strong"})
    faulty = Route(FaultInjector(route.client, parse_fault("risk_scoring:timeout:1")), route.models)
    client = Resilient(faulty, max_retries=2, sleep=lambda _: None, timer=lambda: 0.0)
    outcome = run_case(
        application(CASE),
        llm=client,
        lookups=repository_lookups(rulebook),
        rulebook=rulebook,
        as_of=AS_OF,
        timer=lambda: 0.0,
    )

    lines = render_trace(outcome.events).splitlines()

    start = lines.index("STEP 3  risk_scoring  (risk_scoring_agent)  completed")
    assert lines[start + 2] == (
        "  took      0 ms, 2 model calls (model-strong, scripted-strong), 1 retries"
    )
    assert lines[start + 4 : start + 7] == [
        "  ATTEMPTS  every model call of this step, in order",
        "    1  primary  - model-strong    attempt 1  waited     0 ms  failed  "
        "LLMTimeout: injected timeout",
        "    2  primary  - scripted-strong attempt 2  waited   500 ms  ok      3,600 in + 110 out",
    ]


# --- Attempt lines: which vendor, in aligned columns --------------------------------------


def _fallback_run(rulebook: Rulebook, fault: str) -> list[str]:
    """APP-1001 with the primary on vendor-a and a fallback on a vendor with long names."""
    model = fake_from(raw_replies(CASE))
    injected = parse_fault(fault)
    primary = Route(
        FaultInjector(model, injected), {"fast": "a-fast", "strong": "a-strong"}, "vendor-a"
    )
    spare = {"fast": "b-fast", "strong": "b-strong"}
    fallback = Route(FaultInjector(model, injected), spare, "vendor-b-compatible")
    client = Resilient(primary, fallback, max_retries=2, sleep=lambda _: None, timer=lambda: 0.0)
    outcome = run_case(
        application(CASE),
        llm=client,
        lookups=repository_lookups(rulebook),
        rulebook=rulebook,
        as_of=AS_OF,
        timer=lambda: 0.0,
    )
    lines = render_trace(outcome.events).splitlines()
    start = next(n for n, line in enumerate(lines) if line.startswith("  ATTEMPTS"))
    return lines[start + 1 : start + 5]


def test_render_trace_attempt_lines_show_the_provider_next_to_the_model(
    rulebook: Rulebook,
) -> None:
    lines = _fallback_run(rulebook, "risk_scoring:timeout:3")

    assert [line.split()[1:4] for line in lines] == [
        *[["primary", "vendor-a", "a-strong"]] * 3,
        ["fallback", "vendor-b-compatible", "scripted-strong"],
    ]


def test_render_trace_attempt_lines_keep_their_columns_aligned_across_vendors(
    rulebook: Rulebook,
) -> None:
    lines = _fallback_run(rulebook, "risk_scoring:timeout:3")

    assert len({line.index(" attempt ") for line in lines}) == 1
    assert len({line.index(" waited ") for line in lines}) == 1
    assert len({line.index("vendor-") for line in lines}) == 1


def test_render_trace_attempt_line_too_long_for_the_width_keeps_the_error_type(
    rulebook: Rulebook,
) -> None:
    lines = _fallback_run(rulebook, "risk_scoring:malformed_reply")

    assert max(len(line) for line in lines) <= 108
    assert all("  failed  LLMBadReply" in line for line in lines)


def test_render_trace_attempt_line_from_a_ledger_without_providers_shows_a_dash() -> None:
    entry = trace_entries(read_events(REPO_ROOT / "docs/evidence/drills/phase5-b/APP-1004.jsonl"))[
        2
    ]

    lines = attempt_lines(entry)[1:]

    assert [line.split()[1:3] for line in lines][0] == ["primary", "-"]
    assert len({line.index(" attempt ") for line in lines}) == 1


# --- Reasoning tokens in the trace ------------------------------------------------------


def _step_trace(calls: list[dict[str, object]]) -> list[str]:
    ledger = an_open_ledger()
    entry = {"step": "risk_scoring", "agent": "risk_scoring_agent"}
    ledger.append("step_started", entry | {"input": {}})
    tokens = {"input": 1_000, "output": 500, "total": 1_500}
    end = {"attempts": 1, "duration_ms": 10, "tokens_used": tokens, "model_calls": calls}
    ledger.append("step_completed", entry | end)
    return render_trace(ledger.events).splitlines()


def test_render_trace_token_line_says_how_much_of_the_output_was_reasoning() -> None:
    call = {"model": "m", "input_tokens": 1_000, "output_tokens": 500, "reasoning_tokens": 120}

    lines = _step_trace([call])

    assert "  tokens    1,500 total = 1,000 in + 500 out (120 of the output is reasoning)" in lines


def test_render_trace_token_line_shows_a_reported_zero() -> None:
    call = {"model": "m", "input_tokens": 1_000, "output_tokens": 500, "reasoning_tokens": 0}

    assert any(line.endswith("(0 of the output is reasoning)") for line in _step_trace([call]))


def test_render_trace_token_line_says_nothing_about_reasoning_when_none_was_reported() -> None:
    call = {"model": "m", "input_tokens": 1_000, "output_tokens": 500}

    assert "  tokens    1,500 total = 1,000 in + 500 out" in _step_trace([call])


def test_render_trace_ok_attempt_line_too_long_for_the_width_shows_total_tokens_uncut() -> None:
    # Recorded shape: a dated model id from the fallback vendor made this line 113 wide.
    failed = {"model": "a-strong-model-xx", "role": "primary", "provider": "vendor-a"}
    failed |= {"attempt": 1, "waited_ms": 0, "error": "LLMTimeout: injected timeout"}
    answered = {"model": "b-strong-2026-07-09-long", "role": "fallback", "attempt": 2}
    answered |= {"provider": "vendor-compatible", "waited_ms": 0}  # 17 wide, as recorded
    answered |= {"input_tokens": 2_330, "output_tokens": 131}

    lines = _step_trace([failed, answered])

    line = next(line for line in lines if " fallback " in line)
    assert line.endswith("  ok      2,461 tokens")
    assert len(line) <= 108
    assert "..." not in line
