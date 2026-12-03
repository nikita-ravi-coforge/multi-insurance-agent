"""Trace entries in the course format, rebuilt from ledger events."""

from collections.abc import Sequence

from casefile.agents.intake import intake_agent
from casefile.llm.fake import FakeLLM
from casefile.llm.port import LLMTimeout
from casefile.llm.resilient import Resilient, Route
from casefile.pipeline import run_case, run_step
from casefile.rulebook import Rulebook
from casefile.schemas import IntakeProposal, IntakeView
from casefile.tracing import TraceEntry, Tracer, trace_entries
from tests.builders import AS_OF, an_intake_proposal, an_open_ledger
from tests.scripted import application, repository_lookups, scripted_llm
from tests.test_pipeline_step import ScriptedAgent, _tracer

BAD = an_intake_proposal({"year_built": "nineteen ninety"})
ALSO_BAD = an_intake_proposal({"business_type": "florist"})


def _entries(rulebook: Rulebook) -> list[TraceEntry]:
    outcome = run_case(
        application("APP-1001"),
        llm=scripted_llm("APP-1001"),
        lookups=repository_lookups(rulebook),
        rulebook=rulebook,
        as_of=AS_OF,
    )
    return trace_entries(outcome.events)


def test_trace_entries_has_one_entry_per_agent_step_in_run_order(rulebook: Rulebook) -> None:
    entries = _entries(rulebook)

    assert [(e.step, e.agent) for e in entries[:2]] == [
        ("intake", "intake_agent"),
        ("enrichment", "enrichment_agent"),
    ]


def test_trace_entry_has_every_field_of_the_course_format(rulebook: Rulebook) -> None:
    entry = _entries(rulebook)[0]

    assert set(TraceEntry.model_fields) >= {
        "step",
        "agent",
        "input",
        "output",
        "duration_ms",
        "tokens_used",
        "timestamp",
        "errors",
        "retries",
    }
    assert entry.input["application"]["year_built"] == application("APP-1001")["year_built"]
    assert [fact["fact_id"] for fact in entry.output["facts"]][:2] == ["f-001", "f-002"]
    assert entry.tokens_used == {"input": 3080, "output": 440, "total": 3520}
    assert (entry.errors, entry.retries, entry.status) == ([], 0, "completed")
    assert entry.duration_ms >= 0


def test_trace_entry_timestamp_is_when_the_step_started(rulebook: Rulebook) -> None:
    ledger = an_open_ledger()
    run_step(
        "intake",
        ScriptedAgent(an_intake_proposal()),
        ledger=ledger,
        rulebook=rulebook,
        tracer=_tracer(),
    )

    assert trace_entries(ledger.events)[0].timestamp == ledger.events[1].timestamp


def test_trace_entry_after_one_rejection_shows_one_retry_and_the_reasons(
    rulebook: Rulebook,
) -> None:
    ledger = an_open_ledger()
    agent = ScriptedAgent(BAD, an_intake_proposal())
    run_step("intake", agent, ledger=ledger, rulebook=rulebook, tracer=_tracer())

    entry = trace_entries(ledger.events)[0]

    assert (entry.retries, entry.status) == (1, "completed")
    assert len(entry.errors) == 1
    assert entry.errors[0].startswith("attempt 1 rejected by the gatekeeper: ")
    assert "year_built" in entry.errors[0]
    assert entry.output is not None


def test_trace_entry_of_a_failed_step_has_no_output_and_every_error(rulebook: Rulebook) -> None:
    ledger = an_open_ledger()
    run_step(
        "intake",
        ScriptedAgent(BAD, ALSO_BAD),
        ledger=ledger,
        rulebook=rulebook,
        tracer=_tracer(0, 0.4),
    )

    entry = trace_entries(ledger.events)[0]

    assert (entry.output, entry.status, entry.retries, entry.duration_ms) == (
        None,
        "failed",
        1,
        400,
    )
    assert [error.split(":")[0] for error in entry.errors] == [
        "attempt 1 rejected by the gatekeeper",
        "attempt 2 rejected by the gatekeeper",
        "step failed",
    ]


def test_trace_entry_lists_a_failed_model_call_among_the_errors(rulebook: Rulebook) -> None:
    ledger = an_open_ledger()
    events = list(ledger.events)
    run_step(
        "intake",
        ScriptedAgent(an_intake_proposal()),
        ledger=ledger,
        rulebook=rulebook,
        tracer=_tracer(),
    )
    done = ledger.events[-1]
    calls = [{"error": "LLMTimeout: too slow", "duration_ms": 30000}]
    patched = done.model_copy(update={"data": done.data | {"model_calls": calls}})

    entry = trace_entries([*events, *ledger.events[1:-1], patched])[0]

    assert entry.errors == ["model call 1 failed: LLMTimeout: too slow"]


def _retried_step(rulebook: Rulebook, *script: object) -> TraceEntry:
    """Intake on a retrying client whose model follows the script."""
    ledger = an_open_ledger()
    route = Route(FakeLLM({"intake": list(script)}), {"fast": "model-fast"})
    client = Resilient(route, max_retries=2, sleep=lambda _: None, timer=lambda: 0.0)
    tracer = Tracer(client, timer=lambda: 0.0)

    def agent(view: IntakeView, feedback: Sequence[str]) -> IntakeProposal:
        return intake_agent(view, llm=tracer, feedback=feedback)

    run_step("intake", agent, ledger=ledger, rulebook=rulebook, tracer=tracer)
    return trace_entries(ledger.events)[0]


def test_trace_entry_counts_a_model_retry_and_lists_its_error(rulebook: Rulebook) -> None:
    good = an_intake_proposal().model_dump(mode="json")

    entry = _retried_step(rulebook, LLMTimeout("no answer"), good)

    assert (entry.status, entry.retries) == ("completed", 1)
    assert entry.errors == ["model call 1 failed: LLMTimeout: no answer"]
    assert [call["attempt"] for call in entry.model_calls] == [1, 2]
