import json
from pathlib import Path
from typing import Any

import pytest

from casefile.agents.enrichment import enrichment_agent
from casefile.gatekeeper import submit
from casefile.ledger import Ledger, project
from casefile.llm.fake import FakeLLM
from casefile.llm.port import LLMRequest, Message, ToolCall, ToolSpec
from casefile.llm.routing import tier_for
from casefile.lookups import Lookups
from casefile.prompts import load_prompt, user_message
from casefile.rulebook import Rulebook
from casefile.schemas import (
    MAX_LOOKUP_CALLS,
    EnrichmentFindings,
    EnrichmentProposal,
    EnrichmentView,
    LookupResult,
)
from casefile.views import enrichment_view
from tests.builders import AS_OF, CLEAN_LOOKUPS, a_case_after_intake

# The address `a_case_after_intake` states, and registry data that agrees with it.
STREET_AND_ZIP = {"street": "1 Test Street", "zip": "00001"}
ZIP = {"zip": "00001"}
REGISTRY = {
    "year_built": 2003,
    "construction_type": "masonry",
    "has_sprinklers": True,
    "kitchen_suppression": False,
    "last_inspection": {"date": "2026-04-30", "result": "pass", "open_violations": 0},
}
NO_CONFLICTS = {"conflicting_fields": []}
PROPERTY_CALL = ToolCall(id="c1", name="property_record", arguments=STREET_AND_ZIP)
CLAIMS_CALL = ToolCall(id="c2", name="claims_history", arguments=STREET_AND_ZIP)
HAZARD_CALL = ToolCall(id="c3", name="location_hazard", arguments=ZIP)
THREE_LOOKUPS = [
    LookupResult(
        tool="property_record",
        arguments=STREET_AND_ZIP,
        found=True,
        values=CLEAN_LOOKUPS["property_record"],
    ),
    LookupResult(
        tool="claims_history",
        arguments=STREET_AND_ZIP,
        found=True,
        values=CLEAN_LOOKUPS["claims_history"],
    ),
    LookupResult(
        tool="location_hazard", arguments=ZIP, found=True, values=CLEAN_LOOKUPS["location_hazard"]
    ),
]


class RecordingLookups:
    """The real lookups over test data, recording every call that was actually executed."""

    def __init__(self, inner: Lookups) -> None:
        self._inner = inner
        self.executed: list[tuple[str, dict[str, Any]]] = []

    def tool_specs(self) -> list[ToolSpec]:
        return self._inner.tool_specs()

    def call(self, tool: str, arguments: dict[str, Any]) -> LookupResult:
        result = self._inner.call(tool, arguments)
        self.executed.append((tool, arguments))
        return result


@pytest.fixture
def lookups(tmp_path: Path) -> RecordingLookups:
    records = {
        "property_record": {"1 test street|00001": REGISTRY},
        "claims_history": {"1 test street|00001": {"claims": []}},
        "location_hazard": {"00001": CLEAN_LOOKUPS["location_hazard"]},
    }
    for tool, by_key in records.items():
        (tmp_path / f"{tool}.json").write_text(json.dumps({"records": by_key}))
    return RecordingLookups(Lookups(tmp_path, as_of=AS_OF, lookback_years=5))


@pytest.fixture
def ledger(rulebook: Rulebook) -> Ledger:
    return a_case_after_intake(rulebook)


@pytest.fixture
def view(ledger: Ledger, rulebook: Rulebook) -> EnrichmentView:
    return enrichment_view(project(ledger.events), rulebook)


def _missing_lookups(ledger: Ledger) -> list[str]:
    current = project(ledger.events).current
    return sorted(f for f in current if f.startswith("lookup.") and current[f].status == "missing")


def test_enrichment_agent_model_calls_no_tool_proposes_no_lookups(
    view: EnrichmentView, lookups: RecordingLookups, ledger: Ledger, rulebook: Rulebook
) -> None:
    llm = FakeLLM({"enrichment": ["Nothing to look up.", NO_CONFLICTS]})

    proposal = enrichment_agent(view, llm=llm, lookups=lookups)

    asked, closing = llm.requests
    assert proposal == EnrichmentProposal(lookups=[], conflicting_fields=[])
    assert lookups.executed == []
    assert submit(ledger, rulebook, "enrichment", proposal).committed is True
    assert _missing_lookups(ledger) == [
        "lookup.claims_history",
        "lookup.location_hazard",
        "lookup.property_record",
    ]
    assert (asked.tier, asked.step, asked.system) == (
        tier_for("enrichment"),
        "enrichment",
        load_prompt("enrichment"),
    )
    assert asked.messages == [user_message(view, [])]
    assert (asked.tools, asked.output_model) == (lookups.tool_specs(), None)
    assert (closing.tier, closing.step, closing.system) == (asked.tier, "enrichment", asked.system)
    assert (closing.tools, closing.output_model) == ([], EnrichmentFindings)


def _statuses(ledger: Ledger, *fields: str) -> list[tuple[str, str]]:
    current = project(ledger.events).current
    return [(current[field].status, current[field].source) for field in fields]


def test_enrichment_agent_three_tool_calls_then_findings_proposes_the_results_in_call_order(
    view: EnrichmentView, lookups: RecordingLookups, ledger: Ledger, rulebook: Rulebook
) -> None:
    script = [[PROPERTY_CALL, CLAIMS_CALL], [HAZARD_CALL], "Done.", NO_CONFLICTS]
    llm = FakeLLM({"enrichment": script})

    proposal = enrichment_agent(view, llm=llm, lookups=lookups)

    assert proposal == EnrichmentProposal(lookups=THREE_LOOKUPS, conflicting_fields=[])
    assert lookups.executed == [
        ("property_record", STREET_AND_ZIP),
        ("claims_history", STREET_AND_ZIP),
        ("location_hazard", ZIP),
    ]
    assert submit(ledger, rulebook, "enrichment", proposal).committed is True
    assert _missing_lookups(ledger) == []
    assert _statuses(ledger, "year_built", "prior_claims_count", "flood_zone") == [
        ("verified", "property_record"),
        ("verified", "claims_history"),
        ("verified", "location_hazard"),
    ]


def test_enrichment_agent_tool_results_go_back_to_the_model_after_the_turn_that_asked(
    view: EnrichmentView, lookups: RecordingLookups
) -> None:
    script = [[PROPERTY_CALL, CLAIMS_CALL], [HAZARD_CALL], "Done.", NO_CONFLICTS]
    llm = FakeLLM({"enrichment": script})

    enrichment_agent(view, llm=llm, lookups=lookups)

    third = llm.requests[2]
    results = [json.loads(m.content) for m in third.messages if m.role == "tool"]
    assert [(m.role, m.tool_call_id) for m in third.messages] == [
        ("user", None),
        ("assistant", None),
        ("tool", "c1"),
        ("tool", "c2"),
        ("assistant", None),
        ("tool", "c3"),
    ]
    assert third.messages[0] == user_message(view, [])
    assert third.messages[1] == Message(role="assistant", tool_calls=[PROPERTY_CALL, CLAIMS_CALL])
    assert third.messages[4] == Message(role="assistant", tool_calls=[HAZARD_CALL])
    assert results == [lookup.model_dump(mode="json") for lookup in THREE_LOOKUPS]
    assert [(r.tools, r.output_model) for r in llm.requests[:3]] == [
        (lookups.tool_specs(), None)
    ] * 3


def _summary(request: LLMRequest) -> dict[str, Any]:
    """The JSON that follows the LOOKUP RESULTS heading the prompt tells the model about."""
    after_heading = request.messages[0].content.split("LOOKUP RESULTS", 1)[1]
    return json.loads(after_heading.split("\n", 1)[1])


def test_enrichment_agent_closing_request_is_a_fresh_conversation_holding_the_lookup_results(
    view: EnrichmentView, lookups: RecordingLookups
) -> None:
    findings = {"conflicting_fields": ["year_built"]}
    llm = FakeLLM({"enrichment": [[PROPERTY_CALL, CLAIMS_CALL, HAZARD_CALL], "Done.", findings]})

    proposal = enrichment_agent(view, llm=llm, lookups=lookups)

    closing = llm.requests[-1]
    assert (closing.tools, closing.output_model) == ([], EnrichmentFindings)
    assert [(m.role, m.tool_calls, m.tool_call_id) for m in closing.messages] == [
        ("user", [], None)
    ]
    assert closing.messages[0].content.startswith(user_message(view, []).content)
    assert _summary(closing) == {
        "lookups": [lookup.model_dump(mode="json") for lookup in THREE_LOOKUPS],
        "not_executed": [],
    }
    assert proposal.conflicting_fields == ["year_built"]


@pytest.mark.parametrize(
    ("tool", "arguments", "named"),
    [
        ("credit_score", {"zip": "00001"}, "credit_score"),
        ("property_record", {"street": "1 Test Street"}, "zip"),
        ("location_hazard", {"zip": 1}, "zip"),
        ("location_hazard", {"zip": "00001", "radius": "5"}, "radius"),
    ],
    ids=["unknown_tool", "missing_zip", "zip_not_a_string", "extra_argument"],
)
def test_enrichment_agent_invalid_tool_call_is_not_executed_and_the_error_goes_back_to_the_model(
    view: EnrichmentView,
    lookups: RecordingLookups,
    tool: str,
    arguments: dict[str, Any],
    named: str,
) -> None:
    bad_call = ToolCall(id="bad", name=tool, arguments=arguments)
    llm = FakeLLM({"enrichment": [[bad_call], [HAZARD_CALL], "Done.", NO_CONFLICTS]})

    proposal = enrichment_agent(view, llm=llm, lookups=lookups)

    answer = llm.requests[1].messages[-1]
    assert lookups.executed == [("location_hazard", ZIP)]
    assert proposal.lookups == [THREE_LOOKUPS[2]]
    assert (answer.role, answer.tool_call_id) == ("tool", "bad")
    assert named in answer.content
    assert _summary(llm.requests[-1])["not_executed"] == [
        {"tool": tool, "arguments": arguments, "reason": answer.content}
    ]


def _hazard_calls(*ids: str) -> list[ToolCall]:
    return [ToolCall(id=call_id, name="location_hazard", arguments=ZIP) for call_id in ids]


def _bad_calls(*ids: str) -> list[ToolCall]:
    return [ToolCall(id=call_id, name="credit_score", arguments=ZIP) for call_id in ids]


@pytest.mark.parametrize(
    ("turns", "executed"),
    [
        ([_hazard_calls("a", "b", "c", "d", "e", "f")], 4),
        ([_hazard_calls("a", "b"), _hazard_calls("c", "d", "e")], 4),
        ([_hazard_calls("a", "b", "c"), _hazard_calls("d")], 4),
        ([_bad_calls("a", "b"), _hazard_calls("c", "d", "e")], 2),
        ([_bad_calls("a", "b", "c", "d")], 0),
    ],
    ids=[
        "six_in_one_turn",
        "five_across_two_turns",
        "exactly_four_ends_the_loop",
        "invalid_calls_count_toward_the_cap",
        "four_invalid_calls_end_the_loop",
    ],
)
def test_enrichment_agent_more_tool_calls_than_the_cap_executes_only_up_to_the_cap(
    view: EnrichmentView, lookups: RecordingLookups, turns: list[list[ToolCall]], executed: int
) -> None:
    llm = FakeLLM({"enrichment": [*turns, NO_CONFLICTS]})

    proposal = enrichment_agent(view, llm=llm, lookups=lookups)

    asked = sum(len(turn) for turn in turns)
    assert MAX_LOOKUP_CALLS == 4
    assert lookups.executed == [("location_hazard", ZIP)] * executed
    assert len(proposal.lookups) == executed
    assert len(llm.requests) == len(turns) + 1
    assert len(_summary(llm.requests[-1])["not_executed"]) == asked - executed


def test_enrichment_agent_with_feedback_puts_the_rejection_reasons_in_both_conversations(
    view: EnrichmentView, lookups: RecordingLookups
) -> None:
    feedback = ["claims_history may not write field 'flood_zone'", "second reason"]
    llm = FakeLLM({"enrichment": [[HAZARD_CALL], "Done.", NO_CONFLICTS]})

    enrichment_agent(view, llm=llm, lookups=lookups, feedback=feedback)

    first, closing = llm.requests[0], llm.requests[-1]
    assert first.messages == [user_message(view, feedback)]
    assert closing.messages[0].content.startswith(user_message(view, feedback).content)
    assert [reason in closing.messages[0].content for reason in feedback] == [True, True]
    assert _summary(closing)["lookups"] == [THREE_LOOKUPS[2].model_dump(mode="json")]
