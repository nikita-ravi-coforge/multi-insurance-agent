"""Replies recorded from live runs that failed or surprised us, replayed on the fake client.

Each fixture under `tests/fixtures/llm/regressions/<name>/` holds the model's replies as
the ledger recorded them. The test states the outcome we want from the pipeline.
"""

from collections.abc import Sequence

import pytest

from casefile.agents.intake import intake_agent
from casefile.ledger import Ledger, open_case, project
from casefile.pipeline import run_step
from casefile.rulebook import Rulebook
from casefile.schemas import IntakeProposal, IntakeView
from casefile.tracing import Tracer
from tests.builders import AS_OF
from tests.scripted import application, scripted_llm


@pytest.mark.xfail(
    strict=True,
    reason="recorded 2026-12-03; nothing catches the slip yet. Waiting for a decision on the fix.",
)
def test_intake_answer_stated_on_the_form_but_marked_missing_is_caught_and_corrected(
    rulebook: Rulebook,
) -> None:
    # Live, four runs out of four: the form says "has_fire_suppression": false and the
    # model returned kitchen_suppression as missing. The first reply below is that
    # recorded reply; the second is the same reply with the field filled in.
    raw = application("APP-1004")
    ledger = Ledger("regression")
    open_case(ledger, raw, AS_OF, rulebook.rulebook_version)
    tracer = Tracer(scripted_llm("regressions/stated-answer-marked-missing"))

    def agent(view: IntakeView, feedback: Sequence[str]) -> IntakeProposal:
        return intake_agent(view, llm=tracer, feedback=feedback)

    run_step("intake", agent, ledger=ledger, rulebook=rulebook, tracer=tracer)

    rejected = [e.data["reasons"] for e in ledger.events if e.type == "proposal_rejected"]
    fact = project(ledger.events).current["kitchen_suppression"]
    assert raw["has_fire_suppression"] is False
    assert len(rejected) == 1
    assert "kitchen_suppression" in rejected[0][0]
    assert (fact.value, fact.status) == (False, "self_reported")
