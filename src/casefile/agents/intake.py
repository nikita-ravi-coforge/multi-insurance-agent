"""Intake: turns the raw application into proposed facts. It proposes; it never commits."""

from collections.abc import Sequence

from casefile.llm.port import LLMClient, LLMRequest
from casefile.llm.routing import tier_for
from casefile.prompts import load_prompt, user_message
from casefile.schemas import IntakeProposal, IntakeView

STEP = "intake"


def intake_agent(
    view: IntakeView, *, llm: LLMClient, feedback: Sequence[str] = ()
) -> IntakeProposal:
    """One model call. A reply that does not fit the schema surfaces as `LLMBadReply`."""
    request = LLMRequest(
        tier=tier_for(STEP),
        step=STEP,
        system=load_prompt(STEP),
        messages=[user_message(view, feedback)],
        output_model=IntakeProposal,
    )
    return llm.complete(request).data
