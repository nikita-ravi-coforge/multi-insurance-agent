"""The risk scoring agent: picks the factors that apply, a weight for each and the facts
that justify it. It computes no score, band or decision; code does that on commit.
"""

from casefile.llm.port import LLMClient, LLMRequest
from casefile.llm.routing import tier_for
from casefile.prompts import load_prompt, user_message
from casefile.schemas import RiskScoringProposal, RiskScoringView

STEP = "risk_scoring"


def risk_scoring_agent(view: RiskScoringView, *, llm: LLMClient) -> RiskScoringProposal:
    """One model call. A reply that is not a valid proposal surfaces as `LLMBadReply`."""
    request = LLMRequest(
        tier=tier_for(STEP),
        step=STEP,
        system=load_prompt(STEP),
        messages=[user_message(view, ())],
        output_model=RiskScoringProposal,
    )
    return llm.complete(request).data
