"""The recommendation agent: proposes a decision and the rationale for it.

Score, band and fired rules are computed in code and arrive in the view. The agent
returns a proposal; the gatekeeper holds it to the rulebook and commits it.
"""

from collections.abc import Sequence

from casefile.llm.port import LLMClient, LLMRequest
from casefile.llm.routing import tier_for
from casefile.prompts import load_prompt, user_message
from casefile.schemas import RecommendationProposal, RecommendationView

STEP = "recommendation"


def recommendation_agent(
    view: RecommendationView, *, llm: LLMClient, feedback: Sequence[str] = ()
) -> RecommendationProposal:
    """One model call. `feedback` holds the gatekeeper's reasons on a corrective rerun."""
    request = LLMRequest(
        tier=tier_for(STEP),
        step=STEP,
        system=load_prompt(STEP),
        messages=[user_message(view, feedback)],
        output_model=RecommendationProposal,
    )
    return llm.complete(request).data
