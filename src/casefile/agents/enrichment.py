"""The enrichment agent: asks the model which lookups to run, then what they contradict.

It returns a proposal and commits nothing. Statuses are derived by the gatekeeper.
"""

from collections.abc import Sequence
from typing import Any, Protocol

from casefile.llm.port import LLMClient, LLMRequest, Message, ToolSpec
from casefile.llm.routing import tier_for
from casefile.prompts import load_prompt, user_message
from casefile.schemas import EnrichmentFindings, EnrichmentProposal, EnrichmentView, LookupResult

STEP = "enrichment"


class LookupTools(Protocol):
    def tool_specs(self) -> list[ToolSpec]: ...

    def call(self, tool: str, arguments: dict[str, Any]) -> LookupResult: ...


def _request(messages: list[Message], **options: Any) -> LLMRequest:  # noqa: ANN401
    return LLMRequest(
        tier=tier_for(STEP), step=STEP, system=load_prompt(STEP), messages=messages, **options
    )


def enrichment_agent(
    view: EnrichmentView,
    *,
    llm: LLMClient,
    lookups: LookupTools,
    feedback: Sequence[str] = (),
) -> EnrichmentProposal:
    llm.complete(_request([user_message(view, [])], tools=lookups.tool_specs()))
    closing = llm.complete(_request([user_message(view, [])], output_model=EnrichmentFindings))
    return EnrichmentProposal(lookups=[], conflicting_fields=closing.data.conflicting_fields)
