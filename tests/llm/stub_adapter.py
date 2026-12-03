"""A do-nothing adapter the registry tests can register under a made-up provider name."""

from collections.abc import Mapping

from casefile.llm.port import LLMReply, LLMRequest
from casefile.llm.settings import Settings


class StubAdapter:
    def __init__(self, models: Mapping[str, str], settings: Settings) -> None:
        self.models = dict(models)
        self.settings = settings
        self.validated = False

    def validate(self) -> None:
        self.validated = True

    def complete(self, request: LLMRequest) -> LLMReply:
        raise NotImplementedError
