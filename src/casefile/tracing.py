"""Step measurements and trace entries in the course format.

`Tracer` wraps any `LLMClient`: every model call an agent makes passes through it and is
measured. The step runner writes those measurements into the ledger, and the trace is
read back from the ledger, so the trace of a case is always what actually happened.
"""

import time
from collections.abc import Callable

from pydantic import JsonValue

from casefile.llm.port import LLMClient, LLMError, LLMReply, LLMRequest

Timer = Callable[[], float]


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


class Tracer:
    """An `LLMClient` that records the calls made between `start()` and `measured()`."""

    def __init__(self, inner: LLMClient, timer: Timer = time.perf_counter) -> None:
        self._inner = inner
        self._timer = timer
        self._started = 0.0
        self._calls: list[dict[str, JsonValue]] = []

    def start(self) -> None:
        self._calls = []
        self._started = self._timer()

    def complete(self, request: LLMRequest) -> LLMReply:
        began = self._timer()
        try:
            reply = self._inner.complete(request)
        except LLMError as error:
            failed = {"error": f"{type(error).__name__}: {error}"}
            self._calls.append(failed | {"duration_ms": _ms(self._timer() - began)})
            raise
        usage = {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens}
        took = {"duration_ms": _ms(self._timer() - began)}
        self._calls.append({"model": reply.model} | usage | took)
        return reply

    def measured(self) -> dict[str, JsonValue]:
        """Duration since `start()`, the tokens used and every model call, in order."""
        tokens_in = sum(call.get("input_tokens", 0) for call in self._calls)
        tokens_out = sum(call.get("output_tokens", 0) for call in self._calls)
        return {
            "duration_ms": _ms(self._timer() - self._started),
            "tokens_used": {
                "input": tokens_in,
                "output": tokens_out,
                "total": tokens_in + tokens_out,
            },
            "model_calls": list(self._calls),
        }
