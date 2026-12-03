"""Retry with backoff around any `LLMClient`. Knows the five neutral errors and no provider.

A timeout, a rate limit, a server error or an unusable reply is tried again after a wait
that doubles each time. A rejected request is a configuration error and is never tried
again. Every attempt is recorded on the reply, or on the error that is finally raised.
"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from casefile.llm.port import (
    Attempt,
    LLMBadReply,
    LLMClient,
    LLMError,
    LLMRateLimited,
    LLMReply,
    LLMRequest,
    LLMServerError,
    LLMTimeout,
    Message,
)

_RETRYABLE = (LLMTimeout, LLMRateLimited, LLMServerError, LLMBadReply)
_BACKOFF_S = 0.5  # wait before the first retry; doubles for each one after


@dataclass(frozen=True)
class Route:
    """A client and the model it uses for each tier (the label for a failed attempt)."""

    client: LLMClient
    models: Mapping[str, str]


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def _corrected(request: LLMRequest, error: LLMError) -> LLMRequest:
    """After an unusable reply, the same request plus what was wrong with the reply."""
    if not isinstance(error, LLMBadReply):
        return request
    note = f"Your previous reply could not be used: {error}. Answer again in the required form."
    return replace(request, messages=[*request.messages, Message(role="user", content=note)])


class Resilient:
    def __init__(
        self,
        primary: Route,
        *,
        max_retries: int,
        sleep: Callable[[float], None] = time.sleep,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._primary = primary
        self._max_retries = max_retries
        self._sleep = sleep
        self._timer = timer

    def complete(self, request: LLMRequest) -> LLMReply:
        attempts: list[Attempt] = []
        current = request
        for number in range(1 + self._max_retries):
            result = self._attempt(self._primary, current, self._wait(number), attempts)
            if isinstance(result, LLMReply):
                return replace(result, attempts=tuple(attempts))
            if not isinstance(result, _RETRYABLE):
                break
            current = _corrected(request, result)
        result.attempts = tuple(attempts)
        raise result

    def _wait(self, number: int) -> float:
        """Back off before attempt `number` (counted from 0). The first attempt never waits."""
        if number == 0:
            return 0.0
        seconds = _BACKOFF_S * 2 ** (number - 1)
        self._sleep(seconds)
        return seconds

    def _attempt(
        self, route: Route, request: LLMRequest, waited: float, attempts: list[Attempt]
    ) -> LLMReply | LLMError:
        """One call. The outcome is returned, not raised, and recorded either way."""
        began = self._timer()
        seen = {"role": "primary", "model": route.models[request.tier], "waited_ms": _ms(waited)}
        try:
            reply = route.client.complete(request)
        except LLMError as error:
            failed = f"{type(error).__name__}: {error}"
            took = _ms(self._timer() - began)
            attempts.append(Attempt(**seen, error=failed, duration_ms=took))
            return error
        attempts.append(Attempt(**seen, error=None, duration_ms=_ms(self._timer() - began)))
        return reply
