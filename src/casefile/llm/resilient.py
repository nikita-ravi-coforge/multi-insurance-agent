"""Retry, backoff and fallback around any `LLMClient`. Knows the five neutral errors and
no provider.

A timeout, a rate limit, a server error or an unusable reply is tried again on the
primary after a wait that doubles each time. When the primary has run out of retries the
fallback, if there is one, gets a single attempt. A rejected request is a configuration
error: it is never tried again, and goes to the fallback only when told that the fallback
is on another provider. Every attempt is recorded on the reply, or on the error that is
finally raised.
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
    LLMRequestRejected,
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
    provider: str | None = None  # shown next to the model in the trace


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def _corrected(request: LLMRequest, error: LLMError) -> LLMRequest:
    """After an unusable reply, the same request plus what was wrong with the reply."""
    if not isinstance(error, LLMBadReply):
        return request
    note = f"Your previous reply could not be used: {error}. Answer again in the required form."
    return replace(request, messages=[*request.messages, Message(role="user", content=note)])


class Resilient:
    def __init__(  # noqa: PLR0913 - keyword-only options, each with a default
        self,
        primary: Route,
        fallback: Route | None = None,
        *,
        max_retries: int,
        sleep: Callable[[float], None] = time.sleep,
        timer: Callable[[], float] = time.perf_counter,
        fallback_on_rejection: bool = False,
    ) -> None:
        self._routes = {"primary": primary, "fallback": fallback}
        self._max_retries = max_retries
        self._sleep = sleep
        self._timer = timer
        self._fallback_on_rejection = fallback_on_rejection

    def complete(self, request: LLMRequest) -> LLMReply:
        attempts: list[Attempt] = []
        result = self._on_primary(request, attempts)
        if isinstance(result, LLMError) and self._may_fall_back(result):
            again = _corrected(request, result)
            result = self._attempt("fallback", again, 0.0, attempts)
        if isinstance(result, LLMReply):
            return replace(result, attempts=tuple(attempts))
        result.attempts = tuple(attempts)
        raise result

    def _on_primary(self, request: LLMRequest, attempts: list[Attempt]) -> LLMReply | LLMError:
        """Up to 1 + max_retries attempts. Stops early on a reply or a non-retryable error."""
        current = request
        for number in range(1 + self._max_retries):
            result = self._attempt("primary", current, self._wait(number), attempts)
            if not isinstance(result, _RETRYABLE):
                break
            current = _corrected(request, result)
        return result

    def _may_fall_back(self, error: LLMError) -> bool:
        if self._routes["fallback"] is None:
            return False
        rejected = isinstance(error, LLMRequestRejected)
        return isinstance(error, _RETRYABLE) or (rejected and self._fallback_on_rejection)

    def _wait(self, number: int) -> float:
        """Back off before attempt `number` (counted from 0). The first attempt never waits."""
        if number == 0:
            return 0.0
        seconds = _BACKOFF_S * 2 ** (number - 1)
        self._sleep(seconds)
        return seconds

    def _attempt(
        self, role: str, request: LLMRequest, waited: float, attempts: list[Attempt]
    ) -> LLMReply | LLMError:
        """One call. The outcome is returned, not raised, and recorded either way."""
        route = self._routes[role]
        began = self._timer()
        seen = {"role": role, "provider": route.provider, "waited_ms": _ms(waited)}
        seen |= {"model": route.models[request.tier]}
        try:
            reply = route.client.complete(request)
        except LLMError as error:
            failed = f"{type(error).__name__}: {error}"
            took = _ms(self._timer() - began)
            attempts.append(Attempt(**seen, error=failed, duration_ms=took))
            return error
        took = _ms(self._timer() - began)
        attempts.append(Attempt(**seen | {"model": reply.model}, error=None, duration_ms=took))
        return reply
