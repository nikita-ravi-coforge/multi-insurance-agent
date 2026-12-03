"""Retry with backoff around any client. A fake clock, so no test sleeps."""

import pytest

from casefile.llm.fake import FakeLLM, Scripted
from casefile.llm.port import (
    Attempt,
    LLMBadReply,
    LLMError,
    LLMRateLimited,
    LLMReply,
    LLMRequest,
    LLMRequestRejected,
    LLMServerError,
    LLMTimeout,
    Message,
)
from casefile.llm.resilient import Resilient, Route
from casefile.schemas import EnrichmentFindings

MODELS = {"fast": "model-fast", "strong": "model-strong"}
REQUEST = LLMRequest(
    tier="strong", step="risk_scoring", system="s", messages=[Message(role="user", content="q")]
)
OK = Scripted("fine", 100, 20, "model-strong")


class FakeClock:
    """Records every wait instead of waiting, and counts time in whole seconds."""

    def __init__(self) -> None:
        self.waits: list[float] = []
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)

    def timer(self) -> float:
        self.now += 1.0
        return self.now


def _client(*script: object, max_retries: int = 2) -> tuple[Resilient, FakeLLM, FakeClock]:
    inner, clock = FakeLLM({"risk_scoring": list(script)}), FakeClock()
    route = Route(inner, MODELS)
    client = Resilient(route, max_retries=max_retries, sleep=clock.sleep, timer=clock.timer)
    return client, inner, clock


def _summary(reply_or_error: LLMReply | LLMError) -> list[tuple[str, str, str | None]]:
    return [(a.role, a.model, a.error) for a in reply_or_error.attempts]


def test_resilient_first_attempt_succeeds_calls_once_and_does_not_wait() -> None:
    client, inner, clock = _client(OK)

    reply = client.complete(REQUEST)

    assert (reply.text, len(inner.requests), clock.waits) == ("fine", 1, [])
    assert _summary(reply) == [("primary", "model-strong", None)]


def test_resilient_fails_once_then_succeeds_retries_after_a_wait() -> None:
    client, inner, clock = _client(LLMTimeout("no answer"), OK)

    reply = client.complete(REQUEST)

    assert (reply.text, len(inner.requests), clock.waits) == ("fine", 2, [0.5])
    assert _summary(reply) == [
        ("primary", "model-strong", "LLMTimeout: no answer"),
        ("primary", "model-strong", None),
    ]


def test_resilient_backoff_doubles_between_attempts() -> None:
    client, _, clock = _client(LLMTimeout("a"), LLMTimeout("b"), LLMTimeout("c"), OK, max_retries=3)

    reply = client.complete(REQUEST)

    assert clock.waits == [0.5, 1.0, 2.0]
    assert [a.waited_ms for a in reply.attempts] == [0, 500, 1000, 2000]


@pytest.mark.parametrize("max_retries", [0, 1, 2])
def test_resilient_attempts_on_the_primary_are_one_plus_the_configured_retries(
    max_retries: int,
) -> None:
    client, inner, _ = _client(*[LLMServerError("down")] * 5, max_retries=max_retries)

    with pytest.raises(LLMServerError, match="down") as raised:
        client.complete(REQUEST)

    assert len(inner.requests) == 1 + max_retries
    assert _summary(raised.value) == [("primary", "model-strong", "LLMServerError: down")] * (
        1 + max_retries
    )


@pytest.mark.parametrize("error", [LLMTimeout, LLMRateLimited, LLMServerError, LLMBadReply])
def test_resilient_retries_each_error_that_another_try_can_fix(error: type[LLMError]) -> None:
    client, inner, _ = _client(error("x"), OK)

    assert (client.complete(REQUEST).text, len(inner.requests)) == ("fine", 2)


def test_resilient_rejected_request_is_not_retried_and_does_not_wait() -> None:
    client, inner, clock = _client(LLMRequestRejected("401 bad key"), OK)

    with pytest.raises(LLMRequestRejected, match="401 bad key") as raised:
        client.complete(REQUEST)

    assert (len(inner.requests), clock.waits) == (1, [])
    assert _summary(raised.value) == [
        ("primary", "model-strong", "LLMRequestRejected: 401 bad key")
    ]


def test_resilient_a_bug_in_our_own_code_is_not_retried() -> None:
    client, inner, clock = _client(OK)
    inner.complete = lambda request: 1 / 0  # type: ignore[method-assign]

    with pytest.raises(ZeroDivisionError):
        client.complete(REQUEST)

    assert clock.waits == []


def test_resilient_retry_after_a_bad_reply_tells_the_model_what_was_wrong() -> None:
    request = LLMRequest(
        tier="fast",
        step="risk_scoring",
        system="s",
        messages=[Message(role="user", content="q")],
        output_model=EnrichmentFindings,
    )
    client, inner, _ = _client({"conflicting_fields": 7}, {"conflicting_fields": []})

    reply = client.complete(request)

    first, second = inner.requests
    assert reply.data == EnrichmentFindings(conflicting_fields=[])
    assert first.messages == request.messages
    assert second.messages[:1] == request.messages
    assert second.messages[1].role == "user"
    assert "reply does not match EnrichmentFindings" in second.messages[1].content


def test_resilient_retry_after_a_timeout_sends_the_same_request_again() -> None:
    client, inner, _ = _client(LLMTimeout("x"), OK)

    client.complete(REQUEST)

    assert inner.requests == [REQUEST, REQUEST]


def test_resilient_records_how_long_each_attempt_took() -> None:
    client, _, _ = _client(LLMTimeout("x"), OK)

    reply = client.complete(REQUEST)

    assert [a.duration_ms for a in reply.attempts] == [1000, 1000]
    assert all(isinstance(a, Attempt) for a in reply.attempts)
