from collections.abc import Callable
from dataclasses import replace

import pytest

from casefile.llm.fake import FakeLLM, Scripted
from casefile.llm.port import LLMReply, LLMRequest, LLMTimeout, Message
from casefile.llm.resilient import Resilient, Route
from casefile.tracing import Tracer


def _ticks(*seconds: float) -> Callable[[], float]:
    """A timer that returns the given readings in order, so no test waits."""
    readings = iter(seconds)
    return lambda: next(readings)


def _request(step: str = "intake") -> LLMRequest:
    return LLMRequest(
        tier="fast", step=step, system="s", messages=[Message(role="user", content="hello")]
    )


def test_tracer_passes_the_request_through_and_returns_the_reply_unchanged() -> None:
    inner = FakeLLM({"intake": ["hi"]})
    tracer = Tracer(inner, timer=_ticks(0.0, 0.0, 0.1))
    tracer.start()

    reply = tracer.complete(_request())

    assert (reply.text, inner.requests) == ("hi", [_request()])


def test_tracer_measured_sums_the_tokens_of_every_model_call_in_the_step() -> None:
    inner = FakeLLM(
        {"intake": [Scripted("a", 100, 20, "model-a"), Scripted("b", 300, 5, "model-b")]}
    )
    # start, call 1 begins and ends, call 2 begins and ends, measured
    tracer = Tracer(inner, timer=_ticks(10.0, 10.0, 10.25, 10.3, 10.4, 10.5))
    tracer.start()

    tracer.complete(_request())
    tracer.complete(_request())

    assert tracer.measured() == {
        "duration_ms": 500,
        "tokens_used": {"input": 400, "output": 25, "total": 425},
        "model_calls": [
            {"model": "model-a", "input_tokens": 100, "output_tokens": 20, "duration_ms": 250},
            {"model": "model-b", "input_tokens": 300, "output_tokens": 5, "duration_ms": 100},
        ],
    }


def test_tracer_model_error_is_recorded_with_its_type_and_raised_again() -> None:
    tracer = Tracer(FakeLLM({"intake": [LLMTimeout("too slow")]}), timer=_ticks(0, 0, 2.0, 2.0))
    tracer.start()

    with pytest.raises(LLMTimeout, match="too slow"):
        tracer.complete(_request())

    assert tracer.measured()["model_calls"] == [
        {"error": "LLMTimeout: too slow", "duration_ms": 2000}
    ]


def test_tracer_start_forgets_the_calls_of_the_step_before() -> None:
    tracer = Tracer(
        FakeLLM({"intake": ["a"], "enrichment": ["b"]}), timer=_ticks(0, 0, 1, 5, 5, 5, 6)
    )
    tracer.start()
    tracer.complete(_request())

    tracer.start()
    tracer.complete(_request("enrichment"))

    assert tracer.measured()["tokens_used"] == {"input": 100, "output": 20, "total": 120}


# --- Over a retrying client: every attempt is a recorded model call --------------------


def _retrying(*script: object, max_retries: int = 2) -> Tracer:
    route = Route(FakeLLM({"intake": list(script)}), {"fast": "model-fast"})
    client = Resilient(route, max_retries=max_retries, sleep=lambda _: None, timer=lambda: 0.0)
    tracer = Tracer(client, timer=lambda: 0.0)
    tracer.start()
    return tracer


def test_tracer_over_a_retrying_client_records_the_failed_attempt_and_the_one_that_answered() -> (
    None
):
    tracer = _retrying(LLMTimeout("no answer"), Scripted("ok", 100, 20, "model-fast"))

    tracer.complete(_request())

    assert tracer.measured()["model_calls"] == [
        {
            "model": "model-fast",
            "role": "primary",
            "attempt": 1,
            "waited_ms": 0,
            "duration_ms": 0,
            "error": "LLMTimeout: no answer",
        },
        {
            "model": "model-fast",
            "role": "primary",
            "attempt": 2,
            "waited_ms": 500,
            "duration_ms": 0,
            "input_tokens": 100,
            "output_tokens": 20,
        },
    ]


def test_tracer_over_a_retrying_client_counts_only_the_tokens_of_the_answer() -> None:
    tracer = _retrying(LLMTimeout("no answer"), Scripted("ok", 100, 20, "model-fast"))

    tracer.complete(_request())

    assert tracer.measured()["tokens_used"] == {"input": 100, "output": 20, "total": 120}


def test_tracer_when_every_attempt_fails_records_each_one_and_raises_the_last_error() -> None:
    tracer = _retrying(LLMTimeout("a"), LLMTimeout("b"), max_retries=1)

    with pytest.raises(LLMTimeout, match="b"):
        tracer.complete(_request())

    calls = tracer.measured()["model_calls"]
    assert [(c["attempt"], c["error"]) for c in calls] == [
        (1, "LLMTimeout: a"),
        (2, "LLMTimeout: b"),
    ]


# --- Reasoning tokens, where a provider reports them ------------------------------------


class _Reasoner:
    """A client whose replies carry a reasoning-token count, as one adapter's do."""

    def __init__(self, reasoning_tokens: int | None) -> None:
        self._inner = FakeLLM({"intake": [Scripted("ok", 100, 150, "model-r")]})
        self._reasoning_tokens = reasoning_tokens

    def complete(self, request: LLMRequest) -> LLMReply:
        return replace(self._inner.complete(request), reasoning_tokens=self._reasoning_tokens)


@pytest.mark.parametrize("count", [120, 0])
def test_tracer_records_the_reasoning_tokens_a_reply_reports(count: int) -> None:
    tracer = Tracer(_Reasoner(count), timer=lambda: 0.0)
    tracer.start()

    tracer.complete(_request())

    call = tracer.measured()["model_calls"][0]
    assert (call["output_tokens"], call["reasoning_tokens"]) == (150, count)


def test_tracer_records_no_reasoning_key_when_the_reply_reports_none() -> None:
    tracer = Tracer(_Reasoner(None), timer=lambda: 0.0)
    tracer.start()

    tracer.complete(_request())

    assert "reasoning_tokens" not in tracer.measured()["model_calls"][0]


def test_tracer_over_a_retrying_client_records_reasoning_tokens_on_the_call_that_answered() -> None:
    client = Resilient(Route(_Reasoner(120), {"fast": "model-r"}), max_retries=0, timer=lambda: 0.0)
    tracer = Tracer(client, timer=lambda: 0.0)
    tracer.start()

    tracer.complete(_request())

    assert tracer.measured()["model_calls"][0]["reasoning_tokens"] == 120
