from collections.abc import Callable

import pytest

from casefile.llm.fake import FakeLLM, Scripted
from casefile.llm.port import LLMRequest, LLMTimeout, Message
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
