"""Faults are injected from outside the pipeline, by wrapping the client."""

import pytest

from casefile.llm.fake import FakeLLM, FaultInjector, FaultSpecError, parse_fault
from casefile.llm.port import (
    LLMBadReply,
    LLMError,
    LLMRateLimited,
    LLMRequest,
    LLMRequestRejected,
    LLMServerError,
    LLMTimeout,
    Message,
)


def _request(step: str) -> LLMRequest:
    return LLMRequest(
        tier="fast", step=step, system="s", messages=[Message(role="user", content="q")]
    )


def _inner() -> FakeLLM:
    return FakeLLM({"risk_scoring": ["a", "b", "c"], "intake": ["d"]})


@pytest.mark.parametrize(
    ("kind", "error"),
    [
        ("timeout", LLMTimeout),
        ("rate_limit", LLMRateLimited),
        ("server_error", LLMServerError),
        ("malformed_reply", LLMBadReply),
        ("rejected", LLMRequestRejected),
    ],
)
def test_fault_injector_raises_the_error_of_its_kind_without_calling_the_model(
    kind: str, error: type[LLMError]
) -> None:
    inner = _inner()
    client = FaultInjector(inner, parse_fault(f"risk_scoring:{kind}"))

    with pytest.raises(error, match=f"injected {kind}"):
        client.complete(_request("risk_scoring"))

    assert inner.requests == []


def test_fault_injector_leaves_every_other_step_alone() -> None:
    client = FaultInjector(_inner(), parse_fault("risk_scoring:timeout"))

    assert client.complete(_request("intake")).text == "d"


def test_fault_injector_with_a_count_fails_that_many_times_then_passes_calls_through() -> None:
    client = FaultInjector(_inner(), parse_fault("risk_scoring:timeout:2"))

    outcomes = []
    for _ in range(3):
        try:
            outcomes.append(client.complete(_request("risk_scoring")).text)
        except LLMTimeout:
            outcomes.append("timeout")

    assert outcomes == ["timeout", "timeout", "a"]


def test_fault_injector_without_a_count_fails_every_time() -> None:
    inner = _inner()
    client = FaultInjector(inner, parse_fault("risk_scoring:server_error"))

    for _ in range(5):
        with pytest.raises(LLMServerError):
            client.complete(_request("risk_scoring"))

    assert inner.requests == []


def test_fault_shared_by_two_injectors_is_counted_once_across_both() -> None:
    fault = parse_fault("risk_scoring:timeout:1")
    first, second = FaultInjector(_inner(), fault), FaultInjector(_inner(), fault)

    with pytest.raises(LLMTimeout):
        first.complete(_request("risk_scoring"))

    assert second.complete(_request("risk_scoring")).text == "a"


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("risk_scoring", "<step>:<kind>"),
        ("risk_scoring:meteor", "unknown fault kind 'meteor'"),
        ("pricing:timeout", "unknown step 'pricing'"),
        ("risk_scoring:timeout:lots", "count must be a whole number"),
        ("risk_scoring:timeout:0", "count must be 1 or more"),
        ("risk_scoring:timeout:1:2", "<step>:<kind>"),
    ],
)
def test_parse_fault_bad_spec_is_refused_with_a_message_that_says_why(
    spec: str, message: str
) -> None:
    with pytest.raises(FaultSpecError, match=message):
        parse_fault(spec)
