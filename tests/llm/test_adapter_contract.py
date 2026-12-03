"""The contract every adapter must meet. One suite, run once per provider harness."""

import pytest
from pydantic import BaseModel, ConfigDict

from casefile.llm.port import (
    LLMBadReply,
    LLMRateLimited,
    LLMRequest,
    LLMRequestRejected,
    LLMServerError,
    LLMTimeout,
    Message,
    ToolCall,
    ToolSpec,
    tool_result,
)
from tests.llm.harness import AnthropicHarness, Harness, OpenAIHarness, StubSDK

HARNESSES = [AnthropicHarness(), OpenAIHarness()]
LOOKUP = ToolSpec(
    name="lookup",
    description="Look something up.",
    parameters={
        "type": "object",
        "properties": {"zip": {"type": "string"}},
        "required": ["zip"],
        "additionalProperties": False,
    },
)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str


@pytest.fixture(params=HARNESSES, ids=lambda h: h.name)
def harness(request: pytest.FixtureRequest) -> Harness:
    return request.param


def _request(tier: str = "fast", **overrides: object) -> LLMRequest:
    fields = {
        "tier": tier,
        "step": "intake",
        "system": "Be brief.",
        "messages": [Message(role="user", content="hello")],
    }
    return LLMRequest(**(fields | overrides))


@pytest.mark.parametrize(("tier", "model"), [("fast", "small-1"), ("strong", "big-1")])
def test_adapter_tier_is_sent_as_the_configured_model(
    harness: Harness, tier: str, model: str
) -> None:
    sdk = StubSDK(harness.text("hi"))

    harness.adapter(sdk).complete(_request(tier))

    assert sdk.calls[0]["model"] == model


def test_adapter_text_reply_carries_text_usage_and_the_model_that_answered(
    harness: Harness,
) -> None:
    sdk = StubSDK(harness.text("hi there"))

    reply = harness.adapter(sdk).complete(_request())

    assert (reply.text, reply.data, reply.tool_calls) == ("hi there", None, [])
    assert (reply.input_tokens, reply.output_tokens, reply.model) == (11, 7, "small-1-served")
    assert (reply.message.role, reply.message.content) == ("assistant", "hi there")


def test_adapter_output_model_is_sent_as_a_closed_schema_and_reply_is_parsed(
    harness: Harness,
) -> None:
    sdk = StubSDK(harness.text('{"label": "ok"}'))

    reply = harness.adapter(sdk).complete(_request(output_model=Answer))

    schema = harness.sent_schema(sdk.calls[0])
    assert (schema["required"], schema["additionalProperties"]) == (["label"], False)
    assert reply.data == Answer(label="ok")


@pytest.mark.parametrize(
    "text", ["not json", '{"label": 5}', '{"label": "ok", "x": 1}'], ids=["prose", "type", "extra"]
)
def test_adapter_reply_that_breaks_the_output_model_raises_bad_reply(
    harness: Harness, text: str
) -> None:
    sdk = StubSDK(harness.text(text))

    with pytest.raises(LLMBadReply):
        harness.adapter(sdk).complete(_request(output_model=Answer))


def test_adapter_reply_cut_off_at_the_token_limit_raises_bad_reply(harness: Harness) -> None:
    sdk = StubSDK(harness.truncated('{"label": "o'))

    with pytest.raises(LLMBadReply, match="cut off"):
        harness.adapter(sdk).complete(_request(output_model=Answer))


def test_adapter_refusal_raises_bad_reply(harness: Harness) -> None:
    sdk = StubSDK(harness.refused())

    with pytest.raises(LLMBadReply, match="refus"):
        harness.adapter(sdk).complete(_request())


def test_adapter_tools_are_sent_with_their_schema(harness: Harness) -> None:
    sdk = StubSDK(harness.text("no tool needed"))

    harness.adapter(sdk).complete(_request(tools=[LOOKUP]))

    assert harness.sent_tools(sdk.calls[0]) == [("lookup", LOOKUP.parameters)]


def test_adapter_tool_call_reply_becomes_neutral_tool_calls(harness: Harness) -> None:
    sdk = StubSDK(harness.tool_call("c1", "lookup", {"zip": "00000"}))

    reply = harness.adapter(sdk).complete(_request(tools=[LOOKUP], output_model=Answer))

    expected = [ToolCall(id="c1", name="lookup", arguments={"zip": "00000"})]
    assert (reply.tool_calls, reply.data) == (expected, None)
    assert reply.message.tool_calls == expected


def test_adapter_tool_loop_sends_the_call_and_its_result_back(harness: Harness) -> None:
    sdk = StubSDK(harness.tool_call("c1", "lookup", {"zip": "00000"}), harness.text("done"))
    adapter = harness.adapter(sdk)
    first = adapter.complete(_request(tools=[LOOKUP]))
    turn = [first.message, tool_result(first.tool_calls[0], '{"found": true}')]

    adapter.complete(_request(tools=[LOOKUP], messages=[*_request().messages, *turn]))

    assert harness.sent_tool_calls(sdk.calls[1]) == [("c1", "lookup", {"zip": "00000"})]
    assert harness.sent_tool_results(sdk.calls[1]) == [("c1", '{"found": true}')]


def test_adapter_tool_turn_from_another_provider_is_rebuilt_from_neutral_fields(
    harness: Harness,
) -> None:
    call = ToolCall(id="c9", name="lookup", arguments={"zip": "11111"})
    foreign = Message(role="assistant", tool_calls=[call], opaque={"provider": "x", "content": 1})
    sdk = StubSDK(harness.text("done"))
    messages = [*_request().messages, foreign, tool_result(call, "{}")]

    harness.adapter(sdk).complete(_request(tools=[LOOKUP], messages=messages))

    assert harness.sent_tool_calls(sdk.calls[0]) == [("c9", "lookup", {"zip": "11111"})]
    assert harness.sent_tool_results(sdk.calls[0]) == [("c9", "{}")]


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("timeout", LLMTimeout),
        ("rate_limit", LLMRateLimited),
        ("server", LLMServerError),
        ("connection", LLMServerError),
        ("bad_request", LLMRequestRejected),
        ("unauthorized", LLMRequestRejected),
        ("forbidden", LLMRequestRejected),
        ("not_found", LLMRequestRejected),
    ],
)
def test_adapter_provider_error_becomes_a_neutral_error(
    harness: Harness,
    kind: str,
    expected: type[Exception],
) -> None:
    sdk = StubSDK(harness.error(kind))

    with pytest.raises(expected) as raised:
        harness.adapter(sdk).complete(_request())

    assert type(raised.value) is expected
