import pytest
from pydantic import BaseModel, ConfigDict

from casefile.llm.port import (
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
    ToolCall,
    assistant_message,
    parse_structured,
    tool_result,
)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    count: int


def test_parse_structured_valid_json_returns_model_instance() -> None:
    assert parse_structured(Answer, '{"label": "a", "count": 2}') == Answer(label="a", count=2)


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("not json at all", "JSON"),
        ('{"label": "a"}', "count"),
        ('{"label": "a", "count": "many"}', "count"),
        ('{"label": "a", "count": 2, "decision": "approve"}', "decision"),
        ("", "JSON"),
    ],
    ids=["not_json", "missing_field", "wrong_type", "extra_key", "empty"],
)
def test_parse_structured_bad_reply_raises_bad_reply_naming_the_problem(
    text: str, names: str
) -> None:
    with pytest.raises(LLMBadReply, match=names):
        parse_structured(Answer, text)


@pytest.mark.parametrize(
    "error",
    [LLMTimeout, LLMRateLimited, LLMServerError, LLMBadReply, LLMRequestRejected],
    ids=lambda e: e.__name__,
)
def test_neutral_errors_share_one_base_class(error: type[Exception]) -> None:
    assert issubclass(error, LLMError)


def test_assistant_message_carries_text_tool_calls_and_opaque_payload() -> None:
    call = ToolCall(id="c1", name="lookup", arguments={"zip": "00000"})

    message = assistant_message("checking", [call], provider="p", content=[{"type": "x"}])

    assert message == Message(
        role="assistant",
        content="checking",
        tool_calls=[call],
        opaque={"provider": "p", "content": [{"type": "x"}]},
    )


def test_tool_result_answers_the_call_by_id() -> None:
    call = ToolCall(id="c1", name="lookup", arguments={})

    assert tool_result(call, '{"found": true}') == Message(
        role="tool", content='{"found": true}', tool_call_id="c1"
    )


def test_llm_client_protocol_accepts_any_object_with_complete() -> None:
    class Echo:
        def complete(self, request: LLMRequest) -> LLMReply:
            raise NotImplementedError

    assert isinstance(Echo(), LLMClient)
