import pytest
from pydantic import BaseModel, ConfigDict

from casefile.llm.fake import FakeLLM, FakeScriptExhausted, Scripted
from casefile.llm.port import LLMBadReply, LLMClient, LLMRequest, LLMTimeout, Message, ToolCall


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str


def _request(step: str = "intake", output_model: type[BaseModel] | None = Answer) -> LLMRequest:
    messages = [Message(role="user", content="hello")]
    return LLMRequest(
        tier="fast", step=step, system="s", messages=messages, output_model=output_model
    )


def test_fake_llm_is_an_llm_client() -> None:
    assert isinstance(FakeLLM({}), LLMClient)


def test_fake_llm_scripted_dict_returns_parsed_data_and_fixed_usage() -> None:
    llm = FakeLLM({"intake": [{"label": "ok"}]})

    reply = llm.complete(_request())

    assert reply.data == Answer(label="ok")
    assert (reply.input_tokens, reply.output_tokens, reply.model) == (100, 20, "fake-model")
    assert reply.message == Message(role="assistant", content='{"label": "ok"}')


def test_fake_llm_scripted_usage_and_model_are_reported() -> None:
    llm = FakeLLM(
        {"intake": [Scripted({"label": "ok"}, input_tokens=7, output_tokens=3, model="m2")]}
    )

    reply = llm.complete(_request())

    assert (reply.input_tokens, reply.output_tokens, reply.model) == (7, 3, "m2")


def test_fake_llm_replies_are_consumed_in_order_per_step() -> None:
    llm = FakeLLM({"intake": [{"label": "first"}, {"label": "second"}], "other": [{"label": "x"}]})

    labels = [llm.complete(_request()).data.label, llm.complete(_request()).data.label]

    assert labels == ["first", "second"]


def test_fake_llm_records_every_request_it_receives() -> None:
    llm = FakeLLM({"intake": [{"label": "ok"}]})
    request = _request()

    llm.complete(request)

    assert llm.requests == [request]


def test_fake_llm_scripted_error_is_raised() -> None:
    llm = FakeLLM({"intake": [LLMTimeout("slow")]})

    with pytest.raises(LLMTimeout, match="slow"):
        llm.complete(_request())


@pytest.mark.parametrize(
    "scripted",
    ["not json", {"label": 5}, {"label": "ok", "extra": 1}, {}],
    ids=["not_json", "wrong_type", "extra_key", "missing_field"],
)
def test_fake_llm_reply_that_breaks_the_requested_model_raises_bad_reply(scripted: object) -> None:
    llm = FakeLLM({"intake": [scripted]})

    with pytest.raises(LLMBadReply):
        llm.complete(_request())


def test_fake_llm_text_reply_without_output_model_is_returned_as_text() -> None:
    llm = FakeLLM({"intake": ["plain words"]})

    reply = llm.complete(_request(output_model=None))

    assert (reply.text, reply.data, reply.tool_calls) == ("plain words", None, [])


def test_fake_llm_scripted_tool_calls_are_returned_without_parsing() -> None:
    call = ToolCall(id="c1", name="lookup", arguments={"zip": "00000"})
    llm = FakeLLM({"enrichment": [[call]]})

    reply = llm.complete(_request(step="enrichment"))

    assert (reply.tool_calls, reply.data) == ([call], None)
    assert reply.message == Message(role="assistant", tool_calls=[call])


def test_fake_llm_script_exhausted_names_the_step() -> None:
    llm = FakeLLM({"intake": []})

    with pytest.raises(FakeScriptExhausted, match="intake"):
        llm.complete(_request())
