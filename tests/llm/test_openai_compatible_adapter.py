"""Behavior specific to the OpenAI-compatible adapter."""

from typing import Any

import openai
import pytest

from casefile.llm.adapters.openai_compatible import OpenAICompatibleAdapter
from casefile.llm.port import LLMBadReply, LLMRequest, Message
from casefile.llm.settings import SettingsError
from tests.llm.harness import MODELS, OpenAIHarness, StubSDK, settings

H = OpenAIHarness()


def _request(**overrides: object) -> LLMRequest:
    fields = {
        "tier": "fast",
        "step": "s",
        "system": "Be brief.",
        "messages": [Message(role="user", content="hi")],
    }
    return LLMRequest(**(fields | overrides))


def test_openai_compatible_system_prompt_is_sent_as_the_first_message() -> None:
    sdk = StubSDK(H.text("hi"))

    H.adapter(sdk).complete(_request())

    assert sdk.calls[0]["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
    ]


def test_openai_compatible_thinking_off_sends_no_reasoning_parameter() -> None:
    sdk = StubSDK(H.text("hi"))

    H.adapter(sdk, thinking="off").complete(_request())

    assert sorted(sdk.calls[0]) == ["max_completion_tokens", "messages", "model"]


def test_openai_compatible_output_limit_is_sent_as_max_completion_tokens() -> None:
    # Recorded 2026-12-04 from two hosted models: "Unsupported parameter: 'max_tokens' is
    # not supported with this model. Use 'max_completion_tokens' instead."
    sdk = StubSDK(H.text("hi"))

    H.adapter(sdk).complete(_request())

    assert sdk.calls[0]["max_completion_tokens"] == _request().max_output_tokens
    assert "max_tokens" not in sdk.calls[0]


def test_openai_compatible_thinking_on_is_refused_at_startup() -> None:
    with pytest.raises(SettingsError, match="CASEFILE_LLM_THINKING=on.*not supported"):
        H.adapter(StubSDK(), thinking="on").validate()


def test_openai_compatible_reasoning_tokens_are_inside_reported_output_tokens() -> None:
    details = {"reasoning_tokens": 400}
    response = H.response(
        {"content": "hi"}, completion_tokens=450, completion_tokens_details=details
    )
    sdk = StubSDK(response)

    reply = H.adapter(sdk).complete(_request())

    assert reply.output_tokens == 450


def test_openai_compatible_tool_arguments_that_are_not_json_raise_bad_reply() -> None:
    function = {"name": "lookup", "arguments": "{zip: oops"}
    call = {"id": "c1", "type": "function", "function": function}
    sdk = StubSDK(H.response({"content": None, "tool_calls": [call]}, finish_reason="tool_calls"))

    with pytest.raises(LLMBadReply, match="lookup"):
        H.adapter(sdk).complete(_request())


def test_openai_compatible_sdk_is_built_without_its_own_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[dict[str, Any]] = []
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: built.append(kwargs))

    OpenAICompatibleAdapter(MODELS, settings(base_url="http://localhost:1234/v1"))

    assert built == [{"timeout": 30.0, "max_retries": 0, "base_url": "http://localhost:1234/v1"}]


# --- The API key ------------------------------------------------------------------------


def _real_adapter(monkeypatch: pytest.MonkeyPatch) -> OpenAICompatibleAdapter:
    """An adapter that builds its own SDK client (a recording stand-in for the constructor)."""
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: object())
    return OpenAICompatibleAdapter(MODELS, settings())


@pytest.mark.parametrize("value", [None, "", "   "], ids=["unset", "empty", "blank"])
def test_openai_compatible_without_its_api_key_fails_at_startup_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    if value is not None:
        monkeypatch.setenv("OPENAI_API_KEY", value)

    with pytest.raises(SettingsError, match="OPENAI_API_KEY"):
        _real_adapter(monkeypatch).validate()


def test_openai_compatible_with_its_api_key_set_passes_the_startup_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")

    _real_adapter(monkeypatch).validate()


def test_openai_compatible_given_an_sdk_client_does_not_ask_for_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    H.adapter(StubSDK()).validate()


# --- Reasoning tokens -------------------------------------------------------------------


def test_openai_compatible_reports_the_reasoning_tokens_the_server_counted() -> None:
    details = {"reasoning_tokens": 400}
    sdk = StubSDK(
        H.response({"content": "hi"}, completion_tokens=450, completion_tokens_details=details)
    )

    reply = H.adapter(sdk).complete(_request())

    # Still part of output for cost: the count is extra information, not an extra charge.
    assert (reply.output_tokens, reply.reasoning_tokens) == (450, 400)


def test_openai_compatible_reports_zero_reasoning_tokens_when_the_server_says_zero() -> None:
    sdk = StubSDK(H.response({"content": "hi"}, completion_tokens_details={"reasoning_tokens": 0}))

    assert H.adapter(sdk).complete(_request()).reasoning_tokens == 0


def test_openai_compatible_server_that_reports_no_reasoning_count_gives_none() -> None:
    sdk = StubSDK(H.text("hi"))

    assert H.adapter(sdk).complete(_request()).reasoning_tokens is None
