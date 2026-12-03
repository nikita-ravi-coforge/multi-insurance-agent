"""Behavior specific to the Anthropic adapter: thinking, exact replay, SDK construction."""

from typing import Any

import anthropic
import pytest

from casefile.llm.adapters.anthropic import AnthropicAdapter
from casefile.llm.port import LLMRequest, Message, ToolSpec, tool_result
from casefile.llm.settings import SettingsError
from tests.llm.harness import MODELS, AnthropicHarness, StubSDK, settings

H = AnthropicHarness()
LOOKUP = ToolSpec(name="lookup", description="d", parameters={"type": "object", "properties": {}})


def _request(tier: str = "fast", **overrides: object) -> LLMRequest:
    fields = {
        "tier": tier,
        "step": "s",
        "system": "",
        "messages": [Message(role="user", content="hi")],
    }
    return LLMRequest(**(fields | overrides))


@pytest.mark.parametrize(
    ("setting", "supported", "sent"),
    [
        ("off", ("adaptive", "disabled"), {"type": "disabled"}),
        ("off", ("adaptive", "between_tools"), {"type": "between_tools"}),
        ("off", ("adaptive", "between_tools", "disabled"), {"type": "disabled"}),
        ("on", ("adaptive", "disabled"), {"type": "adaptive"}),
        ("on", ("adaptive",), {"type": "adaptive"}),
    ],
    ids=[
        "off_model_accepts_disabled",
        "off_model_accepts_only_between_tools",
        "off_prefers_fully_disabled",
        "on_model_can_disable",
        "on_model_always_thinks",
    ],
)
def test_anthropic_thinking_setting_is_sent_in_the_form_the_model_accepts(
    setting: str, supported: tuple[str, ...], sent: dict[str, str]
) -> None:
    sdk = StubSDK(H.text("hi"), thinking_types=supported)

    H.adapter(sdk, thinking=setting).complete(_request())

    assert sdk.calls[0]["thinking"] == sent


def test_anthropic_thinking_off_on_a_model_that_always_thinks_fails_before_any_call() -> None:
    sdk = StubSDK(H.text("hi"), thinking_types=("adaptive",))

    with pytest.raises(SettingsError, match="small-1.*cannot turn thinking off.*THINKING=on"):
        H.adapter(sdk, thinking="off").validate()

    assert sdk.calls == []


def test_anthropic_thinking_on_for_a_model_without_adaptive_thinking_fails_clearly() -> None:
    sdk = StubSDK(thinking_types=("disabled", "enabled"))

    with pytest.raises(SettingsError, match="small-1.*adaptive"):
        H.adapter(sdk, thinking="on").validate()


def test_anthropic_validate_checks_each_configured_model_once() -> None:
    sdk = StubSDK(H.text("a"), H.text("b"), thinking_types=("adaptive", "disabled"))
    adapter = H.adapter(sdk)

    adapter.validate()
    adapter.complete(_request("fast"))
    adapter.complete(_request("strong"))

    assert sorted(sdk.capability_lookups) == ["big-1", "small-1"]


def test_anthropic_capabilities_are_cached_per_model_across_adapters() -> None:
    first, second = StubSDK(thinking_types=("disabled",)), StubSDK(thinking_types=("disabled",))

    H.adapter(first).validate()
    H.adapter(second).validate()

    assert (sorted(first.capability_lookups), second.capability_lookups) == (
        ["big-1", "small-1"],
        [],
    )


def test_anthropic_capability_lookup_uses_a_short_timeout() -> None:
    sdk = StubSDK(thinking_types=("disabled",))

    H.adapter(sdk).validate()

    assert sdk.capability_timeouts == [5.0, 5.0]


def test_anthropic_validate_capability_lookup_failure_is_a_settings_error() -> None:
    sdk = StubSDK()
    sdk.models.retrieve = lambda model, timeout: (_ for _ in ()).throw(H.error("connection"))

    with pytest.raises(SettingsError, match="small-1"):
        H.adapter(sdk).validate()


def test_anthropic_thinking_tokens_are_counted_in_output_tokens_but_not_in_text() -> None:
    blocks = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "text", "text": "answer"},
    ]
    response = H.response(blocks, usage={"input_tokens": 50, "output_tokens": 900})
    sdk = StubSDK(response, thinking_types=("adaptive",))

    reply = H.adapter(sdk, thinking="on").complete(_request())

    assert (reply.text, reply.output_tokens) == ("answer", 900)


def test_anthropic_tool_loop_replays_thinking_blocks_unchanged() -> None:
    blocks = [
        {"type": "thinking", "thinking": "checking the record", "signature": "sig-1"},
        {"type": "tool_use", "id": "c1", "name": "lookup", "input": {}},
    ]
    first_response = H.response(blocks, stop_reason="tool_use")
    sdk = StubSDK(first_response, H.text("done"), thinking_types=("between_tools",))
    adapter = H.adapter(sdk)
    first = adapter.complete(_request(tools=[LOOKUP]))
    history = [*_request().messages, first.message, tool_result(first.tool_calls[0], "{}")]

    adapter.complete(_request(tools=[LOOKUP], messages=history))

    assert sdk.calls[1]["messages"][1] == {"role": "assistant", "content": blocks}


def test_anthropic_empty_system_prompt_is_not_sent() -> None:
    sdk = StubSDK(H.text("hi"))

    H.adapter(sdk).complete(_request())

    assert "system" not in sdk.calls[0]


def test_anthropic_sdk_is_built_without_its_own_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[dict[str, Any]] = []
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kwargs: built.append(kwargs))

    AnthropicAdapter(MODELS, settings(base_url="http://proxy.invalid"))

    assert built == [{"timeout": 30.0, "max_retries": 0, "base_url": "http://proxy.invalid"}]
