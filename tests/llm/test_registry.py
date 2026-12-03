import pytest

from casefile.llm import registry
from casefile.llm.fake import FakeLLM, FaultInjector, parse_fault
from casefile.llm.port import LLMClient, LLMRequest, LLMTimeout, Message
from casefile.llm.resilient import Resilient
from casefile.llm.settings import Settings, SettingsError
from tests.llm.harness import settings


@pytest.fixture
def stub_provider(monkeypatch: pytest.MonkeyPatch) -> Settings:
    entry = {"stub": "tests.llm.stub_adapter:StubAdapter"}
    monkeypatch.setattr(registry, "ADAPTERS", registry.ADAPTERS | entry)
    return settings()


def test_build_adapter_gives_the_adapter_each_tiers_primary_model(stub_provider: Settings) -> None:
    client = registry.build_adapter(stub_provider)

    assert client.models == {"fast": "small-1", "strong": "big-1"}


def test_build_fallback_adapter_gives_each_tier_the_other_tiers_model(
    stub_provider: Settings,
) -> None:
    client = registry.build_fallback_adapter(stub_provider)

    assert client.models == {"fast": "big-1", "strong": "small-1"}


def test_build_fallback_adapter_uses_the_fallback_provider(stub_provider: Settings) -> None:
    mixed = stub_provider.model_copy(update={"provider": "nowhere", "fallback_provider": "stub"})

    client = registry.build_fallback_adapter(mixed)

    assert type(client).__name__ == "StubAdapter"


def test_build_adapter_validates_the_adapter_at_startup(stub_provider: Settings) -> None:
    assert registry.build_adapter(stub_provider).validated is True


def test_build_adapter_unknown_provider_fails_listing_the_known_ones() -> None:
    unknown = settings().model_copy(update={"provider": "acme"})

    with pytest.raises(SettingsError, match="acme.*anthropic.*openai_compatible"):
        registry.build_adapter(unknown)


@pytest.mark.parametrize("provider", sorted(registry.ADAPTERS))
def test_registry_entry_resolves_to_an_llm_client_class(provider: str) -> None:
    adapter_class = registry.adapter_class(provider)

    assert issubclass(adapter_class, LLMClient)


def test_build_fallback_adapter_other_provider_does_not_inherit_the_primary_base_url(
    stub_provider: Settings,
) -> None:
    mixed = stub_provider.model_copy(
        update={"provider": "nowhere", "fallback_provider": "stub", "base_url": "http://a.invalid"}
    )

    assert registry.build_fallback_adapter(mixed).settings.base_url is None


def test_build_fallback_adapter_same_provider_keeps_the_base_url(stub_provider: Settings) -> None:
    same = stub_provider.model_copy(
        update={"provider": "stub", "fallback_provider": "stub", "base_url": "http://a.invalid"}
    )

    assert registry.build_fallback_adapter(same).settings.base_url == "http://a.invalid"


# --- The composed client: retry around the adapter -------------------------------------

REQUEST = LLMRequest(
    tier="strong", step="risk_scoring", system="s", messages=[Message(role="user", content="q")]
)


def test_build_client_wraps_the_validated_adapter_in_the_retry_layer(
    stub_provider: Settings,
) -> None:
    client = registry.build_client(stub_provider)

    assert isinstance(client, Resilient)
    with pytest.raises(NotImplementedError):  # the stub adapter was reached, and is not retried
        client.complete(REQUEST)


def test_compose_retries_as_often_as_the_settings_say_and_labels_attempts_with_the_tier_model() -> (
    None
):
    waits: list[float] = []
    configured = settings().model_copy(update={"max_retries": 1})
    inner = FakeLLM({"risk_scoring": [LLMTimeout("a"), LLMTimeout("b"), "never asked"]})

    client = registry.compose(configured, inner, sleep=waits.append)

    with pytest.raises(LLMTimeout, match="b") as raised:
        client.complete(REQUEST)
    assert (len(inner.requests), waits) == (2, [0.5])
    assert {attempt.model for attempt in raised.value.attempts} == {configured.model_strong}


def test_compose_puts_the_given_wrapper_between_the_retry_layer_and_the_client() -> None:
    inner = FakeLLM({"risk_scoring": ["answer"]})
    fault = parse_fault("risk_scoring:timeout:1")

    client = registry.compose(
        settings(), inner, wrap=lambda c: FaultInjector(c, fault), sleep=lambda _: None
    )

    reply = client.complete(REQUEST)
    assert reply.text == "answer"
    assert [attempt.error for attempt in reply.attempts] == ["LLMTimeout: injected timeout", None]
