import pytest

from casefile.llm import registry
from casefile.llm.fake import FakeLLM, FaultInjector, parse_fault
from casefile.llm.port import LLMClient, LLMRequest, LLMRequestRejected, LLMTimeout, Message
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
    mixed = stub_provider.model_copy(
        update={
            "provider": "nowhere",
            "fallback_provider": "stub",
            "fallback_base_url": "https://spare.invalid/v1/",
        }
    )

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


def test_build_fallback_adapter_other_provider_without_its_base_url_fails_naming_the_variable(
    stub_provider: Settings,
) -> None:
    # The primary's base URL is never borrowed: it belongs to another vendor's server.
    mixed = stub_provider.model_copy(
        update={"provider": "nowhere", "fallback_provider": "stub", "base_url": "http://a.invalid"}
    )

    with pytest.raises(SettingsError, match="stub.*CASEFILE_FALLBACK_BASE_URL"):
        registry.build_fallback_adapter(mixed)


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


def test_compose_with_a_fallback_client_uses_it_after_the_primary_and_labels_it(
    stub_provider: Settings,
) -> None:
    primary = FakeLLM({"risk_scoring": [LLMTimeout("slow")] * 3})
    fallback = FakeLLM({"risk_scoring": [LLMTimeout("also slow")]})

    client = registry.compose(stub_provider, primary, fallback, sleep=lambda _: None)

    with pytest.raises(LLMTimeout, match="also slow") as raised:
        client.complete(REQUEST)
    assert [(a.role, a.model) for a in raised.value.attempts] == [
        *[("primary", stub_provider.model_strong)] * 3,
        ("fallback", stub_provider.fallback_model_strong),
    ]


def test_compose_wraps_the_fallback_client_too_so_one_fault_covers_both() -> None:
    fault = parse_fault("risk_scoring:timeout")
    primary, fallback = FakeLLM({"risk_scoring": ["a"]}), FakeLLM({"risk_scoring": ["b"]})

    client = registry.compose(
        settings(), primary, fallback, wrap=lambda c: FaultInjector(c, fault), sleep=lambda _: None
    )

    with pytest.raises(LLMTimeout):
        client.complete(REQUEST)
    assert (primary.requests, fallback.requests) == ([], [])


def test_build_client_builds_the_fallback_adapter_and_reaches_it(
    stub_provider: Settings,
) -> None:
    fault = parse_fault("risk_scoring:timeout:3")

    client = registry.build_client(
        stub_provider, wrap=lambda c: FaultInjector(c, fault), sleep=lambda _: None
    )

    # Three injected timeouts use up the primary; the fourth call reaches the stub
    # fallback adapter, whose own error shows it was asked.
    with pytest.raises(NotImplementedError):
        client.complete(REQUEST)
    assert fault.remaining == 0


def test_compose_sends_a_rejected_request_to_the_fallback_only_on_another_provider(
    stub_provider: Settings,
) -> None:
    other = stub_provider.model_copy(update={"fallback_provider": "elsewhere"})

    def asked(configured: Settings) -> int:
        primary = FakeLLM({"risk_scoring": [LLMRequestRejected("401")]})
        fallback = FakeLLM({"risk_scoring": ["ok"]})
        client = registry.compose(configured, primary, fallback, sleep=lambda _: None)
        try:
            client.complete(REQUEST)
        except LLMRequestRejected:
            pass
        return len(fallback.requests)

    assert (asked(stub_provider), asked(other)) == (0, 1)


# --- The fallback's own server -----------------------------------------------------------


def test_build_fallback_adapter_other_provider_is_given_the_fallback_base_url(
    stub_provider: Settings,
) -> None:
    mixed = stub_provider.model_copy(
        update={
            "provider": "nowhere",
            "fallback_provider": "stub",
            "base_url": "http://primary.invalid",
            "fallback_base_url": "https://spare.invalid/v1/",
        }
    )

    assert registry.build_fallback_adapter(mixed).settings.base_url == "https://spare.invalid/v1/"


def test_build_fallback_adapter_same_provider_prefers_the_fallback_base_url_when_set(
    stub_provider: Settings,
) -> None:
    same = stub_provider.model_copy(
        update={"base_url": "http://primary.invalid", "fallback_base_url": "http://spare.invalid"}
    )

    assert registry.build_fallback_adapter(same).settings.base_url == "http://spare.invalid"


def test_build_adapter_primary_never_uses_the_fallback_base_url(stub_provider: Settings) -> None:
    both = stub_provider.model_copy(update={"fallback_base_url": "http://spare.invalid"})

    assert registry.build_adapter(both).settings.base_url is None


def test_compose_labels_each_attempt_with_the_provider_from_the_settings(
    stub_provider: Settings,
) -> None:
    mixed = stub_provider.model_copy(
        update={"provider": "vendor-a", "fallback_provider": "vendor-b"}
    )
    primary = FakeLLM({"risk_scoring": [LLMTimeout("slow")] * 3})
    fallback = FakeLLM({"risk_scoring": ["answer"]})

    reply = registry.compose(mixed, primary, fallback, sleep=lambda _: None).complete(REQUEST)

    assert [(a.role, a.provider) for a in reply.attempts] == [
        *[("primary", "vendor-a")] * 3,
        ("fallback", "vendor-b"),
    ]


# --- Which variable holds a provider's key ------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "variable"),
    [("anthropic", "ANTHROPIC_API_KEY"), ("openai_compatible", "OPENAI_API_KEY")],
)
def test_key_variable_names_the_environment_variable_each_provider_reads(
    provider: str, variable: str
) -> None:
    assert registry.key_variable(provider) == variable


@pytest.mark.parametrize("provider", ["acme", None])
def test_key_variable_of_a_provider_it_does_not_know_is_none(provider: str | None) -> None:
    assert registry.key_variable(provider) is None
