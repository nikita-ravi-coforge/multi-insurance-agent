import pytest

from casefile.llm import registry
from casefile.llm.port import LLMClient
from casefile.llm.settings import Settings, SettingsError
from tests.llm.harness import settings


@pytest.fixture
def stub_provider(monkeypatch: pytest.MonkeyPatch) -> Settings:
    entry = {"stub": "tests.llm.stub_adapter:StubAdapter"}
    monkeypatch.setattr(registry, "ADAPTERS", registry.ADAPTERS | entry)
    return settings()


def test_build_client_gives_the_adapter_each_tiers_primary_model(stub_provider: Settings) -> None:
    client = registry.build_client(stub_provider)

    assert client.models == {"fast": "small-1", "strong": "big-1"}


def test_build_fallback_client_gives_each_tier_the_other_tiers_model(
    stub_provider: Settings,
) -> None:
    client = registry.build_fallback_client(stub_provider)

    assert client.models == {"fast": "big-1", "strong": "small-1"}


def test_build_fallback_client_uses_the_fallback_provider(stub_provider: Settings) -> None:
    mixed = stub_provider.model_copy(update={"provider": "nowhere", "fallback_provider": "stub"})

    client = registry.build_fallback_client(mixed)

    assert type(client).__name__ == "StubAdapter"


def test_build_client_validates_the_adapter_at_startup(stub_provider: Settings) -> None:
    assert registry.build_client(stub_provider).validated is True


def test_build_client_unknown_provider_fails_listing_the_known_ones() -> None:
    unknown = settings().model_copy(update={"provider": "acme"})

    with pytest.raises(SettingsError, match="acme.*anthropic.*openai_compatible"):
        registry.build_client(unknown)


@pytest.mark.parametrize("provider", sorted(registry.ADAPTERS))
def test_registry_entry_resolves_to_an_llm_client_class(provider: str) -> None:
    adapter_class = registry.adapter_class(provider)

    assert issubclass(adapter_class, LLMClient)


def test_build_fallback_client_other_provider_does_not_inherit_the_primary_base_url(
    stub_provider: Settings,
) -> None:
    mixed = stub_provider.model_copy(
        update={"provider": "nowhere", "fallback_provider": "stub", "base_url": "http://a.invalid"}
    )

    assert registry.build_fallback_client(mixed).settings.base_url is None


def test_build_fallback_client_same_provider_keeps_the_base_url(stub_provider: Settings) -> None:
    same = stub_provider.model_copy(
        update={"provider": "stub", "fallback_provider": "stub", "base_url": "http://a.invalid"}
    )

    assert registry.build_fallback_client(same).settings.base_url == "http://a.invalid"
