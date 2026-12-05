"""Maps a provider name to its adapter. Adding a provider is one line here.

Adapters are imported by name only when chosen, so an unused provider's SDK is never loaded.
"""

import time
from collections.abc import Callable
from importlib import import_module

from casefile.llm.port import LLMClient
from casefile.llm.resilient import Resilient, Route
from casefile.llm.settings import Settings, SettingsError

ADAPTERS: dict[str, str] = {
    "anthropic": "casefile.llm.adapters.anthropic:AnthropicAdapter",
    "openai_compatible": "casefile.llm.adapters.openai_compatible:OpenAICompatibleAdapter",
}


def adapter_class(provider: str) -> type:
    if provider not in ADAPTERS:
        known = ", ".join(sorted(ADAPTERS))
        raise SettingsError(f"unknown provider {provider!r}; known providers: {known}")
    module_name, class_name = ADAPTERS[provider].split(":")
    return getattr(import_module(module_name), class_name)


def key_variable(provider: str | None) -> str | None:
    """The environment variable a provider's SDK reads its API key from, if we know it."""
    if provider not in ADAPTERS:
        return None
    module = import_module(ADAPTERS[provider].split(":")[0])
    return getattr(module, "KEY_VARIABLE", None)


def _build(provider: str, models: dict[str, str], settings: Settings) -> LLMClient:
    adapter = adapter_class(provider)(models, settings)
    adapter.validate()
    return adapter


def build_adapter(settings: Settings) -> LLMClient:
    """The primary adapter: each tier on its own model."""
    models = {"fast": settings.model_fast, "strong": settings.model_strong}
    return _build(settings.provider, models, settings)


def build_fallback_adapter(settings: Settings) -> LLMClient:
    """The adapter used after the primary runs out of retries: each tier's fallback model."""
    models = {"fast": settings.fallback_model_fast, "strong": settings.fallback_model_strong}
    # The primary's base URL belongs to the primary provider's server and is never borrowed.
    same_provider = settings.fallback_provider == settings.provider
    base_url = settings.fallback_base_url or (settings.base_url if same_provider else None)
    if base_url is None and not same_provider:
        raise SettingsError(
            f"the fallback provider {settings.fallback_provider!r} needs its server address: "
            "set CASEFILE_FALLBACK_BASE_URL in .env"
        )
    settings = settings.model_copy(update={"base_url": base_url})
    return _build(settings.fallback_provider, models, settings)


Wrap = Callable[[LLMClient], LLMClient]


def _unwrapped(client: LLMClient) -> LLMClient:
    return client


def compose(
    settings: Settings,
    primary: LLMClient,
    fallback: LLMClient | None = None,
    *,
    wrap: Wrap = _unwrapped,
    sleep: Callable[[float], None] = time.sleep,
) -> Resilient:
    """Retry and fallback around bare clients. `wrap` goes around each (fault injection)."""
    models = {"fast": settings.model_fast, "strong": settings.model_strong}
    others = {"fast": settings.fallback_model_fast, "strong": settings.fallback_model_strong}
    return Resilient(
        Route(wrap(primary), models, settings.provider),
        Route(wrap(fallback), others, settings.fallback_provider) if fallback is not None else None,
        max_retries=settings.max_retries,
        sleep=sleep,
        # A rejected request is a configuration error on its provider; another provider
        # has its own configuration and may still answer.
        fallback_on_rejection=settings.fallback_provider != settings.provider,
    )


def build_client(
    settings: Settings, *, wrap: Wrap = _unwrapped, sleep: Callable[[float], None] = time.sleep
) -> LLMClient:
    """What the pipeline is given: the configured adapters inside the retry layer."""
    adapters = (build_adapter(settings), build_fallback_adapter(settings))
    return compose(settings, *adapters, wrap=wrap, sleep=sleep)
