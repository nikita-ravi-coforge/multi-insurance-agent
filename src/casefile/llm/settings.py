"""Model-layer settings: the environment over the defaults in `config/models.yaml`.

Names no provider and no model. A blank variable means "use the default".
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from casefile.llm.port import Tier

DEFAULT_MODELS_PATH = Path("config/models.yaml")


class SettingsError(Exception):
    """A setting is missing or invalid. Raised at startup, before any model call."""


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str
    model_fast: str
    model_strong: str
    fallback_provider: str
    fallback_model_fast: str
    fallback_model_strong: str
    timeout_s: float
    max_retries: int
    thinking: Literal["off", "on"]
    base_url: str | None
    # The fallback provider's own server. None means: the provider's default, or the
    # primary's base URL when the fallback is on the same provider.
    fallback_base_url: str | None = None

    def model_for(self, tier: Tier) -> str:
        return {"fast": self.model_fast, "strong": self.model_strong}[tier]

    def fallback_model_for(self, tier: Tier) -> str:
        return {"fast": self.fallback_model_fast, "strong": self.fallback_model_strong}[tier]


def _read_defaults(path: Path) -> dict[str, Any]:
    try:
        return yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError) as error:
        raise SettingsError(f"cannot read model defaults {path}: {error}") from error


def _pick(env: Mapping[str, str], name: str, default: object) -> str | None:
    """The variable if it is set and not blank, otherwise the default as text."""
    value = env.get(name, "").strip()
    if value:
        return value
    if isinstance(default, bool):  # unquoted YAML off/on arrives as a boolean
        return "on" if default else "off"
    return None if default is None else str(default)


def _model(env: Mapping[str, str], name: str, default: object, tier: Tier) -> str:
    model = _pick(env, name, default)
    if model is None:
        raise SettingsError(f"no model for the {tier} tier: set {name}")
    return model


def _thinking(env: Mapping[str, str], default: object) -> str:
    name = "CASEFILE_LLM_THINKING"
    value = _pick(env, name, default)
    if value not in ("off", "on"):
        raise SettingsError(f"{name} must be 'off' or 'on', got {value!r}")
    return value


def _timeout(env: Mapping[str, str], default: object) -> float:
    name = "CASEFILE_LLM_TIMEOUT_S"
    value = _pick(env, name, default)
    try:
        timeout = float(value)
    except (TypeError, ValueError):
        raise SettingsError(f"{name} must be a number of seconds, got {value!r}") from None
    if timeout <= 0:
        raise SettingsError(f"{name} must be greater than 0, got {value!r}")
    return timeout


def _retries(env: Mapping[str, str], default: object) -> int:
    name = "CASEFILE_LLM_MAX_RETRIES"
    value = _pick(env, name, default)
    try:
        retries = int(value)
    except (TypeError, ValueError):
        raise SettingsError(f"{name} must be a whole number, got {value!r}") from None
    if retries < 0:
        raise SettingsError(f"{name} must be 0 or more, got {value!r}")
    return retries


def _fallback(
    env: Mapping[str, str], defaults: dict[str, Any], primary: Settings
) -> dict[str, Any]:
    """Where a call goes after the primary runs out of retries.

    On the same provider a blank model means the other tier's model, so the fallback is
    always a different one. On another provider both models must be named: the primary's
    model ids mean nothing there.
    """
    provider = _pick(env, "CASEFILE_FALLBACK_PROVIDER", defaults.get("provider"))
    provider = provider or primary.provider
    names = {"fast": "CASEFILE_FALLBACK_MODEL_FAST", "strong": "CASEFILE_FALLBACK_MODEL_STRONG"}
    models = {tier: _pick(env, name, defaults.get(tier)) for tier, name in names.items()}
    unset = [names[tier] for tier, model in models.items() if model is None]
    if unset and provider != primary.provider:
        raise SettingsError(
            f"the fallback provider {provider!r} needs its own models: set {', '.join(unset)}"
        )
    return {
        "fallback_provider": provider,
        "fallback_model_fast": models["fast"] or primary.model_strong,
        "fallback_model_strong": models["strong"] or primary.model_fast,
        "fallback_base_url": _pick(env, "CASEFILE_FALLBACK_BASE_URL", defaults.get("base_url")),
    }


def load_settings(env: Mapping[str, str], defaults_path: Path = DEFAULT_MODELS_PATH) -> Settings:
    defaults = _read_defaults(defaults_path)
    tiers = defaults.get("tiers") or {}
    provider = _pick(env, "CASEFILE_LLM_PROVIDER", defaults.get("provider"))
    if provider is None:
        raise SettingsError("no provider: set CASEFILE_LLM_PROVIDER")
    fast = _model(env, "CASEFILE_MODEL_FAST", tiers.get("fast"), "fast")
    strong = _model(env, "CASEFILE_MODEL_STRONG", tiers.get("strong"), "strong")
    primary = Settings(
        provider=provider,
        model_fast=fast,
        model_strong=strong,
        fallback_provider=provider,
        fallback_model_fast=strong,
        fallback_model_strong=fast,
        timeout_s=_timeout(env, defaults.get("timeout_s")),
        max_retries=_retries(env, defaults.get("max_retries")),
        thinking=_thinking(env, defaults.get("thinking")),
        base_url=_pick(env, "CASEFILE_LLM_BASE_URL", defaults.get("base_url")),
    )
    return primary.model_copy(update=_fallback(env, defaults.get("fallback") or {}, primary))
