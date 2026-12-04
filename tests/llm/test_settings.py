from pathlib import Path

import pytest
import yaml

from casefile.llm.settings import Settings, SettingsError, load_settings
from tests.builders import REPO_ROOT

DEFAULTS = {
    "provider": "prov-a",
    "tiers": {"fast": "small-1", "strong": "big-1"},
    "fallback": {"provider": None, "fast": None, "strong": None},
    "timeout_s": 30,
    "max_retries": 2,
    "thinking": "off",
}


def _defaults(tmp_path: Path, **changes: object) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(DEFAULTS | changes))
    return path


def test_load_settings_empty_environment_uses_file_defaults(tmp_path: Path) -> None:
    settings = load_settings({}, _defaults(tmp_path))

    assert settings == Settings(
        provider="prov-a",
        model_fast="small-1",
        model_strong="big-1",
        fallback_provider="prov-a",
        fallback_model_fast="big-1",
        fallback_model_strong="small-1",
        timeout_s=30.0,
        max_retries=2,
        thinking="off",
        base_url=None,
    )


def test_load_settings_environment_overrides_every_default(tmp_path: Path) -> None:
    env = {
        "CASEFILE_LLM_PROVIDER": "prov-b",
        "CASEFILE_MODEL_FAST": "small-2",
        "CASEFILE_MODEL_STRONG": "big-2",
        "CASEFILE_FALLBACK_PROVIDER": "prov-c",
        "CASEFILE_FALLBACK_MODEL_FAST": "spare-fast",
        "CASEFILE_FALLBACK_MODEL_STRONG": "spare-strong",
        "CASEFILE_LLM_TIMEOUT_S": "12.5",
        "CASEFILE_LLM_MAX_RETRIES": "0",
        "CASEFILE_LLM_THINKING": "on",
        "CASEFILE_LLM_BASE_URL": "http://localhost:1234/v1",
    }

    settings = load_settings(env, _defaults(tmp_path))

    assert settings == Settings(
        provider="prov-b",
        model_fast="small-2",
        model_strong="big-2",
        fallback_provider="prov-c",
        fallback_model_fast="spare-fast",
        fallback_model_strong="spare-strong",
        timeout_s=12.5,
        max_retries=0,
        thinking="on",
        base_url="http://localhost:1234/v1",
    )


def test_load_settings_blank_variable_means_use_the_default(tmp_path: Path) -> None:
    settings = load_settings({"CASEFILE_MODEL_FAST": "  "}, _defaults(tmp_path))

    assert settings.model_fast == "small-1"


def test_load_settings_each_tier_falls_back_to_the_other_tiers_effective_model(
    tmp_path: Path,
) -> None:
    settings = load_settings({"CASEFILE_MODEL_STRONG": "big-9"}, _defaults(tmp_path))

    assert (settings.fallback_model_fast, settings.fallback_model_strong) == ("big-9", "small-1")


def test_load_settings_model_for_and_fallback_model_for_pick_by_tier(tmp_path: Path) -> None:
    settings = load_settings({}, _defaults(tmp_path))

    picked = [settings.model_for("fast"), settings.model_for("strong")]
    spare = [settings.fallback_model_for("fast"), settings.fallback_model_for("strong")]

    assert (picked, spare) == (["small-1", "big-1"], ["big-1", "small-1"])


@pytest.mark.parametrize("yaml_value", [False, True], ids=["bare_off", "bare_on"])
def test_load_settings_unquoted_yaml_off_or_on_is_read_as_the_word(
    tmp_path: Path, yaml_value: bool
) -> None:
    settings = load_settings({}, _defaults(tmp_path, thinking=yaml_value))

    assert settings.thinking == ("on" if yaml_value else "off")


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"CASEFILE_LLM_THINKING": "maybe"}, "CASEFILE_LLM_THINKING.*'off' or 'on'.*maybe"),
        ({"CASEFILE_LLM_TIMEOUT_S": "soon"}, "CASEFILE_LLM_TIMEOUT_S.*number.*soon"),
        ({"CASEFILE_LLM_TIMEOUT_S": "0"}, "CASEFILE_LLM_TIMEOUT_S.*greater than 0"),
        ({"CASEFILE_LLM_MAX_RETRIES": "2.5"}, "CASEFILE_LLM_MAX_RETRIES.*whole number.*2.5"),
        ({"CASEFILE_LLM_MAX_RETRIES": "-1"}, "CASEFILE_LLM_MAX_RETRIES.*0 or more"),
    ],
    ids=["thinking_word", "timeout_text", "timeout_zero", "retries_fraction", "retries_negative"],
)
def test_load_settings_bad_value_fails_naming_the_variable(
    tmp_path: Path, env: dict[str, str], message: str
) -> None:
    with pytest.raises(SettingsError, match=message):
        load_settings(env, _defaults(tmp_path))


def test_load_settings_no_model_for_a_tier_fails_naming_the_variable(tmp_path: Path) -> None:
    path = _defaults(tmp_path, tiers={"fast": "small-1", "strong": None})

    with pytest.raises(SettingsError, match="strong tier.*CASEFILE_MODEL_STRONG"):
        load_settings({}, path)


def test_load_settings_missing_defaults_file_fails_with_path(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="absent.yaml"):
        load_settings({}, tmp_path / "absent.yaml")


def test_load_settings_repository_defaults_load_with_thinking_off() -> None:
    settings = load_settings({}, REPO_ROOT / "config" / "models.yaml")

    assert settings.thinking == "off"


def test_load_settings_repository_defaults_put_the_fallback_on_another_provider() -> None:
    settings = load_settings({}, REPO_ROOT / "config" / "models.yaml")

    primary = {settings.model_fast, settings.model_strong}
    assert settings.fallback_provider != settings.provider
    assert primary.isdisjoint({settings.fallback_model_fast, settings.fallback_model_strong})


def test_load_settings_repository_defaults_hold_no_server_address_for_the_fallback() -> None:
    # The base URL names an account's own resource, so it lives in .env with the key.
    settings = load_settings({}, REPO_ROOT / "config" / "models.yaml")

    assert (settings.base_url, settings.fallback_base_url) == (None, None)


# --- A fallback on another provider ------------------------------------------------------

OTHER_VENDOR = {
    "CASEFILE_FALLBACK_PROVIDER": "prov-c",
    "CASEFILE_FALLBACK_MODEL_FAST": "spare-fast",
    "CASEFILE_FALLBACK_MODEL_STRONG": "spare-strong",
}


def test_load_settings_reads_the_fallback_base_url_from_the_environment(tmp_path: Path) -> None:
    env = OTHER_VENDOR | {"CASEFILE_FALLBACK_BASE_URL": "https://spare.invalid/v1/"}

    settings = load_settings(env, _defaults(tmp_path))

    assert (settings.fallback_base_url, settings.base_url) == ("https://spare.invalid/v1/", None)


def test_load_settings_reads_the_fallback_base_url_from_the_defaults_file(tmp_path: Path) -> None:
    fallback = {"provider": "prov-c", "fast": "f", "strong": "s", "base_url": "https://d.invalid/"}

    settings = load_settings({}, _defaults(tmp_path, fallback=fallback))

    assert settings.fallback_base_url == "https://d.invalid/"


def test_load_settings_without_a_fallback_base_url_has_none(tmp_path: Path) -> None:
    assert load_settings({}, _defaults(tmp_path)).fallback_base_url is None


@pytest.mark.parametrize(
    "missing", ["CASEFILE_FALLBACK_MODEL_FAST", "CASEFILE_FALLBACK_MODEL_STRONG"]
)
def test_load_settings_fallback_on_another_provider_without_its_own_model_fails_at_startup(
    tmp_path: Path, missing: str
) -> None:
    env = {name: value for name, value in OTHER_VENDOR.items() if name != missing}

    # Otherwise the primary provider's model id would be sent to the other provider.
    with pytest.raises(SettingsError, match=f"prov-c.*{missing}"):
        load_settings(env, _defaults(tmp_path))


def test_load_settings_fallback_on_the_same_provider_still_defaults_to_the_other_tier(
    tmp_path: Path,
) -> None:
    settings = load_settings({"CASEFILE_FALLBACK_PROVIDER": "prov-a"}, _defaults(tmp_path))

    assert (settings.fallback_model_fast, settings.fallback_model_strong) == ("big-1", "small-1")
