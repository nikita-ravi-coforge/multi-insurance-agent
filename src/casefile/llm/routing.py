"""Picks a tier for a step. Never a model: the environment maps tiers to models."""

from pathlib import Path
from typing import get_args

import yaml

from casefile.llm.port import Tier
from casefile.llm.settings import SettingsError
from casefile.paths import CONFIG_DIR


def tier_for(step: str, models_path: Path = CONFIG_DIR / "models.yaml") -> Tier:
    try:
        step_tiers = (yaml.safe_load(models_path.read_text()) or {}).get("step_tiers") or {}
    except (OSError, yaml.YAMLError) as error:
        raise SettingsError(f"cannot read step tiers from {models_path}: {error}") from error
    if step not in step_tiers:
        raise SettingsError(f"no tier is set for step {step!r} in {models_path}")
    tier = step_tiers[step]
    if tier not in get_args(Tier):
        raise SettingsError(f"step {step!r} has tier {tier!r}; it must be one of {get_args(Tier)}")
    return tier
