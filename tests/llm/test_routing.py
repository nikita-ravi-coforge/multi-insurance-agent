from pathlib import Path

import pytest
import yaml

from casefile.llm.routing import tier_for
from casefile.llm.settings import SettingsError


def _models(tmp_path: Path, step_tiers: dict[str, str]) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump({"step_tiers": step_tiers}))
    return path


@pytest.mark.parametrize(("step", "tier"), [("intake", "fast"), ("risk_scoring", "strong")])
def test_tier_for_step_reads_the_tier_from_the_models_file(
    tmp_path: Path, step: str, tier: str
) -> None:
    path = _models(tmp_path, {"intake": "fast", "risk_scoring": "strong"})

    assert tier_for(step, path) == tier


def test_tier_for_every_agent_step_has_a_tier_in_the_repository_defaults() -> None:
    steps = ["intake", "enrichment", "risk_scoring", "recommendation"]

    assert {tier_for(step) for step in steps} <= {"fast", "strong"}


def test_tier_for_unknown_step_fails_naming_the_step(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="critic"):
        tier_for("critic", _models(tmp_path, {"intake": "fast"}))


def test_tier_for_value_that_is_not_a_tier_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="intake.*huge"):
        tier_for("intake", _models(tmp_path, {"intake": "huge"}))
