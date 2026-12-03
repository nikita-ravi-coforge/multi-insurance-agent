from pathlib import Path

import pytest
import yaml

from casefile.rulebook import Rulebook, RulebookError, load_rulebook
from tests.builders import RULEBOOK_PATH


def _write(tmp_path: Path, **changes: object) -> Path:
    raw = yaml.safe_load(RULEBOOK_PATH.read_text()) | changes
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_load_rulebook_real_file_exposes_version_and_rule_ids(rulebook: Rulebook) -> None:
    assert rulebook.rulebook_version == "2026.12.2"
    assert [rule.id for rule in rulebook.knockout_rules] == ["K1", "K2", "K3", "K4"]
    assert [rule.id for rule in rulebook.refer_rules] == ["R1", "R2", "R3", "R4", "R5", "R6"]
    assert len(rulebook.scoring.factors) == 12


def test_load_rulebook_k1_lists_which_inputs_must_be_verified(rulebook: Rulebook) -> None:
    k1 = rulebook.knockout_rules[0]

    assert k1.verified_inputs == ["kitchen_suppression"]
    assert k1.self_reported_inputs == ["cooking_on_premises"]


def test_load_rulebook_unknown_key_fails_with_file_name(tmp_path: Path) -> None:
    path = _write(tmp_path, auto_aprove_limit=5)

    with pytest.raises(RulebookError, match=r"(?s)rules\.yaml.*auto_aprove_limit"):
        load_rulebook(path)


def test_load_rulebook_missing_file_fails_with_path(tmp_path: Path) -> None:
    with pytest.raises(RulebookError, match="nowhere.yaml"):
        load_rulebook(tmp_path / "nowhere.yaml")
