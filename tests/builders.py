"""Builders for test inputs. A test should show only the fields that matter to it."""

from pathlib import Path
from typing import Any

from casefile.facts import Fact, FactStatus

REPO_ROOT = Path(__file__).resolve().parents[1]
RULEBOOK_PATH = REPO_ROOT / "config" / "underwriting_rules.yaml"


def a_fact(field: str, value: Any, status: str = "verified", **overrides: Any) -> Fact:  # noqa: ANN401
    defaults: dict[str, Any] = {
        "fact_id": f"f-{field}",
        "field": field,
        "value": value,
        "status": FactStatus(status),
        "source": "test",
        "written_by": "test",
        "supersedes": None,
    }
    return Fact(**(defaults | overrides))


def facts_by_field(*facts: Fact) -> dict[str, Fact]:
    return {fact.field: fact for fact in facts}


def verified(**values: Any) -> dict[str, Fact]:  # noqa: ANN401
    """Verified facts keyed by field, for example verified(flood_zone="high")."""
    return facts_by_field(*(a_fact(field, value) for field, value in values.items()))


def self_reported(**values: Any) -> dict[str, Fact]:  # noqa: ANN401
    return facts_by_field(*(a_fact(f, v, "self_reported") for f, v in values.items()))
