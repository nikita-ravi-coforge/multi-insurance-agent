import inspect
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from casefile import facts, schemas
from tests.builders import RULEBOOK_PATH

LLM_OUTPUT_MODELS = [
    schemas.IntakeProposal,
    schemas.EnrichmentFindings,
    schemas.RiskScoringProposal,
    schemas.RecommendationProposal,
]


def _models(module: Any) -> list[type[BaseModel]]:  # noqa: ANN401
    classes = [cls for _, cls in inspect.getmembers(module, inspect.isclass)]
    return [c for c in classes if issubclass(c, BaseModel) and c.__module__ == module.__name__]


ALL_MODELS = _models(schemas) + _models(facts)


def _objects(schema: dict[str, Any]) -> list[dict[str, Any]]:
    return [schema, *schema.get("$defs", {}).values()]


def _prohibited_words() -> set[str]:
    rulebook = yaml.safe_load(RULEBOOK_PATH.read_text())
    return set(rulebook["prohibited_attributes"]) | {"owner"}


@pytest.mark.parametrize("model", ALL_MODELS, ids=lambda m: m.__name__)
def test_model_unknown_field_forbidden(model: type[BaseModel]) -> None:
    assert model.model_config.get("extra") == "forbid"


@pytest.mark.parametrize("model", ALL_MODELS, ids=lambda m: m.__name__)
def test_model_has_no_field_for_owner_characteristics(model: type[BaseModel]) -> None:
    offending = {
        name for name in model.model_fields for word in _prohibited_words() if word in name
    }

    assert offending == set()


@pytest.mark.parametrize("model", LLM_OUTPUT_MODELS, ids=lambda m: m.__name__)
def test_llm_output_schema_every_object_is_closed_with_all_fields_required(
    model: type[BaseModel],
) -> None:
    objects = _objects(model.model_json_schema())

    assert [o.get("additionalProperties") for o in objects] == [False] * len(objects)
    assert [sorted(o["required"]) for o in objects] == [sorted(o["properties"]) for o in objects]


def test_recommendation_proposal_decision_outside_allowed_set_rejected() -> None:
    with pytest.raises(ValidationError, match="decision"):
        schemas.RecommendationProposal(decision="maybe", rationale="x", rule_ids=[], fact_ids=[])


def test_proposed_fact_verified_status_rejected_because_only_code_verifies() -> None:
    with pytest.raises(ValidationError, match="status"):
        schemas.ProposedFact(field="has_sprinklers", value=True, status="verified")


def test_intake_proposal_extra_key_from_model_rejected() -> None:
    raw = {"facts": [], "missing_fields": [], "injection_flagged": False, "approve": True}

    with pytest.raises(ValidationError, match="approve"):
        schemas.IntakeProposal.model_validate(raw)
