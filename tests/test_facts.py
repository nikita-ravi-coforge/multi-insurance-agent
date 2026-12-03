import pytest
from pydantic import ValidationError

from casefile.facts import Fact, FactStatus, current_facts, is_lookup_backed, supersede
from tests.builders import a_fact


def test_fact_unknown_field_rejected() -> None:
    with pytest.raises(ValidationError, match="extra"):
        Fact(
            fact_id="f-001",
            field="year_built",
            value=1990,
            status="verified",
            source="application",
            written_by="intake_agent",
            supersedes=None,
            owner_age=40,
        )


def test_fact_unknown_status_rejected() -> None:
    raw = a_fact("year_built", 1990).model_dump() | {"status": "probably"}

    with pytest.raises(ValidationError, match="status"):
        Fact.model_validate(raw)


def test_fact_is_immutable() -> None:
    fact = a_fact("year_built", 1990)

    with pytest.raises(ValidationError, match="frozen"):
        fact.value = 1991


def test_supersede_links_new_fact_to_old_and_keeps_field() -> None:
    old = a_fact("year_built", 1990, "self_reported", fact_id="f-001")

    new = supersede(
        old,
        fact_id="f-007",
        value=1978,
        status=FactStatus.CONFLICTING,
        source="property_record",
        written_by="enrichment_agent",
    )

    assert new == Fact(
        fact_id="f-007",
        field="year_built",
        value=1978,
        status=FactStatus.CONFLICTING,
        source="property_record",
        written_by="enrichment_agent",
        supersedes="f-001",
    )


def test_current_facts_superseded_fact_is_hidden_and_history_untouched() -> None:
    old = a_fact("year_built", 1990, "self_reported", fact_id="f-001")
    other = a_fact("flood_zone", "low", fact_id="f-002")
    new = a_fact("year_built", 1978, "conflicting", fact_id="f-003", supersedes="f-001")
    history = [old, other, new]

    current = current_facts(history)

    assert current == {"flood_zone": other, "year_built": new}
    assert history == [old, other, new]


@pytest.mark.parametrize(
    ("status", "expected"),
    [("verified", True), ("conflicting", True), ("self_reported", False), ("missing", False)],
    ids=["verified", "conflicting", "self_reported", "missing"],
)
def test_is_lookup_backed_by_status(status: str, expected: bool) -> None:
    assert is_lookup_backed(a_fact("has_sprinklers", False, status)) is expected
