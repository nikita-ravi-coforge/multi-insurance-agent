import re

import pytest

from casefile.gatekeeper import submit
from casefile.ledger import project
from casefile.rulebook import Rulebook
from casefile.schemas import EnrichmentProposal, LookupResult
from tests.builders import a_case_after_intake, a_lookup, an_enrichment_proposal


def _field(ledger: object, field: str) -> tuple[object, str, str, str]:
    fact = project(ledger.events).current[field]
    return (fact.value, fact.status, fact.source, fact.written_by)


def test_submit_enrichment_agreeing_lookup_verifies_and_supersedes_the_stated_fact(
    rulebook: Rulebook,
) -> None:
    ledger = a_case_after_intake(rulebook)
    stated = project(ledger.events).current["has_sprinklers"]

    result = submit(ledger, rulebook, "enrichment", an_enrichment_proposal())

    record = project(ledger.events)
    assert result.committed is True
    assert _field(ledger, "has_sprinklers") == (
        True,
        "verified",
        "property_record",
        "enrichment_agent",
    )
    assert record.current["has_sprinklers"].supersedes == stated.fact_id
    assert stated in record.facts
    assert _field(ledger, "flood_zone") == (
        "low",
        "verified",
        "location_hazard",
        "enrichment_agent",
    )


@pytest.mark.parametrize(
    ("tool", "field", "looked_up", "status"),
    [
        ("claims_history", "prior_claims_count", 1, "conflicting"),
        ("property_record", "has_sprinklers", False, "conflicting"),
        ("property_record", "construction_type", "frame", "conflicting"),
        ("property_record", "construction_type", "Masonry", "verified"),
        ("property_record", "year_built", 2008, "verified"),
        ("property_record", "year_built", 2009, "conflicting"),
        ("property_record", "kitchen_suppression", True, "verified"),
    ],
    ids=[
        "claims_differ",
        "sprinklers_differ",
        "construction_differs",
        "construction_differs_only_by_case",
        "year_5_apart_within_tolerance",
        "year_6_apart",
        "field_not_material_differs",
    ],
)
def test_submit_enrichment_status_is_derived_in_code_from_the_tolerances(
    rulebook: Rulebook, tool: str, field: str, looked_up: object, status: str
) -> None:
    ledger = a_case_after_intake(rulebook)

    submit(ledger, rulebook, "enrichment", an_enrichment_proposal({tool: {field: looked_up}}))

    fact = project(ledger.events).current[field]
    assert (fact.value, fact.status) == (looked_up, status)


def test_submit_enrichment_conflict_the_model_claims_but_code_does_not_find_is_not_applied(
    rulebook: Rulebook,
) -> None:
    ledger = a_case_after_intake(rulebook)
    proposal = an_enrichment_proposal().model_copy(
        update={"conflicting_fields": ["has_sprinklers"]}
    )

    submit(ledger, rulebook, "enrichment", proposal)

    assert project(ledger.events).current["has_sprinklers"].status == "verified"
    assert ledger.events[-1].data["conflicts"] == []


def test_submit_enrichment_records_the_conflicts_code_found(rulebook: Rulebook) -> None:
    ledger = a_case_after_intake(rulebook)

    submit(
        ledger,
        rulebook,
        "enrichment",
        an_enrichment_proposal({"claims_history": {"prior_claims_count": 2}}),
    )

    assert ledger.events[-1].data["conflicts"] == ["prior_claims_count"]


def test_submit_enrichment_stated_value_missing_takes_the_lookup_value_as_verified(
    rulebook: Rulebook,
) -> None:
    ledger = a_case_after_intake(rulebook, {"year_built": None})

    submit(ledger, rulebook, "enrichment", an_enrichment_proposal())

    assert _field(ledger, "year_built")[:2] == (2003, "verified")


@pytest.mark.parametrize(
    "proposal",
    [
        EnrichmentProposal(
            lookups=[
                a_lookup("property_record", found=False),
                a_lookup("claims_history"),
                a_lookup("location_hazard"),
            ],
            conflicting_fields=[],
        ),
        an_enrichment_proposal(skip=("property_record",)),
    ],
    ids=["lookup_returned_not_found", "lookup_never_called"],
)
def test_submit_enrichment_lookup_without_a_result_is_recorded_as_a_missing_fact(
    rulebook: Rulebook, proposal: EnrichmentProposal
) -> None:
    ledger = a_case_after_intake(rulebook)

    result = submit(ledger, rulebook, "enrichment", proposal)

    assert result.committed is True
    assert _field(ledger, "lookup.property_record") == (
        None,
        "missing",
        "property_record",
        "enrichment_agent",
    )
    assert project(ledger.events).current["has_sprinklers"].status == "self_reported"


def test_submit_enrichment_same_tool_called_twice_uses_the_last_result(rulebook: Rulebook) -> None:
    ledger = a_case_after_intake(rulebook)
    lookups = [a_lookup("location_hazard", found=False), a_lookup("location_hazard")]
    lookups += [a_lookup("property_record"), a_lookup("claims_history")]

    submit(
        ledger, rulebook, "enrichment", EnrichmentProposal(lookups=lookups, conflicting_fields=[])
    )

    current = project(ledger.events).current
    assert current["flood_zone"].status == "verified"
    assert "lookup.location_hazard" not in current


@pytest.mark.parametrize(
    ("lookups", "names"),
    [
        ([a_lookup("location_hazard")] * 5, "at most 4"),
        (
            [a_lookup("location_hazard", {"has_sprinklers": True})],
            "location_hazard.*has_sprinklers",
        ),
        ([a_lookup("claims_history", {"prior_claims_count": "one"})], "prior_claims_count.*number"),
        (
            [
                LookupResult(
                    tool="claims_history",
                    arguments={},
                    found=False,
                    values={"fire_claims_count": 1},
                )
            ],
            "claims_history.*not found.*values",
        ),
    ],
    ids=["five_tool_calls", "field_the_tool_does_not_own", "wrong_kind", "not_found_with_values"],
)
def test_submit_bad_enrichment_is_rejected_and_writes_no_fact(
    rulebook: Rulebook, lookups: list[LookupResult], names: str
) -> None:
    ledger = a_case_after_intake(rulebook)
    before = project(ledger.events).facts

    result = submit(
        ledger, rulebook, "enrichment", EnrichmentProposal(lookups=lookups, conflicting_fields=[])
    )

    assert result.committed is False
    assert len(result.reasons) == 1
    assert re.search(names, result.reasons[0])
    assert project(ledger.events).facts == before
