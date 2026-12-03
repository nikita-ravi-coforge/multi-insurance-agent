import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from casefile.facts import LOOKUP_FIELDS, matches_kind
from casefile.llm.port import ToolSpec
from casefile.lookups import (
    InvalidLookupArguments,
    LookupCallError,
    Lookups,
    LookupUnavailable,
    UnknownLookupTool,
)
from casefile.lookups.transform import window_start
from casefile.schemas import LookupResult
from tests.builders import REPO_ROOT

AS_OF = date(2026, 12, 3)
ADDRESS = {"street": "5 Juniper Row", "zip": "99001"}
PROPERTY = {
    "year_built": 1984,
    "construction_type": "frame",
    "has_sprinklers": False,
    "kitchen_suppression": True,
    "last_inspection": {"date": "2026-02-01", "result": "fail", "open_violations": 3},
}


def _lookups(tmp_path: Path, **records: dict[str, Any]) -> Lookups:
    """A lookup service over small files in tmp_path; each keyword is one tool's records."""
    for tool, by_key in records.items():
        (tmp_path / f"{tool}.json").write_text(json.dumps({"_about": "test", "records": by_key}))
    return Lookups(tmp_path, as_of=AS_OF, lookback_years=5)


def test_property_record_known_address_returns_canonical_fields_with_inspection_flattened(
    tmp_path: Path,
) -> None:
    lookups = _lookups(tmp_path, property_record={"5 juniper row|99001": PROPERTY})

    result = lookups.call("property_record", ADDRESS)

    assert result == LookupResult(
        tool="property_record",
        arguments=ADDRESS,
        found=True,
        values={
            "year_built": 1984,
            "construction_type": "frame",
            "has_sprinklers": False,
            "kitchen_suppression": True,
            "inspection_result": "fail",
            "open_violations": 3,
        },
    )


def test_location_hazard_known_zip_returns_the_hazard_fields(tmp_path: Path) -> None:
    hazard = {"flood_zone": "moderate", "fire_protection_class": 6, "crime_index": "high"}
    lookups = _lookups(tmp_path, location_hazard={"99001": hazard})

    result = lookups.call("location_hazard", {"zip": "99001"})

    assert result == LookupResult(
        tool="location_hazard", arguments={"zip": "99001"}, found=True, values=hazard
    )


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("property_record", {"street": "9 Nowhere Way", "zip": "99001"}),
        ("claims_history", {"street": "5 Juniper Row", "zip": "99002"}),
        ("location_hazard", {"zip": "99002"}),
    ],
    ids=["property_record", "claims_history", "location_hazard"],
)
def test_call_absent_key_is_not_found_with_no_values(
    tmp_path: Path, tool: str, arguments: dict[str, str]
) -> None:
    lookups = _lookups(
        tmp_path,
        property_record={"5 juniper row|99001": PROPERTY},
        claims_history={"5 juniper row|99001": {"claims": []}},
        location_hazard={"99001": {}},
    )

    result = lookups.call(tool, arguments)

    assert result == LookupResult(tool=tool, arguments=arguments, found=False, values={})


def _claim(day: str, cause: str = "water") -> dict[str, Any]:
    return {"date": day, "cause": cause, "amount_paid_usd": 1000}


@pytest.mark.parametrize(
    ("claims", "prior", "fire"),
    [
        ([], 0, 0),
        ([_claim("2021-12-03")], 1, 0),
        ([_claim("2021-12-02")], 0, 0),
        ([_claim("2026-12-03")], 1, 0),
        ([_claim("2026-12-04")], 0, 0),
        ([_claim("2024-05-01", "fire"), _claim("2023-01-09"), _claim("2025-07-30", "fire")], 3, 2),
        ([_claim("2019-06-15", "fire"), _claim("2022-03-01", "fire")], 1, 1),
    ],
    ids=[
        "no_claims",
        "exactly_five_years_back_is_inside",
        "one_day_older_is_outside",
        "on_the_as_of_date_is_inside",
        "after_the_as_of_date_is_outside",
        "fire_claims_counted_separately",
        "fire_claim_outside_the_window_not_counted",
    ],
)
def test_claims_history_counts_only_claims_inside_the_lookback_window(
    tmp_path: Path, claims: list[dict[str, Any]], prior: int, fire: int
) -> None:
    lookups = _lookups(tmp_path, claims_history={"5 juniper row|99001": {"claims": claims}})

    result = lookups.call("claims_history", ADDRESS)

    assert result == LookupResult(
        tool="claims_history",
        arguments=ADDRESS,
        found=True,
        values={"prior_claims_count": prior, "fire_claims_count": fire},
    )


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("property_record", {"street": "5 JUNIPER Row", "zip": "99001"}),
        ("property_record", {"street": "  5 Juniper Row\n", "zip": " 99001 "}),
        ("claims_history", {"street": "\t5 juniper row ", "zip": "99001"}),
        ("location_hazard", {"zip": " 99001\n"}),
    ],
    ids=["street_case", "surrounding_whitespace", "claims_street_whitespace", "zip_whitespace"],
)
def test_call_key_differing_only_by_case_or_surrounding_whitespace_is_found(
    tmp_path: Path, tool: str, arguments: dict[str, str]
) -> None:
    lookups = _lookups(
        tmp_path,
        property_record={"5 juniper row|99001": PROPERTY},
        claims_history={"5 juniper row|99001": {"claims": []}},
        location_hazard={
            "99001": {"flood_zone": "low", "fire_protection_class": 2, "crime_index": "low"}
        },
    )

    result = lookups.call(tool, arguments)

    assert (result.tool, result.arguments, result.found) == (tool, arguments, True)


def _parameters(*names: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {name: {"type": "string"} for name in names},
        "required": list(names),
        "additionalProperties": False,
    }


def test_tool_specs_lists_the_three_tools_with_string_only_closed_parameters(
    tmp_path: Path,
) -> None:
    specs = _lookups(tmp_path).tool_specs()

    assert [(type(spec), spec.name, spec.parameters) for spec in specs] == [
        (ToolSpec, "property_record", _parameters("street", "zip")),
        (ToolSpec, "claims_history", _parameters("street", "zip")),
        (ToolSpec, "location_hazard", _parameters("zip")),
    ]


@pytest.mark.parametrize("tool", ["credit_score", "Property_Record", ""])
def test_call_unknown_tool_raises_naming_the_tool_and_reads_nothing(
    tmp_path: Path, tool: str
) -> None:
    lookups = _lookups(tmp_path)

    with pytest.raises(UnknownLookupTool, match=repr(tool)) as raised:
        lookups.call(tool, {"zip": "99001"})

    assert isinstance(raised.value, LookupCallError)
    assert isinstance(raised.value, LookupError)


@pytest.mark.parametrize(
    ("tool", "arguments", "problem"),
    [
        ("property_record", {"street": "5 Juniper Row"}, "missing.*zip"),
        ("claims_history", {"zip": "99001"}, "missing.*street"),
        ("location_hazard", {}, "missing.*zip"),
        ("location_hazard", {"zip": "99001", "street": "5 Juniper Row"}, "unexpected.*street"),
        ("property_record", {"street": "5 Juniper Row", "zip": 99001}, "zip must be a string"),
        ("location_hazard", {"zip": None}, "zip must be a string"),
        ("property_record", {"street": ["5 Juniper Row"], "zip": "99001"}, "street must be a"),
    ],
    ids=[
        "missing_zip",
        "missing_street",
        "no_arguments",
        "extra_key",
        "zip_is_a_number",
        "zip_is_null",
        "street_is_a_list",
    ],
)
def test_call_bad_arguments_raises_saying_what_is_wrong(
    tmp_path: Path, tool: str, arguments: dict[str, Any], problem: str
) -> None:
    lookups = _lookups(tmp_path)

    with pytest.raises(InvalidLookupArguments, match=problem) as raised:
        lookups.call(tool, arguments)

    assert isinstance(raised.value, LookupCallError)
    assert tool in str(raised.value)


def _arguments(key: str) -> dict[str, str]:
    street, _, zip_code = key.rpartition("|")
    return {"street": street, "zip": zip_code} if street else {"zip": zip_code}


def _repository_results(tool: str) -> list[LookupResult]:
    """One call through the default data directory for every key in that tool's file."""
    path = REPO_ROOT / "data" / "lookups" / f"{tool}.json"
    lookups = Lookups(as_of=AS_OF, lookback_years=5)
    return [lookups.call(tool, _arguments(key)) for key in json.loads(path.read_text())["records"]]


@pytest.mark.parametrize("tool", sorted(LOOKUP_FIELDS))
def test_repository_data_every_record_loads_with_values_of_the_declared_kinds(tool: str) -> None:
    kinds = LOOKUP_FIELDS[tool]

    results = _repository_results(tool)

    assert len(results) >= 6
    assert [result.found for result in results] == [True] * len(results)
    assert [sorted(result.values) for result in results] == [sorted(kinds)] * len(results)
    assert [
        (field, value)
        for result in results
        for field, value in result.values.items()
        if not matches_kind(value, kinds[field])
    ] == []


@pytest.mark.parametrize(
    ("as_of", "start"),
    [(date(2026, 12, 3), date(2021, 12, 3)), (date(2028, 2, 29), date(2023, 2, 28))],
    ids=["same_day_five_years_back", "leap_day_falls_back_to_february_28"],
)
def test_window_start_is_the_same_calendar_day_the_lookback_earlier(
    as_of: date, start: date
) -> None:
    assert window_start(as_of, 5) == start


# --- Lookup data that cannot be read ----------------------------------------------------


def _lookups_with(tmp_path: Path, tool: str, content: str | None) -> Lookups:
    if content is not None:
        (tmp_path / f"{tool}.json").write_text(content)
    return Lookups(tmp_path, as_of=AS_OF, lookback_years=5)


@pytest.mark.parametrize(
    "content",
    [None, "{not json", '{"entries": {}}', "[]", '{"records": []}'],
    ids=["file missing", "not json", "no records key", "not an object", "records not a mapping"],
)
def test_lookup_data_that_cannot_be_read_raises_lookup_unavailable_naming_the_tool(
    tmp_path: Path, content: str | None
) -> None:
    lookups = _lookups_with(tmp_path, "claims_history", content)

    with pytest.raises(LookupUnavailable, match="claims_history") as raised:
        lookups.call("claims_history", ADDRESS)

    assert raised.value.tool == "claims_history"


def test_lookup_unavailable_is_not_a_call_error_so_it_is_never_handed_to_the_model() -> None:
    assert not issubclass(LookupUnavailable, LookupCallError)


def test_lookup_unavailable_does_not_put_file_contents_in_its_message(tmp_path: Path) -> None:
    lookups = _lookups_with(tmp_path, "claims_history", '{"secret": "5 Juniper Row"')

    with pytest.raises(LookupUnavailable) as raised:
        lookups.call("claims_history", ADDRESS)

    assert "Juniper" not in str(raised.value)
