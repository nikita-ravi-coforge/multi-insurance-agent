import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from casefile.lookups import Lookups
from casefile.schemas import LookupResult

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
