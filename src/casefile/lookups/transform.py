"""Pure functions that turn a raw lookup record into canonical fact fields."""

from datetime import date
from typing import Any

from casefile.facts import LOOKUP_FIELDS, FactValue

_INSPECTION_FIELDS = {"result": "inspection_result", "open_violations": "open_violations"}


def record_key(arguments: dict[str, str]) -> str:
    """`<street lowercased>|<zip>` for an address lookup, the zip alone otherwise."""
    zip_code = arguments["zip"].strip()
    if "street" in arguments:
        return f"{arguments['street'].strip().lower()}|{zip_code}"
    return zip_code


def property_values(record: dict[str, Any]) -> dict[str, FactValue]:
    """The registry record with `last_inspection` flattened into its two fact fields."""
    inspection = record.get("last_inspection") or {}
    flat = record | {field: inspection[raw] for raw, field in _INSPECTION_FIELDS.items()}
    return {field: flat[field] for field in LOOKUP_FIELDS["property_record"]}


def hazard_values(record: dict[str, Any]) -> dict[str, FactValue]:
    return {field: record[field] for field in LOOKUP_FIELDS["location_hazard"]}


def window_start(as_of: date, lookback_years: int) -> date:
    """The same calendar day `lookback_years` earlier (28 February for a leap day)."""
    year = as_of.year - lookback_years
    try:
        return as_of.replace(year=year)
    except ValueError:
        return as_of.replace(year=year, day=28)


def claims_values(
    record: dict[str, Any], *, as_of: date, lookback_years: int
) -> dict[str, FactValue]:
    """Counts of the claims dated from the window start to the as-of date, both included."""
    start = window_start(as_of, lookback_years)
    inside = [
        claim
        for claim in record.get("claims", [])
        if start <= date.fromisoformat(claim["date"]) <= as_of
    ]
    fire = [claim for claim in inside if str(claim.get("cause", "")).lower() == "fire"]
    return {"prior_claims_count": len(inside), "fire_claims_count": len(fire)}
