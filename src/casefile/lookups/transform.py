"""Pure functions that turn a raw lookup record into canonical fact fields."""

from typing import Any

from casefile.facts import LOOKUP_FIELDS, FactValue

_INSPECTION_FIELDS = {"result": "inspection_result", "open_violations": "open_violations"}


def address_key(street: str, zip_code: str) -> str:
    return f"{street.lower()}|{zip_code}"


def property_values(record: dict[str, Any]) -> dict[str, FactValue]:
    """The registry record with `last_inspection` flattened into its two fact fields."""
    inspection = record.get("last_inspection") or {}
    flat = record | {field: inspection[raw] for raw, field in _INSPECTION_FIELDS.items()}
    return {field: flat[field] for field in LOOKUP_FIELDS["property_record"]}
