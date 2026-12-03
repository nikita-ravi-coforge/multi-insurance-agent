"""Facts: the unit of shared state. A fact is never edited; a correction supersedes it."""

from collections.abc import Iterable, Mapping
from enum import StrEnum
from functools import reduce
from typing import Literal

from pydantic import BaseModel, ConfigDict

# Fact values are scalars so that every schema sent to a model stays closed and typed.
FactValue = str | int | float | bool | None


class FactStatus(StrEnum):
    VERIFIED = "verified"
    SELF_REPORTED = "self_reported"
    CONFLICTING = "conflicting"
    MISSING = "missing"


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    fact_id: str
    field: str
    value: FactValue
    status: FactStatus
    source: str
    written_by: str
    supersedes: str | None


def supersede(  # noqa: PLR0913 - one keyword per stamped attribute
    old: Fact,
    *,
    fact_id: str,
    value: FactValue,
    status: FactStatus,
    source: str,
    written_by: str,
) -> Fact:
    """A new fact for the same field that replaces `old` without changing it."""
    return Fact(
        fact_id=fact_id,
        field=old.field,
        value=value,
        status=status,
        source=source,
        written_by=written_by,
        supersedes=old.fact_id,
    )


def current_facts(history: Iterable[Fact]) -> dict[str, Fact]:
    """The facts that have not been superseded, keyed by field."""
    facts = list(history)
    replaced = {fact.supersedes for fact in facts}
    return {fact.field: fact for fact in facts if fact.fact_id not in replaced}


def is_lookup_backed(fact: Fact) -> bool:
    """True when the value came from a lookup, whether or not the applicant agreed."""
    return fact.status in (FactStatus.VERIFIED, FactStatus.CONFLICTING)


# --- Field catalog ---------------------------------------------------------------------
# The fact fields each writer may produce, and the kind of value each holds.

Kind = Literal["text", "number", "boolean"]

# Application names that differ from the rulebook's fact field names.
APPLICATION_ALIASES = {
    "prior_claims_reported": "prior_claims_count",
    "has_fire_suppression": "kitchen_suppression",
}

INTAKE_FIELDS: dict[str, Kind] = {
    "business_name": "text",
    "business_type": "text",
    "years_in_operation": "number",
    "address.street": "text",
    "address.city": "text",
    "address.state": "text",
    "address.zip": "text",
    "year_built": "number",
    "construction_type": "text",
    "has_sprinklers": "boolean",
    "has_alarm": "boolean",
    "cooking_on_premises": "boolean",
    "kitchen_suppression": "boolean",
    "building_limit": "number",
    "contents_limit": "number",
    "prior_claims_count": "number",
}

LOOKUP_FIELDS: dict[str, dict[str, Kind]] = {
    "property_record": {
        "year_built": "number",
        "construction_type": "text",
        "has_sprinklers": "boolean",
        "kitchen_suppression": "boolean",
        "inspection_result": "text",
        "open_violations": "number",
    },
    "claims_history": {"prior_claims_count": "number", "fire_claims_count": "number"},
    "location_hazard": {
        "flood_zone": "text",
        "fire_protection_class": "number",
        "crime_index": "text",
    },
}

LOOKUP_PREFIX = "lookup."


def canonical_field(application_name: str) -> str:
    return APPLICATION_ALIASES.get(application_name, application_name)


def form_keys(field: str) -> list[str]:
    """The application keys that supply a field under a name other than its own."""
    return [key for key, name in APPLICATION_ALIASES.items() if name == field]


def lookup_field(tool: str) -> str:
    """The field of the fact that records a lookup that found nothing or never ran."""
    return f"{LOOKUP_PREFIX}{tool}"


def matches_kind(value: object, kind: Kind) -> bool:
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    return isinstance(value, str)


def _entry_at(application: Mapping[str, object], dotted: str) -> object:
    """The form entry at a key; a dotted key reads inside a nested object. None if absent."""
    return reduce(
        lambda node, part: node.get(part) if isinstance(node, Mapping) else None,
        dotted.split("."),
        application,
    )


def stated_entry(application: Mapping[str, object], field: str) -> tuple[str, object] | None:
    """The form key and value that state a boolean or number field outright, if any.

    Only a value that already has the field's JSON type counts: reading it takes no
    judgment. Text fields and answers given in words are left to the intake agent.
    """
    kind = INTAKE_FIELDS[field]
    if kind == "text":
        return None
    entries = ((key, _entry_at(application, key)) for key in (field, *form_keys(field)))
    return next(((key, value) for key, value in entries if matches_kind(value, kind)), None)
