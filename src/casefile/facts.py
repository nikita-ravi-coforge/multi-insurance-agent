"""Facts: the unit of shared state. A fact is never edited; a correction supersedes it."""

from collections.abc import Iterable
from enum import StrEnum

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
