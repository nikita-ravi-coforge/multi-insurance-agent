"""The lookup tools enrichment may call. File reads happen here and nowhere else."""

import json
from collections.abc import Callable
from datetime import date
from functools import partial
from pathlib import Path
from typing import Any

from casefile.facts import FactValue
from casefile.llm.port import ToolSpec
from casefile.lookups.catalog import TOOLS, check_call, tool_spec
from casefile.lookups.transform import claims_values, hazard_values, property_values, record_key
from casefile.paths import DATA_DIR
from casefile.schemas import LookupResult


class Lookups:
    def __init__(
        self, data_dir: Path = DATA_DIR / "lookups", *, as_of: date, lookback_years: int
    ) -> None:
        self._data_dir = data_dir
        self._values: dict[str, Callable[[dict[str, Any]], dict[str, FactValue]]] = {
            "property_record": property_values,
            "claims_history": partial(claims_values, as_of=as_of, lookback_years=lookback_years),
            "location_hazard": hazard_values,
        }

    def tool_specs(self) -> list[ToolSpec]:
        return [tool_spec(name) for name in TOOLS]

    def call(self, tool: str, arguments: dict[str, Any]) -> LookupResult:
        check_call(tool, arguments)
        record = self._records(tool).get(record_key(arguments))
        if record is None:
            return LookupResult(tool=tool, arguments=arguments, found=False, values={})
        values = self._values[tool](record)
        return LookupResult(tool=tool, arguments=arguments, found=True, values=values)

    def _records(self, tool: str) -> dict[str, Any]:
        return json.loads((self._data_dir / f"{tool}.json").read_text())["records"]
