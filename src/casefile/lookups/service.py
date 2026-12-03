"""The lookup tools enrichment may call. File reads happen here and nowhere else."""

import json
from datetime import date
from pathlib import Path
from typing import Any

from casefile.lookups.transform import address_key, property_values
from casefile.schemas import LookupResult


class Lookups:
    def __init__(self, data_dir: Path, *, as_of: date, lookback_years: int) -> None:
        self._data_dir = data_dir
        self._as_of = as_of
        self._lookback_years = lookback_years

    def call(self, tool: str, arguments: dict[str, Any]) -> LookupResult:
        record = self._records(tool)[address_key(arguments["street"], arguments["zip"])]
        return LookupResult(
            tool=tool, arguments=arguments, found=True, values=property_values(record)
        )

    def _records(self, tool: str) -> dict[str, Any]:
        return json.loads((self._data_dir / f"{tool}.json").read_text())["records"]
