"""Scripted model replies for whole cases, read from `tests/fixtures/llm/<case>/<step>.json`.

Each file is the list of replies the model gives during that step, in order. An item
holds `data` (a structured reply), `text` or `tool_calls`, plus the usage to report.
"""

import json
from typing import Any

from casefile.llm.fake import FakeLLM, Scripted
from casefile.llm.port import ToolCall
from casefile.lookups import Lookups
from casefile.rulebook import Rulebook
from tests.builders import AS_OF, REPO_ROOT

FIXTURES = REPO_ROOT / "tests" / "fixtures" / "llm"
APPLICATIONS = REPO_ROOT / "data" / "applications"


def _scripted(item: dict[str, Any]) -> Scripted:
    calls = [ToolCall(**call) for call in item.get("tool_calls", [])]
    content = calls or item.get("text") or item["data"]
    usage = (item.get("input_tokens", 100), item.get("output_tokens", 20))
    return Scripted(content, *usage, item.get("model", "scripted-model"))


def scripted_llm(case_id: str) -> FakeLLM:
    """A fake client holding every scripted step of the case."""
    files = sorted((FIXTURES / case_id).glob("*.json"))
    return FakeLLM(
        {file.stem: [_scripted(item) for item in json.loads(file.read_text())] for file in files}
    )


def application(case_id: str) -> dict[str, Any]:
    return json.loads((APPLICATIONS / f"{case_id}.json").read_text())


def repository_lookups(rulebook: Rulebook) -> Lookups:
    """The mock lookup data in `data/lookups`, as of the date the golden cases use."""
    return Lookups(as_of=AS_OF, lookback_years=rulebook.claims_lookback_years)
