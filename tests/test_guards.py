"""Guards for model independence and against leaking known answers into the pipeline.

Each guard runs on the real tree (must find nothing) and on a planted violation
(must find it), so a guard that cannot fail is caught here.
"""

import json
import re
from pathlib import Path

import pytest
import yaml

from tests.builders import REPO_ROOT
from tests.scans import names_in_source, names_in_text, sdk_imports, words_pattern

SRC = REPO_ROOT / "src"
PIPELINE_TEXT = [SRC, REPO_ROOT / "prompts"]
SDKS = {"anthropic", "openai"}
ADAPTERS_ONLY = ("llm/adapters/",)
ADAPTERS_AND_REGISTRY = ("llm/adapters/", "llm/registry.py")
CASE_ID = re.compile(r"APP-\d+")
GOLDEN = re.compile(r"golden|expectations\.yaml", re.IGNORECASE)


def _provider_and_model_names() -> set[str]:
    models = yaml.safe_load((REPO_ROOT / "config" / "models.yaml").read_text())
    prices = yaml.safe_load((REPO_ROOT / "config" / "pricing.yaml").read_text())
    fallback = [value for value in (models.get("fallback") or {}).values() if value]
    listed = {*models["tiers"].values(), *fallback, *prices["models"]}
    return {"anthropic", "openai", "claude", "gpt-", *listed}


def _business_names() -> set[str]:
    files = sorted((REPO_ROOT / "data" / "applications").glob("*.json"))
    return {json.loads(f.read_text())["business_name"] for f in files}


def _plant(tmp_path: Path, relative: str, text: str) -> Path:
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return tmp_path


def test_no_provider_sdk_is_imported_outside_the_adapters() -> None:
    assert sdk_imports(SRC, SDKS, ADAPTERS_ONLY) == []


@pytest.mark.parametrize(
    "line", ["import anthropic", "from openai import OpenAI", "import anthropic.types as t"]
)
def test_sdk_import_scan_catches_a_planted_import(tmp_path: Path, line: str) -> None:
    root = _plant(tmp_path, "casefile/agents/intake.py", f"{line}\n")

    assert len(sdk_imports(root, SDKS, ADAPTERS_ONLY)) == 1


def test_sdk_import_scan_allows_the_adapters_directory(tmp_path: Path) -> None:
    root = _plant(tmp_path, "casefile/llm/adapters/anthropic.py", "import anthropic\n")

    assert sdk_imports(root, SDKS, ADAPTERS_ONLY) == []


def test_no_model_or_provider_name_outside_adapters_and_registry() -> None:
    assert names_in_source(SRC, _provider_and_model_names(), ADAPTERS_AND_REGISTRY) == []


@pytest.mark.parametrize("word", sorted(_provider_and_model_names()))
def test_name_scan_catches_a_planted_model_or_provider_name(tmp_path: Path, word: str) -> None:
    root = _plant(tmp_path, "casefile/pipeline.py", f'MODEL = "{word.upper()}"\n')

    assert len(names_in_source(root, _provider_and_model_names(), ADAPTERS_AND_REGISTRY)) == 1


def test_no_case_id_in_source_or_prompts() -> None:
    assert names_in_text(PIPELINE_TEXT, CASE_ID) == []


def test_no_business_name_from_the_case_data_in_source_or_prompts() -> None:
    assert names_in_text(PIPELINE_TEXT, words_pattern(_business_names())) == []


def test_nothing_in_source_or_prompts_refers_to_the_golden_expectations() -> None:
    assert names_in_text(PIPELINE_TEXT, GOLDEN) == []


@pytest.mark.parametrize(
    ("pattern", "text"),
    [
        (CASE_ID, 'if case_id == "APP-1004":'),
        (words_pattern(_business_names()), "Example: Rise & Shine Bakery was approved."),
        (GOLDEN, 'open("golden/expectations.yaml")'),
    ],
    ids=["case_id", "business_name", "golden_file"],
)
def test_leak_scan_catches_a_planted_leak_in_a_prompt(
    tmp_path: Path, pattern: re.Pattern[str], text: str
) -> None:
    root = _plant(tmp_path, "prompts/intake.md", f"{text}\n")

    assert len(names_in_text([root / "prompts"], pattern)) == 1


def test_leak_scan_skips_the_package_metadata_that_installing_generates(tmp_path: Path) -> None:
    # `pip install -e .` writes src/<name>.egg-info/SOURCES.txt, a list of every file in
    # the project including the tests. It is generated and git-ignored, not pipeline source.
    metadata = tmp_path / "casefile.egg-info"
    metadata.mkdir()
    (metadata / "SOURCES.txt").write_text("tests/test_golden_cases.py\n")
    (tmp_path / "module.py").write_text('open("golden/expectations.yaml")\n')

    found = names_in_text([tmp_path], GOLDEN)

    assert found == ['module.py:1: open("golden/expectations.yaml")']
