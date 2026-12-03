import pytest

from casefile.llm.adapters import anthropic as anthropic_adapter


@pytest.fixture(autouse=True)
def _fresh_capability_cache() -> None:
    """The adapter caches model capabilities for the process; tests must not share it."""
    anthropic_adapter.clear_capability_cache()
