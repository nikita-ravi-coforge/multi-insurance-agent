import pytest

from casefile.rulebook import Rulebook, load_rulebook
from tests.builders import RULEBOOK_PATH


@pytest.fixture(scope="session")
def rulebook() -> Rulebook:
    return load_rulebook(RULEBOOK_PATH)
