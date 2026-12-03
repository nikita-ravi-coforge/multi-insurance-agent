import os

import pytest
from dotenv import load_dotenv

from casefile.llm.port import LLMClient
from casefile.llm.registry import build_client
from casefile.llm.settings import load_settings
from casefile.rulebook import Rulebook, load_rulebook
from tests.builders import REPO_ROOT, RULEBOOK_PATH


@pytest.fixture(scope="session")
def rulebook() -> Rulebook:
    return load_rulebook(RULEBOOK_PATH)


@pytest.fixture
def live_llm() -> LLMClient:
    """A real client built from `.env`. Only tests marked `live` may use it."""
    load_dotenv(REPO_ROOT / ".env")
    return build_client(load_settings(os.environ, REPO_ROOT / "config" / "models.yaml"))
