from pathlib import Path

import pytest

from rag_agent.agent import RAGAgent, build_agent
from rag_agent.config import Settings

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"
EVAL_FILE = ROOT / "data" / "eval.jsonl"


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings(_env_file=None, docs_dir=DOCS_DIR)  # type: ignore[call-arg]


@pytest.fixture(scope="session")
def agent(settings: Settings) -> RAGAgent:
    return build_agent(settings)
