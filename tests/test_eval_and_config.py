import pytest
from pydantic import ValidationError

from rag_agent.agent import RAGAgent
from rag_agent.cli import main
from rag_agent.config import Settings
from rag_agent.evaluate import load_cases, run_eval
from tests.conftest import EVAL_FILE


def test_eval_set_meets_threshold(agent: RAGAgent) -> None:
    report = run_eval(agent, load_cases(EVAL_FILE))
    summary = report.summary()
    assert summary["cases"] == len(load_cases(EVAL_FILE))
    assert summary["refusal_accuracy"] == 1.0
    assert summary["retrieval_hit_rate"] == 1.0
    assert report.pass_rate >= 0.8


def test_real_provider_requires_model_name() -> None:
    with pytest.raises(ValidationError, match="RAG_LLM_MODEL"):
        Settings(_env_file=None, llm_provider="openai")  # type: ignore[call-arg]


def test_cli_ask_json(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.conftest import DOCS_DIR

    monkeypatch.setenv("RAG_DOCS_DIR", str(DOCS_DIR))
    assert main(["ask", "How are notes encrypted at rest?", "--json"]) == 0
    assert "AES-256" in capsys.readouterr().out
