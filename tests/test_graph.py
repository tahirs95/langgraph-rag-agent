from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag_agent.agent import RAGAgent
from rag_agent.embeddings import HashingEmbeddings
from rag_agent.graph import RAGConfig, build_graph
from rag_agent.ingest import build_vector_store, load_documents
from rag_agent.llm import NO_ANSWER
from tests.conftest import DOCS_DIR


def _graph_with(responses: list[str]):  # type: ignore[no-untyped-def]
    store = build_vector_store(load_documents(DOCS_DIR), HashingEmbeddings())
    return build_graph(store, FakeListChatModel(responses=responses), RAGConfig(top_k=3))


def test_answer_is_cited_from_retrieved_chunks(agent: RAGAgent) -> None:
    state = agent.ask("How long is the Team plan trial?")
    assert state["grounded"] is True
    assert "14-day" in state["answer"]
    retrieved_ids = {c["id"] for c in state["retrieved"]}
    assert state["citations"]
    assert all(c["id"] in retrieved_ids for c in state["citations"])
    assert {c["source"] for c in state["citations"]} == {"billing.md"}


def test_out_of_scope_question_is_declined(agent: RAGAgent) -> None:
    state = agent.ask("What is the capital of Australia?")
    assert state["grounded"] is False
    assert state["answer"] == NO_ANSWER
    assert state["citations"] == []


def test_invalid_citation_numbers_are_removed() -> None:
    graph = _graph_with(["The trial lasts 14 days [1][9]."])
    state = graph.invoke({"question": "How long is the Team plan trial?"})
    assert state["grounded"] is True
    assert state["answer"] == "The trial lasts 14 days [1]."
    assert [c["n"] for c in state["citations"]] == [1]


def test_uncited_model_answer_is_not_trusted() -> None:
    graph = _graph_with(["The trial lasts 14 days."])
    state = graph.invoke({"question": "How long is the Team plan trial?"})
    assert state["grounded"] is False
    assert state["answer"] == NO_ANSWER


def test_model_refusal_is_passed_through() -> None:
    graph = _graph_with([NO_ANSWER])
    state = graph.invoke({"question": "How long is the Team plan trial?"})
    assert state["grounded"] is False
