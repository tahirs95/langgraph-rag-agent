"""The LangGraph workflow: retrieve -> grade -> generate (or decline) -> check citations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import VectorStore
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag_agent.llm import NO_ANSWER, SYSTEM_PROMPT, build_user_prompt, format_sources

_CITATION_RE = re.compile(r"\[(\d+)\]")


class Chunk(TypedDict):
    id: str
    source: str
    section: str
    text: str
    score: float


class Citation(TypedDict):
    n: int
    id: str
    source: str
    section: str
    snippet: str


class RAGState(TypedDict, total=False):
    question: str
    retrieved: list[Chunk]
    context: list[Chunk]
    raw_answer: str
    answer: str
    citations: list[Citation]
    grounded: bool


@dataclass(frozen=True)
class RAGConfig:
    top_k: int = 4
    min_score: float = 0.2


def build_graph(
    store: VectorStore, llm: BaseChatModel, config: RAGConfig | None = None
) -> CompiledStateGraph[RAGState, Any, RAGState, RAGState]:
    cfg = config or RAGConfig()

    def retrieve(state: RAGState) -> RAGState:
        hits = store.similarity_search_with_score(state["question"], k=cfg.top_k)
        retrieved: list[Chunk] = [
            {
                "id": str(doc.id),
                "source": str(doc.metadata.get("source", "")),
                "section": str(doc.metadata.get("section", "")),
                "text": doc.page_content,
                "score": round(float(score), 4),
            }
            for doc, score in hits
        ]
        return {"retrieved": retrieved}

    def grade(state: RAGState) -> RAGState:
        return {"context": [c for c in state["retrieved"] if c["score"] >= cfg.min_score]}

    def route(state: RAGState) -> str:
        return "generate" if state["context"] else "decline"

    def generate(state: RAGState) -> RAGState:
        context = state["context"]
        sources = format_sources([(c["source"], c["section"], c["text"]) for c in context])
        messages = [
            SystemMessage(SYSTEM_PROMPT),
            HumanMessage(build_user_prompt(state["question"], sources)),
        ]
        reply = llm.invoke(messages)
        return {"raw_answer": reply.text.strip()}

    def check_citations(state: RAGState) -> RAGState:
        """Keep only citations that point at real context chunks.

        An answer with no valid citation is not trusted and becomes NO_ANSWER.
        """
        context = state["context"]
        raw = state["raw_answer"]
        valid = {n for n in map(int, _CITATION_RE.findall(raw)) if 1 <= n <= len(context)}
        if not valid or raw.startswith(NO_ANSWER):
            return {"answer": NO_ANSWER, "citations": [], "grounded": False}
        # Strip markers that point outside the context so they are never shown.
        answer = _CITATION_RE.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", raw)
        citations: list[Citation] = [
            {
                "n": n,
                "id": context[n - 1]["id"],
                "source": context[n - 1]["source"],
                "section": context[n - 1]["section"],
                "snippet": _snippet(context[n - 1]["text"], context[n - 1]["section"]),
            }
            for n in sorted(valid)
        ]
        return {"answer": answer, "citations": citations, "grounded": True}

    def decline(state: RAGState) -> RAGState:
        return {"answer": NO_ANSWER, "citations": [], "grounded": False}

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("generate", generate)
    graph.add_node("check_citations", check_citations)
    graph.add_node("decline", decline)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", route, ["generate", "decline"])
    graph.add_edge("generate", "check_citations")
    graph.add_edge("check_citations", END)
    graph.add_edge("decline", END)
    return graph.compile(name="rag-agent")


def _snippet(text: str, section: str, limit: int = 160) -> str:
    if section and text.startswith(section):
        text = text[len(section) :]
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"
