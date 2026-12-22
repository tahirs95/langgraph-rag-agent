"""Wire settings, ingestion, model and graph into one object the API, CLI and eval share."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from langgraph.graph.state import CompiledStateGraph

from rag_agent.config import Settings
from rag_agent.embeddings import build_embeddings
from rag_agent.graph import RAGConfig, RAGState, build_graph
from rag_agent.ingest import build_vector_store, load_documents
from rag_agent.llm import build_chat_model


@dataclass
class RAGAgent:
    graph: CompiledStateGraph[RAGState, Any, RAGState, RAGState]
    chunk_count: int

    def ask(self, question: str) -> RAGState:
        return cast(RAGState, self.graph.invoke({"question": question}))


def build_agent(settings: Settings) -> RAGAgent:
    docs = load_documents(settings.docs_dir, settings.chunk_size, settings.chunk_overlap)
    store = build_vector_store(docs, build_embeddings(settings))
    graph = build_graph(
        store,
        build_chat_model(settings),
        RAGConfig(top_k=settings.top_k, min_score=settings.min_score),
    )
    return RAGAgent(graph=graph, chunk_count=len(docs))
