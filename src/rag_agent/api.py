"""FastAPI service exposing the agent."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from rag_agent import __version__
from rag_agent.agent import RAGAgent, build_agent
from rag_agent.config import Settings, get_settings


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class CitationOut(BaseModel):
    n: int
    id: str
    source: str
    section: str
    snippet: str


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    citations: list[CitationOut]


class HealthResponse(BaseModel):
    status: str
    version: str
    chunks: int
    llm_provider: str


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.agent = build_agent(cfg)
        yield

    app = FastAPI(title="langgraph-rag-agent", version=__version__, lifespan=lifespan)

    def agent_of(request: Request) -> RAGAgent:
        agent: RAGAgent = request.app.state.agent
        return agent

    @app.get("/health")
    def health(request: Request) -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            chunks=agent_of(request).chunk_count,
            llm_provider=cfg.llm_provider,
        )

    @app.post("/ask")
    async def ask(body: AskRequest, request: Request) -> AskResponse:
        result = await agent_of(request).graph.ainvoke({"question": body.question})
        return AskResponse(
            answer=result["answer"],
            grounded=result["grounded"],
            citations=[CitationOut(**c) for c in result["citations"]],
        )

    return app
