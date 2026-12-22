"""Settings, read from environment variables (prefix ``RAG_``) or a ``.env`` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["fake", "openai", "anthropic", "ollama"]
EmbeddingProvider = Literal["hashing", "openai", "ollama"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    docs_dir: Path = Path("data/docs")

    llm_provider: LLMProvider = "fake"
    llm_model: str | None = None
    llm_temperature: float = 0.0

    embedding_provider: EmbeddingProvider = "hashing"
    embedding_model: str | None = None

    ollama_base_url: str = "http://localhost:11434"

    chunk_size: int = Field(default=800, ge=100)
    chunk_overlap: int = Field(default=100, ge=0)
    top_k: int = Field(default=4, ge=1, le=20)
    # Chunks scoring below this cosine similarity are dropped before generation.
    # 0.2 suits the local hashing embeddings; tune it for real embedding models.
    min_score: float = Field(default=0.2, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_models(self) -> Settings:
        if self.llm_provider != "fake" and not self.llm_model:
            raise ValueError("RAG_LLM_MODEL must be set when RAG_LLM_PROVIDER is not 'fake'")
        if self.embedding_provider != "hashing" and not self.embedding_model:
            raise ValueError(
                "RAG_EMBEDDING_MODEL must be set when RAG_EMBEDDING_PROVIDER is not 'hashing'"
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
