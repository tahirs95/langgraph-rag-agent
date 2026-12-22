"""Embedding backends.

``HashingEmbeddings`` is a small, dependency-free bag-of-words embedding. It is
lexical, not semantic, but it is deterministic and good enough to make retrieval
meaningful in tests and in the offline demo. Use a real model in production.
"""

from __future__ import annotations

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings

from rag_agent.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS_TEXT = """a an and are as at be by can do does for from has have how i if in is it its
of on or our that the their there this to was what when where which who why will with you your"""
STOPWORDS = frozenset(_STOPWORDS_TEXT.split())


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens without stopwords, with naive suffix stripping."""
    return [_stem(tok) for tok in _TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


def _stem(tok: str) -> str:
    """Strip a few English suffixes so that "refunded" and "refund" match. Deliberately crude."""
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


class HashingEmbeddings(Embeddings):
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _bucket(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            vec[self._bucket(tok)] += 1.0
        vec = [math.log1p(v) for v in vec]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embeddings(settings: Settings) -> Embeddings:
    match settings.embedding_provider:
        case "hashing":
            return HashingEmbeddings()
        case "openai":
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(model=settings.embedding_model or "")
        case "ollama":
            from langchain_ollama import OllamaEmbeddings

            return OllamaEmbeddings(
                model=settings.embedding_model or "", base_url=settings.ollama_base_url
            )
