"""Load Markdown/text files, split them into chunks and index them in a vector store."""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
SUPPORTED_SUFFIXES = (".md", ".txt")


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown into ``(heading, body)`` pairs. Text before any heading gets ``""``."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            sections.append((match.group(2).strip(), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(body).strip()) for h, body in sections if "\n".join(body).strip()]


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Pack paragraphs into chunks of at most ``chunk_size`` characters.

    A paragraph longer than ``chunk_size`` is cut into windows that overlap by
    ``overlap`` characters, so no text is lost.
    """
    pieces: list[str] = []
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if len(para) <= chunk_size:
            pieces.append(para)
            continue
        step = chunk_size - overlap
        pieces.extend(para[i : i + chunk_size] for i in range(0, len(para) - overlap, step))

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


def load_documents(docs_dir: Path, chunk_size: int = 800, overlap: int = 100) -> list[Document]:
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")
    docs: list[Document] = []
    for path in sorted(docs_dir.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES or not path.is_file():
            continue
        source = path.relative_to(docs_dir).as_posix()
        n = 0
        for heading, body in split_sections(path.read_text(encoding="utf-8")):
            for chunk in split_text(body, chunk_size, overlap):
                text = f"{heading}\n\n{chunk}" if heading else chunk
                docs.append(
                    Document(
                        id=f"{source}#{n}",
                        page_content=text,
                        metadata={"source": source, "section": heading, "chunk": n},
                    )
                )
                n += 1
    return docs


def build_vector_store(docs: list[Document], embeddings: Embeddings) -> InMemoryVectorStore:
    store = InMemoryVectorStore(embedding=embeddings)
    if docs:
        store.add_documents(docs)
    return store
