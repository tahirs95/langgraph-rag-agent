from pathlib import Path

import pytest

from rag_agent.embeddings import HashingEmbeddings, tokenize
from rag_agent.ingest import load_documents, split_sections, split_text
from tests.conftest import DOCS_DIR


def test_split_sections_keeps_headings() -> None:
    text = "intro line\n\n# One\nalpha\n\n## Two\nbeta\n# Empty\n"
    assert split_sections(text) == [("", "intro line"), ("One", "alpha"), ("Two", "beta")]


def test_split_text_packs_paragraphs_and_cuts_long_ones() -> None:
    long_para = "x" * 250
    chunks = split_text(f"short one\n\nshort two\n\n{long_para}", chunk_size=100, overlap=20)
    assert chunks[0] == "short one\n\nshort two"
    assert all(len(c) <= 100 for c in chunks)
    # The long paragraph is fully covered by the overlapping windows.
    assert "".join(c[:80] for c in chunks[1:-1]) + chunks[-1] == long_para


def test_load_documents_sets_ids_and_metadata() -> None:
    docs = load_documents(DOCS_DIR)
    assert docs, "expected the sample docs to load"
    ids = [d.id for d in docs]
    assert len(ids) == len(set(ids))
    billing = [d for d in docs if d.metadata["source"] == "billing.md"]
    assert {d.metadata["section"] for d in billing} >= {"Plans", "Trials", "Refunds"}


def test_load_documents_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")


def test_hashing_embeddings_are_normalised_and_lexical() -> None:
    emb = HashingEmbeddings(dim=256)
    a, b, c = emb.embed_documents(["refund yearly plan", "yearly plans refunded", "webhook retry"])
    assert abs(sum(v * v for v in a) - 1.0) < 1e-9
    dot_ab = sum(x * y for x, y in zip(a, b, strict=True))
    dot_ac = sum(x * y for x, y in zip(a, c, strict=True))
    assert dot_ab > dot_ac
    assert emb.embed_query("same text") == emb.embed_query("same text")


def test_tokenize_drops_stopwords_and_strips_suffixes() -> None:
    assert tokenize("What are the refunded Plans?") == ["refund", "plan"]
