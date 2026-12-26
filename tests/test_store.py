"""Hybrid search tests against a real Chroma collection with toy embeddings."""
from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src.rag import store as store_module
from src.rag.ingestion import _clean_pdf_text
from src.rag.store import VectorStore


class ToyEmbeddings:
    """Only knows about cats, so any other match must come from keywords."""

    def embed_query(self, text):
        return [1.0, 0.0] if "cat" in text.lower() or "feline" in text.lower() else [0.0, 1.0]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def _doc(text, source="a.txt"):
    return Document(page_content=text, metadata={"source": source})


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setattr(store_module, "_make_embeddings", lambda cfg: ToyEmbeddings())

    def _make(**retrieval):
        return VectorStore({
            "vector_store": {"persist_dir": str(tmp_path / "db"), "collection_name": "test"},
            "retrieval": {"rerank": False, **retrieval},
        })

    return _make


def test_finds_matches_from_both_searches(make):
    store = make()
    fillers = [_doc(f"filler number {i}") for i in range(10)]
    store.add_documents([*fillers, _doc("a feline"), _doc("uses InstructGPT")])
    assert store.similarity_search("cat", k=1)[0].page_content == "a feline"
    assert store.similarity_search("InstructGPT", k=1)[0].page_content == "uses InstructGPT"


def test_file_name_is_searchable_but_not_stored_in_the_text(make):
    store = make()
    store.add_documents(
        [_doc("same words", "x.txt"), _doc("other words", "self_rag.pdf"), _doc("third", "y.txt")]
    )
    hit = store.similarity_search("self rag", k=1)[0]
    assert (hit.metadata["source"], hit.page_content) == ("self_rag.pdf", "other words")


def test_reindexing_does_not_duplicate_and_reset_clears(make):
    store = make()
    docs = [_doc("one"), _doc("two"), _doc("three")]
    store.add_documents(docs)
    store.add_documents(docs)
    assert len(store.similarity_search("one two three", k=10)) == 3
    store.reset()
    assert store.similarity_search("one") == []


def test_keyword_index_sees_documents_added_by_another_instance(make):
    first, second = make(), make()
    first.add_documents([_doc("alpha"), _doc("beta"), _doc("gamma")])
    assert second.similarity_search("alpha", k=1)[0].page_content == "alpha"
    first.add_documents([_doc("delta")])
    assert second.similarity_search("delta", k=1)[0].page_content == "delta"


def test_reranker_has_the_final_say(make, monkeypatch):
    class Shortest:
        def rerank(self, query, docs, top_k, text):
            return sorted(docs, key=lambda d: len(d.page_content))[:top_k]

    monkeypatch.setattr(store_module, "CrossEncoderReranker", Shortest)
    store = make(rerank=True)
    store.add_documents([_doc("alpha alpha alpha"), _doc("alpha b"), _doc("unrelated text")])
    assert store.similarity_search("alpha", k=1)[0].page_content == "alpha b"


def test_clean_pdf_text():
    assert _clean_pdf_text("\ufb01ne-tuned down-\nstream") == "fine-tuned downstream"
    assert _clean_pdf_text("RAG-\nToken") == "RAG-Token"
