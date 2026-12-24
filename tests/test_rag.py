"""Tests for the RAG components (mocked LLM + embedding for speed)."""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

from src.rag.ingestion import chunk_documents
from src.evaluation.metrics import precision_at_k, recall_at_k, mrr, context_recall


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

def test_chunk_documents_basic():
    docs = [Document(page_content="word " * 200, metadata={"source": "test.txt"})]
    cfg = {"ingestion": {"chunk_size": 100, "chunk_overlap": 10, "separators": [" "]}}
    chunks = chunk_documents(docs, cfg)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.page_content) <= 200  # chunked


def test_chunk_documents_preserves_metadata():
    docs = [Document(page_content="hello world", metadata={"source": "my_doc.pdf"})]
    cfg = {"ingestion": {"chunk_size": 512, "chunk_overlap": 0, "separators": ["\n"]}}
    chunks = chunk_documents(docs, cfg)
    assert all(c.metadata.get("source") == "my_doc.pdf" for c in chunks)


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

def test_precision_at_k():
    retrieved = ["a.pdf", "b.pdf", "c.pdf", "d.pdf"]
    relevant = ["a.pdf", "c.pdf"]
    assert precision_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert precision_at_k(retrieved, relevant, k=4) == pytest.approx(0.5)


def test_recall_at_k():
    retrieved = ["a.pdf", "b.pdf", "c.pdf"]
    relevant = ["a.pdf", "c.pdf", "e.pdf"]
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)


def test_mrr():
    retrieved = ["x.pdf", "a.pdf", "b.pdf"]
    relevant = ["a.pdf"]
    assert mrr(retrieved, relevant) == pytest.approx(0.5)


def test_mrr_no_hit():
    assert mrr(["a.pdf"], ["z.pdf"]) == 0.0


def test_context_recall():
    docs = [
        Document(page_content="The sky is blue. Stars shine at night.", metadata={}),
    ]
    answer = "The sky is blue."
    score = context_recall(docs, answer)
    assert score > 0.0


# ---------------------------------------------------------------------------
# Baseline RAG (mocked)
# ---------------------------------------------------------------------------

def test_baseline_rag_mocked():
    with patch("src.rag.baseline._build_llm") as mock_llm_fn:
        mock_llm = MagicMock()
        mock_llm_fn.return_value = mock_llm

        from src.rag.baseline import BaselineRAG
        from src.rag.store import VectorStore

        mock_store = MagicMock(spec=VectorStore)
        mock_store.similarity_search.return_value = [
            Document(page_content="Paris is the capital of France.", metadata={"source": "geo.txt"})
        ]

        # Patch the chain construction
        rag = BaselineRAG.__new__(BaselineRAG)
        rag._cfg = {"llm": {}, "retrieval": {"top_k": 3}}
        rag._store = mock_store
        rag._llm = mock_llm

        from langchain_core.output_parsers import StrOutputParser
        chain_mock = MagicMock()
        chain_mock.invoke.return_value = "Paris is the capital of France."
        rag._chain = chain_mock

        result = rag.query("What is the capital of France?")
        assert result["answer"] == "Paris is the capital of France."
        assert "geo.txt" in result["sources"]
        assert result["pipeline"] == "baseline_rag"
