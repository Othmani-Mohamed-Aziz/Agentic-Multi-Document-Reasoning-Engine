"""Tests for ingestion, metrics, output parsing and the baseline."""
from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src.evaluation.metrics import Evaluator, citation_accuracy, mrr, precision, recall
from src.rag.baseline import BaselineRAG
from src.rag.ingestion import chunk_documents, load_directory
from src.utils.llm import parse_json_object


def test_load_directory_uses_file_names_and_utf8(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.txt").write_text("1.5°C", encoding="utf-8")
    (tmp_path / "ignored.xyz").write_text("x")
    docs = load_directory(tmp_path)
    assert [(d.metadata["source"], d.page_content) for d in docs] == [("a.txt", "1.5°C")]


def test_chunking_respects_size_and_keeps_metadata():
    docs = [Document(page_content="word " * 200, metadata={"source": "t.txt"})]
    cfg = {"ingestion": {"chunk_size": 100, "chunk_overlap": 10, "separators": [" "]}}
    chunks = chunk_documents(docs, cfg)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 100 for c in chunks)
    assert all(c.metadata["source"] == "t.txt" for c in chunks)


def test_retrieval_metrics():
    retrieved = ["x", "a", "a", "b"]
    assert precision(retrieved, ["a", "c"]) == pytest.approx(0.5)
    # Two passages from the same source count once
    assert recall(retrieved, ["a", "c"]) == pytest.approx(0.5)
    assert mrr(retrieved, ["a"]) == pytest.approx(0.5)
    assert mrr(retrieved, ["z"]) == 0.0


def test_citation_accuracy():
    assert citation_accuracy("x [a.txt], y [fake.txt]", ["a.txt"]) == pytest.approx(0.5)
    assert citation_accuracy("x [a.txt, b.pdf]", ["a.txt", "b.pdf"]) == 1.0
    assert citation_accuracy("no citations [1]", ["a.txt"]) is None


def test_aggregate_skips_undefined_values():
    rows = [
        {"agentic": {"faithfulness": 1.0}, "baseline": {"faithfulness": None}},
        {"agentic": {"faithfulness": 0.5}, "baseline": {"faithfulness": None}},
    ]
    summary = Evaluator.aggregate(rows)
    assert summary["agentic"]["faithfulness"] == 0.75
    assert summary["baseline"]["faithfulness"] is None


def test_parse_json_object_handles_prose_and_fences():
    assert parse_json_object('Sure {ok}:\n```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json_object("no json")


def test_baseline_answers_from_retrieved_passages(script_llm, make_store):
    prompts = script_llm("Paris [geo.txt]")
    doc = Document(page_content="Paris is the capital.", metadata={"source": "geo.txt"})
    result = BaselineRAG(store=make_store({"capital?": [doc, doc]}), cfg={"llm": {}}).query("capital?")
    assert result["answer"] == "Paris [geo.txt]"
    assert result["sources"] == ["geo.txt"]
    assert "Paris is the capital." in prompts[0]
