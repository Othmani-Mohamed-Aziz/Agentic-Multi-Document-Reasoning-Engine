"""Tests for ingestion, metrics, output parsing and the baseline."""
from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src.evaluation.metrics import (
    Evaluator,
    citation_accuracy,
    fact_coverage,
    mrr,
    precision,
    recall,
    split_claims,
)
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


def test_fact_coverage_ignores_case_spaces_and_hyphens():
    facts = [["Llama 2"], ["21M", "21 million"], ["BART"]]
    assert fact_coverage("uses llama2 on 21 Million docs", facts) == pytest.approx(2 / 3)


def test_split_claims_drops_citations_and_absence_statements():
    answer = (
        "1. RAG uses the DPR retriever [rag.pdf]. The evidence does not mention a price. "
        "More specific information is needed to compare them.\n"
        "- HyDE does not model relevance scores [hyde.pdf]."
    )
    assert split_claims(answer) == [
        "RAG uses the DPR retriever.",
        "HyDE does not model relevance scores.",
    ]


class StubJudge:
    model = "stub"

    def __init__(self, error=None):
        self.error = error

    def supports(self, evidence, claim):
        if self.error:
            raise self.error
        return claim.rstrip(".") in evidence


def _result(answer):
    doc = Document(page_content="RAG uses the BART generator", metadata={"source": "rag.pdf"})
    return {"answer": answer, "retrieved_docs": [doc], "latency_s": 1.0, "pipeline": "x"}


def test_evaluator_separates_search_failures_from_answer_failures():
    m = Evaluator(judge=StubJudge()).evaluate_single(
        _result("RAG uses the BART generator. RAG uses the T5 generator."),
        relevant_sources=["rag.pdf"],
        expected_facts=[["BART"], ["DPR"], ["T5"]],
    )
    assert m["evidence_coverage"] == pytest.approx(1 / 3)
    assert m["correctness"] == pytest.approx(2 / 3)
    assert m["faithfulness"] == 0.5
    assert m["unsupported_claims"] == ["RAG uses the T5 generator."]


def test_unanswerable_question_rewards_declining():
    evaluator = Evaluator(judge=StubJudge())
    declined = evaluator.evaluate_single(_result("The paper does not directly discuss it."), unanswerable=True)
    assert (declined["correctness"], declined["faithfulness"]) == (1.0, None)
    invented = evaluator.evaluate_single(_result("Solar panels cost 5 dollars."), unanswerable=True)
    assert invented["correctness"] == 0.0


def test_missing_judge_leaves_faithfulness_unscored():
    m = Evaluator(judge=StubJudge(error=ConnectionError("down"))).evaluate_single(_result("RAG uses the BART generator."))
    assert m["faithfulness"] is None


@pytest.mark.parametrize(("answer", "claim"), [
    ("RAG uses the 2018 dump, as stated in [a.pdf] and [b.pdf].", "RAG uses the 2018 dump."),
    ("RAG (as described in [a.pdf]) uses BART here.", "RAG uses BART here."),
    ("In [a.pdf], the authors use BART.", "In the document, the authors use BART."),
    ("[a.pdf] describes how RAG works.", "The document describes how RAG works."),
])
def test_removing_citations_leaves_whole_sentences(answer, claim):
    assert split_claims(answer) == [claim]


def test_aggregate_latency_ignores_a_stalled_run():
    rows = [{"agentic": {"latency_s": t}, "baseline": {}} for t in (10.0, 12.0, 7000.0)]
    assert Evaluator.aggregate(rows)["agentic"]["latency_s"] == 12.0
