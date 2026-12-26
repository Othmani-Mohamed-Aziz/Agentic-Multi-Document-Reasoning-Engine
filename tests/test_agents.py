"""Tests that run the real LangGraph graph against a scripted LLM."""
from __future__ import annotations

import json

from langchain_core.documents import Document

from src.agents import run_agent
from src.agents.state import _merge_docs

DOC_A = Document(page_content="A facts", metadata={"source": "a.txt"})
DOC_B = Document(page_content="B facts", metadata={"source": "b.txt"})


def _plan(*queries):
    return json.dumps({"sub_questions": list(queries)})


def _verdict(sufficient, *queries):
    return json.dumps({"sufficient": sufficient, "follow_up_queries": list(queries)})


def test_merge_docs_deduplicates():
    assert _merge_docs([DOC_A], [DOC_A, DOC_B, DOC_B]) == [DOC_A, DOC_B]


def test_decomposes_and_answers_from_all_documents(script_llm, make_store, cfg):
    prompts = script_llm(_plan("qa", "qb"), _verdict(True), "answer [a.txt] [b.txt]")
    store = make_store({"qa": [DOC_A], "qb": [DOC_B]})

    result = run_agent("question", store=store, cfg=cfg)

    assert store.queries == ["question", "qa", "qb"]
    assert result["sources"] == ["a.txt", "b.txt"]
    assert result["answer"] == "answer [a.txt] [b.txt]"
    assert result["iterations"] == 1
    assert "A facts" in prompts[-1] and "B facts" in prompts[-1]


def test_insufficient_evidence_triggers_only_the_follow_up_query(script_llm, make_store, cfg):
    script_llm(_plan("qa"), _verdict(False, "qb"), _verdict(True), "done")
    store = make_store({"qa": [DOC_A], "qb": [DOC_B]})

    result = run_agent("question", store=store, cfg=cfg)

    assert store.queries == ["question", "qa", "qb"]
    assert result["iterations"] == 2
    assert result["retrieved_docs"] == [DOC_A, DOC_B]


def test_stops_at_max_iterations(script_llm, make_store, cfg):
    script_llm(_plan("q1"), _verdict(False, "q2"), _verdict(False, "q3"), "done")
    result = run_agent("question", store=make_store({}), cfg=cfg)
    assert result["iterations"] == 3


def test_repeated_follow_up_does_not_loop(script_llm, make_store, cfg):
    script_llm(_plan("qa"), _verdict(False, "QA"), "done")
    result = run_agent("question", store=make_store({"qa": [DOC_A]}), cfg=cfg)
    assert result["iterations"] == 1


def test_unusable_plan_falls_back_to_original_question(script_llm, make_store, cfg):
    script_llm("not json", _verdict(True), "done")
    store = make_store({"question": [DOC_A]})
    assert run_agent("question", store=store, cfg=cfg)["sub_questions"] == ["question"]
    assert store.queries == ["question"]
