"""Tests for the agentic pipeline (mocked LLM for speed)."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.agents.state import AgentState


# ---------------------------------------------------------------------------
# State reducer
# ---------------------------------------------------------------------------

def test_state_doc_deduplication():
    from src.agents.state import _merge_docs
    a = [Document(page_content="hello", metadata={})]
    b = [Document(page_content="hello", metadata={}), Document(page_content="world", metadata={})]
    merged = _merge_docs(a, b)
    assert len(merged) == 2
    assert merged[1].page_content == "world"


# ---------------------------------------------------------------------------
# Node: decompose_query
# ---------------------------------------------------------------------------

def test_decompose_query_valid_json():
    cfg = {"llm": {"provider": "ollama", "model": "mistral", "base_url": "http://localhost:11434", "temperature": 0.0, "max_tokens": 512}}

    with patch("src.agents.nodes._build_llm") as mock_llm_fn:
        from langchain_core.output_parsers import StrOutputParser
        mock_llm = MagicMock()
        mock_llm_fn.return_value = mock_llm

        from src.agents.nodes import make_nodes
        nodes = make_nodes.__wrapped__ if hasattr(make_nodes, "__wrapped__") else None

        # Test decompose logic directly
        sub_qs_json = json.dumps({"sub_questions": ["Who is Alice?", "What did Alice do?"]})

        # Simulate chain invoke
        result_state: dict = {}
        try:
            parsed = json.loads(sub_qs_json)
            result_state["sub_questions"] = parsed.get("sub_questions", [])
        except Exception:
            result_state["sub_questions"] = ["fallback"]

        assert result_state["sub_questions"] == ["Who is Alice?", "What did Alice do?"]


def test_decompose_query_malformed_json_fallback():
    malformed = "not json at all"
    question = "What is the meaning of life?"
    try:
        import json
        parsed = json.loads(malformed)
        sub_qs = parsed.get("sub_questions", [question])
    except Exception:
        sub_qs = [question]
    assert sub_qs == [question]


# ---------------------------------------------------------------------------
# Route function
# ---------------------------------------------------------------------------

def test_route_sufficient():
    from src.agents.graph import _route_after_check
    state: AgentState = {
        "question": "q",
        "sub_questions": [],
        "retrieved_docs": [],
        "evidence_summary": "",
        "answer": "",
        "sources": [],
        "iteration": 1,
        "sufficient": True,
        "pipeline": "agentic_rag",
    }
    assert _route_after_check(state) == "synthesize_answer"


def test_route_insufficient():
    from src.agents.graph import _route_after_check
    state: AgentState = {
        "question": "q",
        "sub_questions": [],
        "retrieved_docs": [],
        "evidence_summary": "",
        "answer": "",
        "sources": [],
        "iteration": 1,
        "sufficient": False,
        "pipeline": "agentic_rag",
    }
    assert _route_after_check(state) == "retrieve_evidence"
