from __future__ import annotations

import time
from typing import Any

from langgraph.graph import StateGraph, END

from src.agents.state import AgentState
from src.agents.nodes import make_nodes
from src.utils.config import load_config


def _route_after_check(state: AgentState) -> str:
    """Route to synthesize if sufficient, else loop back to retrieve."""
    return "synthesize_answer" if state.get("sufficient", True) else "retrieve_evidence"


def build_agent_graph(store=None, cfg: dict | None = None) -> StateGraph:
    cfg = cfg or load_config()
    nodes = make_nodes(store=store, cfg=cfg)

    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("decompose_query", nodes["decompose_query"])
    graph.add_node("retrieve_evidence", nodes["retrieve_evidence"])
    graph.add_node("check_sufficiency", nodes["check_sufficiency"])
    graph.add_node("synthesize_answer", nodes["synthesize_answer"])

    # Edges
    graph.set_entry_point("decompose_query")
    graph.add_edge("decompose_query", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "check_sufficiency")
    graph.add_conditional_edges(
        "check_sufficiency",
        _route_after_check,
        {
            "synthesize_answer": "synthesize_answer",
            "retrieve_evidence": "retrieve_evidence",
        },
    )
    graph.add_edge("synthesize_answer", END)

    return graph.compile()


def run_agent(question: str, store=None, cfg: dict | None = None) -> dict[str, Any]:
    """Run the agentic RAG pipeline and return the result dict."""
    cfg = cfg or load_config()
    app = build_agent_graph(store=store, cfg=cfg)

    t0 = time.perf_counter()
    initial_state: AgentState = {
        "question": question,
        "sub_questions": [],
        "retrieved_docs": [],
        "evidence_summary": "",
        "answer": "",
        "sources": [],
        "iteration": 0,
        "sufficient": False,
        "pipeline": "agentic_rag",
    }

    final_state = app.invoke(initial_state)
    latency = time.perf_counter() - t0

    return {
        "question": question,
        "answer": final_state.get("answer", ""),
        "sources": final_state.get("sources", []),
        "sub_questions": final_state.get("sub_questions", []),
        "retrieved_docs": final_state.get("retrieved_docs", []),
        "iterations": final_state.get("iteration", 1),
        "latency_s": round(latency, 3),
        "pipeline": "agentic_rag",
    }
