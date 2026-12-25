from __future__ import annotations

import time
from typing import Any

from langgraph.graph import END, StateGraph

from src.agents.nodes import make_nodes
from src.agents.state import AgentState
from src.utils.config import load_config


def _route_after_check(state: AgentState) -> str:
    return "synthesize_answer" if state["sufficient"] else "retrieve_evidence"


def build_agent_graph(store=None, cfg: dict | None = None):
    """Compile the decompose -> retrieve -> check -> synthesize graph."""
    graph = StateGraph(AgentState)
    for name, node in make_nodes(store=store, cfg=cfg or load_config()).items():
        graph.add_node(name, node)

    graph.set_entry_point("decompose_query")
    graph.add_edge("decompose_query", "retrieve_evidence")
    graph.add_edge("retrieve_evidence", "check_sufficiency")
    graph.add_conditional_edges(
        "check_sufficiency",
        _route_after_check,
        ["synthesize_answer", "retrieve_evidence"],
    )
    graph.add_edge("synthesize_answer", END)
    return graph.compile()


def run_agent(question: str, store=None, cfg: dict | None = None) -> dict[str, Any]:
    """Run the agentic RAG pipeline and return the result dict."""
    app = build_agent_graph(store=store, cfg=cfg)

    t0 = time.perf_counter()
    final_state = app.invoke({
        "question": question,
        "sub_questions": [],
        "pending_queries": [],
        "retrieved_docs": [],
        "answer": "",
        "sources": [],
        "iteration": 0,
        "sufficient": False,
    })
    latency = time.perf_counter() - t0

    return {
        "question": question,
        "answer": final_state["answer"],
        "sources": final_state["sources"],
        "sub_questions": final_state["sub_questions"],
        "retrieved_docs": final_state["retrieved_docs"],
        "iterations": final_state["iteration"],
        "latency_s": round(latency, 3),
        "pipeline": "agentic_rag",
    }
