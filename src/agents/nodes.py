from __future__ import annotations

import logging

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.agents.state import AgentState
from src.rag.prompts import ANSWER_PROMPT, format_evidence
from src.utils.config import load_config
from src.utils.llm import build_llm, parse_json_object

logger = logging.getLogger(__name__)

MAX_SUB_QUESTIONS = 4
MAX_FOLLOW_UPS = 2

_DECOMPOSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You break complex questions into simpler sub-questions that can each be "
        "answered by searching a document collection. "
        "Return ONLY a JSON object: {{\"sub_questions\": [\"...\", \"...\"]}} "
        "with 2-4 self-contained strings. If the question is already simple, "
        "return a list containing just the original question."
    )),
    ("human", "Break this question into sub-questions:\n\n{question}"),
])

_SUFFICIENCY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "Decide whether the evidence is sufficient to answer every part of the question. "
        "Return ONLY a JSON object: "
        "{{\"sufficient\": true or false, \"follow_up_queries\": [\"...\"]}}. "
        "When something is missing, give 1-2 new search queries that target the missing "
        "information and differ from the queries already tried. Otherwise return an empty list."
    )),
    ("human", (
        "Question: {question}\n\n"
        "Queries already tried:\n{queries}\n\n"
        "Evidence:\n{evidence}"
    )),
])


def _clean_queries(value, exclude: list[str], limit: int) -> list[str]:
    """Keep up to ``limit`` distinct, non-empty string queries not in ``exclude``."""
    seen = {q.strip().lower() for q in exclude}
    cleaned: list[str] = []
    for q in value if isinstance(value, list) else []:
        if isinstance(q, str) and q.strip() and q.strip().lower() not in seen:
            seen.add(q.strip().lower())
            cleaned.append(q.strip())
    return cleaned[:limit]


def make_nodes(store=None, cfg: dict | None = None):
    """Build the graph's node functions around a shared store and LLM."""
    cfg = cfg or load_config()

    if store is None:
        from src.rag.store import VectorStore
        store = VectorStore(cfg)

    agent_cfg = cfg.get("agent", {})
    max_iterations: int = agent_cfg.get("max_iterations", 3)
    per_query_k: int = agent_cfg.get("top_k_per_query", 3)

    if agent_cfg.get("hyde", False):
        from src.rag.hyde import HyDERetriever
        store = HyDERetriever(store, cfg)

    reranker = None
    if agent_cfg.get("rerank", False):
        from src.rag.reranker import CrossEncoderReranker
        reranker = CrossEncoderReranker()

    json_llm = build_llm(cfg, json_mode=True, max_tokens=512)
    decompose_chain = _DECOMPOSE_PROMPT | json_llm | StrOutputParser()
    sufficiency_chain = _SUFFICIENCY_PROMPT | json_llm | StrOutputParser()
    synthesis_chain = ANSWER_PROMPT | build_llm(cfg) | StrOutputParser()

    def decompose_query(state: AgentState) -> dict:
        """Break the question into sub-questions."""
        question = state["question"]
        raw = decompose_chain.invoke({"question": question})
        try:
            queries = _clean_queries(
                parse_json_object(raw).get("sub_questions"), [], MAX_SUB_QUESTIONS
            )
        except ValueError as e:
            logger.warning("Decomposition output unusable (%s); using original question", e)
            queries = []
        queries = queries or [question]
        return {"sub_questions": queries, "pending_queries": queries}

    def retrieve_evidence(state: AgentState) -> dict:
        """Search for each pending query; the state reducer removes duplicates."""
        found: list[Document] = []
        for q in state["pending_queries"]:
            if reranker:
                # Over-fetch so the cross-encoder has candidates to choose from
                candidates = store.similarity_search(q, k=per_query_k * 3)
                found.extend(reranker.rerank(q, candidates, top_k=per_query_k))
            else:
                found.extend(store.similarity_search(q, k=per_query_k))
        return {"retrieved_docs": found, "iteration": state["iteration"] + 1}

    def check_sufficiency(state: AgentState) -> dict:
        """Judge the evidence and, if it falls short, propose new queries."""
        if state["iteration"] >= max_iterations:
            return {"sufficient": True, "pending_queries": []}

        tried = state["sub_questions"]
        raw = sufficiency_chain.invoke({
            "question": state["question"],
            "queries": "\n".join(f"- {q}" for q in tried),
            "evidence": format_evidence(state["retrieved_docs"]),
        })
        try:
            verdict = parse_json_object(raw)
        except ValueError as e:
            logger.warning("Sufficiency output unusable (%s); answering now", e)
            verdict = {"sufficient": True}

        follow_ups: list[str] = []
        if verdict.get("sufficient") is not True:
            follow_ups = _clean_queries(verdict.get("follow_up_queries"), tried, MAX_FOLLOW_UPS)

        # Without a new query, another retrieval would return the same passages
        return {
            "sufficient": not follow_ups,
            "pending_queries": follow_ups,
            "sub_questions": tried + follow_ups,
        }

    def synthesize_answer(state: AgentState) -> dict:
        """Generate the final answer with citations from retrieved evidence."""
        docs = state["retrieved_docs"]
        answer = synthesis_chain.invoke({
            "question": state["question"],
            "evidence": format_evidence(docs),
        })
        sources = list(dict.fromkeys(d.metadata.get("source", "unknown") for d in docs))
        return {"answer": answer, "sources": sources}

    return {
        "decompose_query": decompose_query,
        "retrieve_evidence": retrieve_evidence,
        "check_sufficiency": check_sufficiency,
        "synthesize_answer": synthesize_answer,
    }
