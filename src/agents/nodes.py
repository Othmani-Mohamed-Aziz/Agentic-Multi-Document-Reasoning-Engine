from __future__ import annotations

import json
import logging

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

from src.agents.state import AgentState
from src.utils.config import load_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_DECOMPOSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an expert at breaking complex questions into simpler sub-questions "
        "that can each be answered by searching a document collection. "
        "Return a JSON object with key 'sub_questions' containing a list of 2-4 strings. "
        "If the question is already simple, return a list with just the original question."
    )),
    ("human", "Break this question into sub-questions:\n\n{question}"),
])

_SUFFICIENCY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "Given the original question and the retrieved evidence, determine whether "
        "the evidence is sufficient to answer the question. "
        "Return JSON: {{\"sufficient\": true/false, \"reason\": \"...\"}}"
    )),
    ("human", (
        "Original question: {question}\n\n"
        "Retrieved evidence ({n_docs} passages):\n{evidence}\n\n"
        "Is this evidence sufficient?"
    )),
])

_SYNTHESIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a research assistant. Using ONLY the provided evidence passages, "
        "write a comprehensive, accurate answer to the question. "
        "Cite sources inline using [source_name] notation. "
        "If the evidence is insufficient, clearly state what is missing."
    )),
    ("human", (
        "Question: {question}\n\n"
        "Evidence:\n{evidence}\n\n"
        "Provide a well-structured answer with citations."
    )),
])


def _format_evidence(docs: list[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", f"doc_{i}")
        parts.append(f"[{src}] (passage {i}):\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def _build_llm(cfg: dict):
    llm_cfg = cfg.get("llm", {})
    provider = llm_cfg.get("provider", "ollama")
    model = llm_cfg.get("model", "mistral")
    temperature = llm_cfg.get("temperature", 0.0)
    max_tokens = llm_cfg.get("max_tokens", 2048)

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=model,
            base_url=llm_cfg.get("base_url", "http://localhost:11434"),
            temperature=temperature,
            num_predict=max_tokens,
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=temperature, max_tokens=max_tokens)
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, temperature=temperature, max_tokens=max_tokens)
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")


# ---------------------------------------------------------------------------
# Node factory – produces closures that capture shared resources
# ---------------------------------------------------------------------------

def make_nodes(store=None, cfg: dict | None = None):
    cfg = cfg or load_config()
    llm = _build_llm(cfg)

    if store is None:
        from src.rag.store import VectorStore
        store = VectorStore(cfg)

    agent_cfg = cfg.get("agent", {})
    max_iterations: int = agent_cfg.get("max_iterations", 3)
    min_evidence: int = agent_cfg.get("min_evidence_docs", 3)
    top_k: int = cfg.get("retrieval", {}).get("top_k", 6)
    use_hyde: bool = agent_cfg.get("hyde", False)
    use_rerank: bool = agent_cfg.get("rerank", False)

    # Optional HyDE wrapper
    retrieval_store = store
    if use_hyde:
        from src.rag.hyde import HyDERetriever
        retrieval_store = HyDERetriever(store, cfg)

    # Optional cross-encoder reranker
    reranker = None
    if use_rerank:
        from src.rag.reranker import CrossEncoderReranker
        reranker = CrossEncoderReranker()

    # Chains
    decompose_chain = _DECOMPOSE_PROMPT | llm | StrOutputParser()
    sufficiency_chain = _SUFFICIENCY_PROMPT | llm | StrOutputParser()
    synthesis_chain = _SYNTHESIS_PROMPT | llm | StrOutputParser()

    # ------------------------------------------------------------------
    def decompose_query(state: AgentState) -> dict:
        """Break the question into sub-questions."""
        question = state["question"]
        try:
            raw = decompose_chain.invoke({"question": question})
            parsed = json.loads(raw)
            sub_qs = parsed.get("sub_questions", [question])
        except Exception as e:
            logger.warning(f"Decomposition parsing failed ({e}), using original question")
            sub_qs = [question]

        logger.info(f"Sub-questions: {sub_qs}")
        return {
            "sub_questions": sub_qs,
            "iteration": state.get("iteration", 0),
            "pipeline": "agentic_rag",
        }

    # ------------------------------------------------------------------
    def retrieve_evidence(state: AgentState) -> dict:
        """Retrieve docs for each sub-question (deduplication via state reducer)."""
        sub_qs = state.get("sub_questions", [state["question"]])
        all_docs: list[Document] = []
        seen_content: set[str] = set()

        for q in sub_qs:
            docs = retrieval_store.similarity_search(q, k=top_k)
            for d in docs:
                if d.page_content not in seen_content:
                    seen_content.add(d.page_content)
                    all_docs.append(d)

        if reranker and all_docs:
            all_docs = reranker.rerank(state["question"], all_docs, top_k=top_k * len(sub_qs))

        logger.info(f"Retrieved {len(all_docs)} unique passages across {len(sub_qs)} sub-questions")
        return {
            "retrieved_docs": all_docs,
            "iteration": state.get("iteration", 0) + 1,
        }

    # ------------------------------------------------------------------
    def check_sufficiency(state: AgentState) -> dict:
        """Decide if retrieved evidence is enough to answer the question."""
        docs = state.get("retrieved_docs", [])
        iteration = state.get("iteration", 1)

        # Hard limits: always answer after max iterations or enough docs
        if iteration >= max_iterations or len(docs) >= min_evidence:
            return {"sufficient": True}

        evidence = _format_evidence(docs[:6])  # cap for prompt length
        try:
            raw = sufficiency_chain.invoke({
                "question": state["question"],
                "evidence": evidence,
                "n_docs": len(docs),
            })
            parsed = json.loads(raw)
            sufficient = bool(parsed.get("sufficient", True))
        except Exception as e:
            logger.warning(f"Sufficiency check failed ({e}), defaulting to sufficient=True")
            sufficient = True

        return {"sufficient": sufficient}

    # ------------------------------------------------------------------
    def synthesize_answer(state: AgentState) -> dict:
        """Generate the final answer with citations from retrieved evidence."""
        docs = state.get("retrieved_docs", [])
        evidence = _format_evidence(docs)

        answer = synthesis_chain.invoke({
            "question": state["question"],
            "evidence": evidence,
        })

        sources = list(dict.fromkeys(
            d.metadata.get("source", "") for d in docs
        ))

        return {
            "answer": answer,
            "evidence_summary": evidence[:2000],  # truncated for storage
            "sources": sources,
        }

    # ------------------------------------------------------------------
    return {
        "decompose_query": decompose_query,
        "retrieve_evidence": retrieve_evidence,
        "check_sufficiency": check_sufficiency,
        "synthesize_answer": synthesize_answer,
    }
