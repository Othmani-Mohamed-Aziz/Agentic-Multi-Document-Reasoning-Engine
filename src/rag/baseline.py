from __future__ import annotations

import time
from typing import Any

from langchain_core.output_parsers import StrOutputParser

from src.rag.prompts import ANSWER_PROMPT, format_evidence
from src.rag.store import VectorStore
from src.utils.config import load_config
from src.utils.llm import build_llm


class BaselineRAG:
    """
    Single-pass RAG: embed question -> retrieve top-k -> generate answer.

    Uses the same answer prompt and model as the agent, so differences in the
    comparison come from decomposition and iterative retrieval alone.
    """

    def __init__(self, store: VectorStore | None = None, cfg: dict | None = None):
        self._cfg = cfg or load_config()
        self._store = store or VectorStore(self._cfg)
        self._chain = ANSWER_PROMPT | build_llm(self._cfg) | StrOutputParser()

    def query(self, question: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        docs = self._store.similarity_search(question)
        answer = self._chain.invoke({"question": question, "evidence": format_evidence(docs)})
        latency = time.perf_counter() - t0

        return {
            "question": question,
            "answer": answer,
            "sources": list(dict.fromkeys(d.metadata.get("source", "unknown") for d in docs)),
            "retrieved_docs": docs,
            "latency_s": round(latency, 3),
            "pipeline": "baseline_rag",
        }
