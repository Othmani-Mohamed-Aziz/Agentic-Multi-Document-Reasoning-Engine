from __future__ import annotations

import time
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.rag.store import VectorStore
from src.utils.config import load_config


_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a helpful assistant. Answer the question using ONLY the provided context. "
        "If the context does not contain the answer, say 'I don't have enough information.' "
        "Always cite your sources by mentioning the document name in brackets [source]."
    )),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def _format_docs(docs: list[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", f"doc_{i}")
        parts.append(f"[{src}]\n{d.page_content}")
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


class BaselineRAG:
    """
    Single-pass RAG: embed question → retrieve top-k → generate answer.
    Used as the comparison baseline.
    """

    def __init__(self, store: VectorStore | None = None, cfg: dict | None = None):
        self._cfg = cfg or load_config()
        self._store = store or VectorStore(self._cfg)
        self._llm = _build_llm(self._cfg)
        self._chain = _ANSWER_PROMPT | self._llm | StrOutputParser()

    def query(self, question: str) -> dict[str, Any]:
        t0 = time.perf_counter()

        docs = self._store.similarity_search(question)
        context = _format_docs(docs)
        answer = self._chain.invoke({"context": context, "question": question})
        latency = time.perf_counter() - t0

        return {
            "question": question,
            "answer": answer,
            "sources": [d.metadata.get("source", "") for d in docs],
            "retrieved_docs": docs,
            "latency_s": round(latency, 3),
            "pipeline": "baseline_rag",
        }
