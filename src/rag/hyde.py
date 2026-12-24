from __future__ import annotations

"""
Hypothetical Document Embeddings (HyDE) retrieval.

Instead of embedding the raw question, the LLM generates a hypothetical
answer passage, which is then embedded. This bridges the vocabulary gap
between short queries and long document passages.

Reference: Gao et al. (2022) — Precise Zero-Shot Dense Retrieval without
Relevance Labels (https://arxiv.org/abs/2212.10496)
"""

import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)

_HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a knowledgeable assistant. Write a concise, factual passage "
        "(3-5 sentences) that would directly answer the following question. "
        "Write only the passage, no preamble."
    )),
    ("human", "{question}"),
])


def _build_llm(cfg: dict):
    llm_cfg = cfg.get("llm", {})
    provider = llm_cfg.get("provider", "ollama")
    model = llm_cfg.get("model", "mistral")
    temperature = llm_cfg.get("temperature", 0.0)

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=model,
            base_url=llm_cfg.get("base_url", "http://localhost:11434"),
            temperature=temperature,
            num_predict=256,
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=temperature, max_tokens=256)
    else:
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, temperature=temperature, max_tokens=256)


class HyDERetriever:
    """
    Wraps a VectorStore and transparently applies HyDE before retrieval.
    Can be used as a drop-in replacement wherever store.similarity_search is called.
    """

    def __init__(self, store, cfg: dict):
        self._store = store
        self._cfg = cfg
        self._llm = _build_llm(cfg)
        self._chain = _HYDE_PROMPT | self._llm | StrOutputParser()

    def _hypothetical_document(self, question: str) -> str:
        try:
            return self._chain.invoke({"question": question})
        except Exception as e:
            logger.warning(f"HyDE generation failed ({e}); falling back to raw query")
            return question

    def similarity_search(self, query: str, k: int | None = None) -> list[Document]:
        hyp_doc = self._hypothetical_document(query)
        logger.debug(f"HyDE passage: {hyp_doc[:120]}…")
        return self._store.similarity_search(hyp_doc, k=k)

    def similarity_search_with_score(
        self, query: str, k: int | None = None
    ) -> list[tuple[Document, float]]:
        hyp_doc = self._hypothetical_document(query)
        return self._store.similarity_search_with_score(hyp_doc, k=k)
