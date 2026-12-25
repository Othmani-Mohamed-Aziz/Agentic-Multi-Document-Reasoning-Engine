"""
Hypothetical Document Embeddings (HyDE) retrieval.

Instead of embedding the raw question, the LLM generates a hypothetical
answer passage, which is then embedded. This bridges the vocabulary gap
between short queries and long document passages.

Reference: Gao et al. (2022) — Precise Zero-Shot Dense Retrieval without
Relevance Labels (https://arxiv.org/abs/2212.10496)
"""
from __future__ import annotations

import logging

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.utils.llm import build_llm

logger = logging.getLogger(__name__)

_HYDE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a knowledgeable assistant. Write a concise, factual passage "
        "(3-5 sentences) that would directly answer the following question. "
        "Write only the passage, no preamble."
    )),
    ("human", "{question}"),
])


class HyDERetriever:
    """
    Wraps a VectorStore and transparently applies HyDE before retrieval.
    Can be used as a drop-in replacement wherever store.similarity_search is called.
    """

    def __init__(self, store, cfg: dict):
        self._store = store
        self._chain = _HYDE_PROMPT | build_llm(cfg, max_tokens=256) | StrOutputParser()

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
