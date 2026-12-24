from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Re-scores retrieved documents with a cross-encoder for precision.
    Falls back gracefully if sentence-transformers is not installed.
    """

    _model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    _model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self._model_name)
            except Exception as e:
                logger.warning(f"CrossEncoder unavailable ({e}); reranking disabled")
                self._model = False
        return self._model

    def rerank(self, query: str, docs: list[Document], top_k: int | None = None) -> list[Document]:
        model = self._load()
        if not model or not docs:
            return docs[:top_k] if top_k else docs

        pairs = [(query, d.page_content) for d in docs]
        try:
            scores = model.predict(pairs)
            ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
            reranked = [d for _, d in ranked]
            return reranked[:top_k] if top_k else reranked
        except Exception as e:
            logger.warning(f"Reranking failed ({e}); returning original order")
            return docs[:top_k] if top_k else docs
