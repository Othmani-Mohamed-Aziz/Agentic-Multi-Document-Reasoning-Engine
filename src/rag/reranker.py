from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

from langchain_core.documents import Document

_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def _load_model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(_MODEL_NAME, device="cpu")


class CrossEncoderReranker:
    """Orders candidate passages by reading each one together with the query."""

    def rerank(
        self,
        query: str,
        docs: list[Document],
        top_k: int,
        text: Callable[[Document], str] = lambda d: d.page_content,
    ) -> list[Document]:
        if not docs:
            return []
        scores = _load_model().predict([(query, text(d)) for d in docs])
        ranked = sorted(zip(scores, docs), key=lambda pair: pair[0], reverse=True)
        return [d for _, d in ranked[:top_k]]
