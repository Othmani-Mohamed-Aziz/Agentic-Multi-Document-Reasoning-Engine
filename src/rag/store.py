from __future__ import annotations

import hashlib
import re
from pathlib import Path

import chromadb
import numpy as np
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

from src.rag.reranker import CrossEncoderReranker
from src.utils.config import PROJECT_ROOT, load_config

_ADD_BATCH = 1000  # Chroma limits how many records one call may add

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how in is it its of on or "
    "that the their this to was were what when which who why with".split()
)


def _make_embeddings(cfg: dict) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=cfg.get("embeddings", {}).get("model", "all-MiniLM-L6-v2"),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in _STOPWORDS]


def _with_title(doc: Document) -> str:
    """Prefix the file name, since a passage rarely says which document it is from."""
    title = re.sub(r"[_\-]+", " ", Path(doc.metadata.get("source", "")).stem)
    return f"{title}\n{doc.page_content}"


class VectorStore:
    """
    Persistent document store with hybrid search.

    Embedding search and BM25 keyword search each nominate candidates, and a
    cross-encoder picks the best ones. The two candidate lists are pooled rather
    than rank-averaged: averaging lets a poor ranking push down a good one.
    """

    def __init__(self, cfg: dict | None = None):
        self._cfg = cfg or load_config()
        vs_cfg = self._cfg.get("vector_store", {})
        self._persist_dir = str(
            (PROJECT_ROOT / vs_cfg.get("persist_dir", "data/chroma_db")).resolve()
        )
        self._collection_name = vs_cfg.get("collection_name", "documents")

        ret_cfg = self._cfg.get("retrieval", {})
        self._top_k: int = ret_cfg.get("top_k", 6)
        self._candidates: int = ret_cfg.get("candidates", 15)
        self._hybrid: bool = ret_cfg.get("hybrid", True)
        self._reranker = CrossEncoderReranker() if ret_cfg.get("rerank", True) else None

        self._embeddings = _make_embeddings(self._cfg)
        self._client = chromadb.PersistentClient(path=self._persist_dir)
        self._collection = self._client.get_or_create_collection(self._collection_name)
        self._bm25: BM25Okapi | None = None
        self._bm25_docs: list[Document] = []

    def add_documents(self, docs: list[Document]) -> None:
        """Add documents under content-derived IDs, so re-indexing never duplicates."""
        by_id = {
            hashlib.sha256(
                f"{d.metadata.get('source', '')}\0{d.page_content}".encode()
            ).hexdigest(): d
            for d in docs
        }
        ids, unique = list(by_id), list(by_id.values())
        for i in range(0, len(ids), _ADD_BATCH):
            batch = unique[i : i + _ADD_BATCH]
            self._collection.upsert(
                ids=ids[i : i + _ADD_BATCH],
                embeddings=self._embeddings.embed_documents([_with_title(d) for d in batch]),
                documents=[d.page_content for d in batch],
                metadatas=[d.metadata for d in batch],
            )
        self._bm25 = None

    def _embedding_search(self, query: str, k: int) -> list[Document]:
        hits = self._collection.query(
            query_embeddings=[self._embeddings.embed_query(query)], n_results=k
        )
        return [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(hits["documents"][0], hits["metadatas"][0])
        ]

    def _keyword_search(self, query: str, k: int) -> list[Document]:
        # The count check picks up documents indexed by another process
        if self._bm25 is None or len(self._bm25_docs) != self._collection.count():
            stored = self._collection.get()
            self._bm25_docs = [
                Document(page_content=text, metadata=meta or {})
                for text, meta in zip(stored["documents"], stored["metadatas"])
            ]
            self._bm25 = BM25Okapi([_tokenize(_with_title(d)) for d in self._bm25_docs])
        scores = self._bm25.get_scores(_tokenize(query))
        best = np.argsort(-scores, kind="stable")[:k]
        return [self._bm25_docs[i] for i in best if scores[i] > 0]

    def similarity_search(self, query: str, k: int | None = None) -> list[Document]:
        """Return the ``k`` best passages for ``query``."""
        k = k or self._top_k
        if self._collection.count() == 0:
            return []

        pool = max(k, self._candidates) if self._hybrid or self._reranker else k
        ranked = [self._embedding_search(query, pool)]
        if self._hybrid:
            ranked.insert(0, self._keyword_search(query, pool))

        # Interleave, so both searches contribute even when reranking is off
        found: dict[tuple[str, str], Document] = {}
        for i in range(pool):
            for docs in ranked:
                if i < len(docs):
                    key = (docs[i].metadata.get("source", ""), docs[i].page_content)
                    found.setdefault(key, docs[i])
        candidates = list(found.values())

        if self._reranker:
            return self._reranker.rerank(query, candidates, top_k=k, text=_with_title)
        return candidates[:k]

    def reset(self) -> None:
        """Drop and recreate the collection."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(self._collection_name)
        self._bm25 = None
