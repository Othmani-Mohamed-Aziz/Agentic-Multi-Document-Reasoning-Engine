from __future__ import annotations

import hashlib
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.utils.config import PROJECT_ROOT, load_config


def _make_embeddings(cfg: dict) -> HuggingFaceEmbeddings:
    emb_cfg = cfg.get("embeddings", {})
    model_name = emb_cfg.get("model", "all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


class VectorStore:
    """Thin wrapper around ChromaDB + LangChain for persistent document storage."""

    def __init__(self, cfg: dict | None = None):
        self._cfg = cfg or load_config()
        vs_cfg = self._cfg.get("vector_store", {})
        self._persist_dir = str(
            (PROJECT_ROOT / vs_cfg.get("persist_dir", "data/chroma_db")).resolve()
        )
        self._collection = vs_cfg.get("collection_name", "documents")
        self._embeddings = _make_embeddings(self._cfg)
        self._client: chromadb.PersistentClient | None = None
        self._store: Chroma | None = None

    def _get_client(self) -> chromadb.PersistentClient:
        if self._client is None:
            self._client = chromadb.PersistentClient(path=self._persist_dir)
        return self._client

    def _get_store(self) -> Chroma:
        if self._store is None:
            self._store = Chroma(
                client=self._get_client(),
                collection_name=self._collection,
                embedding_function=self._embeddings,
            )
        return self._store

    def add_documents(self, docs: list[Any]) -> None:
        """Add documents under content-derived IDs, so re-indexing never duplicates."""
        by_id = {
            hashlib.sha256(
                f"{d.metadata.get('source', '')}\0{d.page_content}".encode()
            ).hexdigest(): d
            for d in docs
        }
        self._get_store().add_documents(list(by_id.values()), ids=list(by_id))

    def similarity_search(self, query: str, k: int | None = None) -> list[Any]:
        cfg_k = self._cfg.get("retrieval", {}).get("top_k", 6)
        return self._get_store().similarity_search(query, k=k or cfg_k)

    def similarity_search_with_score(self, query: str, k: int | None = None) -> list[tuple[Any, float]]:
        cfg_k = self._cfg.get("retrieval", {}).get("top_k", 6)
        return self._get_store().similarity_search_with_score(query, k=k or cfg_k)

    def as_retriever(self, **kwargs):
        cfg_k = self._cfg.get("retrieval", {}).get("top_k", 6)
        return self._get_store().as_retriever(search_kwargs={"k": cfg_k}, **kwargs)

    def reset(self) -> None:
        """Drop and recreate the collection."""
        client = self._get_client()
        try:
            client.delete_collection(self._collection)
        except Exception:
            pass
        self._store = None

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        return self._embeddings
