from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_core.documents import Document

from src.utils.config import load_config

logger = logging.getLogger(__name__)

_LOADER_MAP = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
    ".docx": Docx2txtLoader,
}


def load_file(path: str | Path) -> list[Document]:
    p = Path(path)
    loader_cls = _LOADER_MAP.get(p.suffix.lower())
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {p.suffix}")
    loader = loader_cls(str(p))
    docs = loader.load()
    # Attach source metadata
    for d in docs:
        d.metadata.setdefault("source", p.name)
    return docs


def load_directory(directory: str | Path, glob: str = "**/*") -> list[Document]:
    p = Path(directory)
    docs: list[Document] = []
    for suffix, loader_cls in _LOADER_MAP.items():
        pattern = f"**/*{suffix}"
        try:
            loader = DirectoryLoader(
                str(p), glob=pattern, loader_cls=loader_cls, silent_errors=True
            )
            loaded = loader.load()
            for d in loaded:
                d.metadata.setdefault("source", Path(d.metadata.get("source", "")).name)
            docs.extend(loaded)
        except Exception as e:
            logger.warning(f"Could not load {suffix} files from {p}: {e}")
    return docs


def chunk_documents(docs: list[Document], cfg: dict | None = None) -> list[Document]:
    cfg = cfg or load_config()
    ing = cfg.get("ingestion", {})
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=ing.get("chunk_size", 512),
        chunk_overlap=ing.get("chunk_overlap", 64),
        separators=ing.get("separators", ["\n\n", "\n", ". ", " "]),
    )
    chunks = splitter.split_documents(docs)
    logger.info(f"Chunked {len(docs)} docs → {len(chunks)} chunks")
    return chunks


def ingest_documents(
    source: str | Path,
    store=None,
    reset: bool = False,
    cfg: dict | None = None,
) -> int:
    """Load, chunk, and add documents to the vector store. Returns chunk count."""
    from src.rag.store import VectorStore

    cfg = cfg or load_config()
    p = Path(source)

    raw_docs = load_file(p) if p.is_file() else load_directory(p)
    if not raw_docs:
        raise ValueError(f"No documents found at {source}")

    chunks = chunk_documents(raw_docs, cfg)

    vs = store or VectorStore(cfg)
    if reset:
        vs.reset()
    vs.add_documents(chunks)
    return len(chunks)
