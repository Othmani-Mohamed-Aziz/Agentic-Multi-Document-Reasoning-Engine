from __future__ import annotations

import logging
import re
from functools import partial
from pathlib import Path

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.utils.config import load_config

logger = logging.getLogger(__name__)

_LOADER_MAP = {
    ".pdf": PyPDFLoader,
    ".txt": partial(TextLoader, encoding="utf-8"),
    ".md": partial(TextLoader, encoding="utf-8"),
    ".docx": Docx2txtLoader,
}


_LIGATURES = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"})


def _clean_pdf_text(text: str) -> str:
    """Undo ligatures and end-of-line hyphenation, which break keyword matching."""
    text = text.translate(_LIGATURES)
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    # A capital or digit usually follows a real hyphen, as in "RAG-\nToken"
    return re.sub(r"(?<=\w)-\n(?=[A-Z0-9])", "-", text)


def load_file(path: str | Path) -> list[Document]:
    p = Path(path)
    loader_cls = _LOADER_MAP.get(p.suffix.lower())
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {p.suffix}")
    docs = loader_cls(str(p)).load()
    # Loaders store the full path; citations and metrics need the file name
    for d in docs:
        d.metadata["source"] = p.name
        if p.suffix.lower() == ".pdf":
            d.page_content = _clean_pdf_text(d.page_content)
    return docs


def load_directory(directory: str | Path) -> list[Document]:
    docs: list[Document] = []
    for p in sorted(Path(directory).rglob("*")):
        if not p.is_file() or p.suffix.lower() not in _LOADER_MAP:
            continue
        try:
            docs.extend(load_file(p))
        except Exception as e:
            logger.warning("Skipping %s: %s", p, e)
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
