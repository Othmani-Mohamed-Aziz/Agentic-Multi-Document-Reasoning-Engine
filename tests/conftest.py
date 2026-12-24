"""Shared pytest fixtures."""
from __future__ import annotations

import pytest
from langchain_core.documents import Document


@pytest.fixture
def sample_docs() -> list[Document]:
    return [
        Document(
            page_content="Paris is the capital of France. It is known for the Eiffel Tower.",
            metadata={"source": "geography.txt"},
        ),
        Document(
            page_content="The Amazon rainforest produces 20% of the world's oxygen.",
            metadata={"source": "environment.txt"},
        ),
        Document(
            page_content="Photosynthesis converts sunlight into chemical energy in plants.",
            metadata={"source": "biology.txt"},
        ),
    ]


@pytest.fixture
def minimal_cfg() -> dict:
    return {
        "llm": {
            "provider": "ollama",
            "model": "mistral",
            "base_url": "http://localhost:11434",
            "temperature": 0.0,
            "max_tokens": 512,
        },
        "embeddings": {"model": "all-MiniLM-L6-v2"},
        "vector_store": {"persist_dir": "/tmp/test_chroma", "collection_name": "test"},
        "retrieval": {"top_k": 3},
        "ingestion": {"chunk_size": 256, "chunk_overlap": 32, "separators": ["\n\n", "\n", " "]},
        "agent": {"max_iterations": 2, "min_evidence_docs": 2},
    }
