"""Shared fixtures: a scripted LLM and an in-memory store, so tests need no Ollama."""
from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda


class FakeStore:
    """Returns the documents registered for each query and records the calls."""

    def __init__(self, hits: dict[str, list[Document]]):
        self.hits = hits
        self.queries: list[str] = []

    def similarity_search(self, query, k=None):
        self.queries.append(query)
        return self.hits.get(query, [])[:k]


@pytest.fixture
def make_store():
    return FakeStore


@pytest.fixture
def script_llm(monkeypatch):
    """Replace every pipeline LLM with one that replays the given outputs in order."""
    def _install(*outputs: str) -> list[str]:
        remaining = iter(outputs)
        prompts: list[str] = []

        def _reply(prompt):
            prompts.append(prompt.to_string())
            return next(remaining)

        for module in ("src.agents.nodes", "src.rag.baseline"):
            monkeypatch.setattr(f"{module}.build_llm", lambda *a, **k: RunnableLambda(_reply))
        return prompts

    return _install


@pytest.fixture
def cfg() -> dict:
    return {"agent": {"max_iterations": 3, "top_k_per_query": 3}}
