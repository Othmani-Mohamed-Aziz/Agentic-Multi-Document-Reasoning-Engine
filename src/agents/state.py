from __future__ import annotations

from typing import Annotated

from langchain_core.documents import Document
from typing_extensions import TypedDict


def _merge_docs(a: list[Document], b: list[Document]) -> list[Document]:
    """Append documents from ``b`` whose content is not already in ``a``."""
    merged = list(a)
    seen = {d.page_content for d in a}
    for d in b:
        if d.page_content not in seen:
            seen.add(d.page_content)
            merged.append(d)
    return merged


class AgentState(TypedDict):
    # Input
    question: str

    # Every query issued so far, and the ones the next retrieval should run
    sub_questions: list[str]
    pending_queries: list[str]

    # Accumulated across iterations
    retrieved_docs: Annotated[list[Document], _merge_docs]

    # Output
    answer: str
    sources: list[str]

    # Control
    iteration: int
    sufficient: bool
