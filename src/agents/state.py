from __future__ import annotations

from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.documents import Document


def _merge_docs(a: list[Document], b: list[Document]) -> list[Document]:
    """Deduplicate by page_content when merging retrieved doc lists."""
    seen = {d.page_content for d in a}
    return a + [d for d in b if d.page_content not in seen]


class AgentState(TypedDict):
    # Input
    question: str

    # Decomposition
    sub_questions: list[str]

    # Retrieval (accumulated across iterations)
    retrieved_docs: Annotated[list[Document], _merge_docs]

    # Synthesis
    evidence_summary: str
    answer: str
    sources: list[str]

    # Control
    iteration: int
    sufficient: bool
    pipeline: str
