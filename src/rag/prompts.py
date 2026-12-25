"""Answer prompt and evidence formatting shared by both pipelines."""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a research assistant. Using ONLY the provided evidence passages, "
        "write an accurate, concise answer to the question. "
        "Cite the source of each claim inline with the file name in square brackets, "
        "exactly as shown above each passage, for example [report.txt]. "
        "If the evidence is insufficient, clearly state what is missing."
    )),
    ("human", "Question: {question}\n\nEvidence:\n{evidence}"),
])


def format_evidence(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(
        f"[{d.metadata.get('source', 'unknown')}]\n{d.page_content}" for d in docs
    )
