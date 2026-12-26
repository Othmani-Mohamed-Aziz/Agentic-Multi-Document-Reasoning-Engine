from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
from langchain_core.documents import Document

from src.utils.config import load_config

logger = logging.getLogger(__name__)

METRIC_KEYS = [
    "latency_s",
    "n_retrieved",
    "precision",
    "recall",
    "mrr",
    "evidence_coverage",
    "correctness",
    "citation_accuracy",
    "faithfulness",
]


# ---------------------------------------------------------------------------
# Retrieval metrics: relevance is judged at document (source file) level
# ---------------------------------------------------------------------------

def precision(retrieved: list[str], relevant: list[str]) -> float:
    """Fraction of retrieved passages that come from a relevant source."""
    return sum(r in relevant for r in retrieved) / len(retrieved) if retrieved else 0.0


def recall(retrieved: list[str], relevant: list[str]) -> float:
    """Fraction of relevant sources with at least one retrieved passage."""
    wanted = set(relevant)
    return len(wanted & set(retrieved)) / len(wanted) if wanted else 0.0


def mrr(retrieved: list[str], relevant: list[str]) -> float:
    """Reciprocal rank of the first passage from a relevant source."""
    for i, r in enumerate(retrieved, 1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def citation_accuracy(answer: str, retrieved: list[str]) -> float | None:
    """Fraction of cited file names that were retrieved; None if nothing is cited."""
    cited = {
        name.strip()
        for group in re.findall(r"\[([^\[\]]+)\]", answer)
        for name in re.split(r"[,;]", group)
        if re.search(r"\.\w{2,4}$", name.strip())
    }
    return len(cited & set(retrieved)) / len(cited) if cited else None


def _normalize(text: str) -> str:
    """Drop case, spaces and hyphens, so "Llama 2" matches "Llama2"."""
    return re.sub(r"[\s\-\u2010-\u2015]+", "", text.lower())


def fact_coverage(text: str, facts: list[list[str]]) -> float:
    """Fraction of facts found in ``text``; each fact lists its accepted spellings."""
    haystack = _normalize(text)
    return sum(any(_normalize(alt) in haystack for alt in fact) for fact in facts) / len(facts)


# Statements such as "the evidence does not mention X"
_ABSENCE = re.compile(
    r"\b(?:not|n't|never)\s+(?:\w+ly\s+)?(?:provide|mention|discuss|state|specif|contain|give"
    r"|say|describe|include|indicate|address|available|enough|sufficient)"
    r"|\bmore\s+(?:\w+\s+)?information\b.*\bneeded\b|\bsilent\s+on\b"
    r"|\bmissing\s+information\b|\bwithout\s+providing\b"
    r"|\binsufficient\b|\bno\s+(?:\w+\s+)?(?:information|mention|evidence|details?|data)\b",
    re.IGNORECASE,
)


def declines_to_answer(answer: str) -> bool:
    return bool(_ABSENCE.search(answer))


def _strip_citations(text: str) -> str:
    """Remove [file] citations without leaving broken sentences behind."""
    cite = r"\[[^\[\]]*\](?:\s*(?:,|and)\s*\[[^\[\]]*\])*"
    text = re.sub(rf",?\s*\(?\bas\s+\w+\s+(?:in|by)\s+{cite}\)?", "", text)
    # Where the citation is part of the grammar, keep a stand-in
    text = re.sub(rf"\b(in|from|by|of|to|that|while)\s+(?:the\s+)?{cite}", r"\1 the document", text, flags=re.I)
    text = re.sub(rf"(^|[.!?]\s+){cite}(?=\s+[a-z])", r"\1The document", text, flags=re.MULTILINE)
    return re.sub(cite, "", text)


def split_claims(answer: str) -> list[str]:
    """Split an answer into checkable sentences, without citations or "not found" remarks."""
    claims = []
    for line in _strip_citations(answer).splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", line)
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"])", line):
            sentence = re.sub(r"\s+([.,;:])", r"\1", " ".join(sentence.split()))
            if len(sentence.split()) >= 4 and not sentence.endswith(":"):
                claims.append(sentence)
    return [c for c in claims if not _ABSENCE.search(c)]


# ---------------------------------------------------------------------------
# Faithfulness: a dedicated fact-checking model verifies each claim
# ---------------------------------------------------------------------------

class ClaimJudge:
    """Asks an Ollama fact-checking model whether the passages support a claim."""

    def __init__(self, cfg: dict):
        from langchain_ollama import ChatOllama

        self.model = cfg.get("evaluation", {}).get("judge_model", "bespoke-minicheck")
        self._llm = ChatOllama(
            model=self.model,
            base_url=cfg.get("llm", {}).get("base_url", "http://localhost:11434"),
            temperature=0.0,
            num_predict=5,
            num_ctx=8192,
        )

    def supports(self, evidence: str, claim: str) -> bool:
        reply = self._llm.invoke(f"Document: {evidence}\nClaim: {claim}").content
        verdict = reply.strip().lower()
        if not verdict.startswith(("yes", "no")):
            raise ValueError(f"Unexpected judge reply: {reply!r}")
        return verdict.startswith("yes")


class Evaluator:
    """Compare agentic and baseline RAG across retrieval, correctness, faithfulness, latency."""

    def __init__(self, cfg: dict | None = None, judge: ClaimJudge | None = None):
        self.judge = judge or ClaimJudge(cfg or load_config())

    def _faithfulness(
        self, answer: str, docs: list[Document]
    ) -> tuple[float | None, list[str] | None]:
        """Return the fraction of supported claims and the unsupported ones."""
        claims = split_claims(answer)
        if not claims:
            return None, []
        evidence = "\n\n".join(d.page_content for d in docs)
        try:
            unsupported = [c for c in claims if not self.judge.supports(evidence, c)]
        except Exception as e:
            logger.warning(
                "Faithfulness not scored: %s. Is the judge installed? Run: ollama pull %s",
                e, self.judge.model,
            )
            return None, None
        return 1 - len(unsupported) / len(claims), unsupported

    def evaluate_single(
        self,
        result: dict[str, Any],
        relevant_sources: list[str] | None = None,
        expected_facts: list[list[str]] | None = None,
        unanswerable: bool = False,
    ) -> dict[str, Any]:
        docs: list[Document] = result["retrieved_docs"]
        answer = result["answer"]
        retrieved = [d.metadata.get("source", "") for d in docs]
        score, unsupported = self._faithfulness(answer, docs)

        metrics: dict[str, Any] = {
            "pipeline": result["pipeline"],
            "latency_s": result["latency_s"],
            "n_retrieved": len(docs),
            "citation_accuracy": citation_accuracy(answer, retrieved),
            "faithfulness": score,
            "unsupported_claims": unsupported,
        }
        if relevant_sources:
            metrics["precision"] = precision(retrieved, relevant_sources)
            metrics["recall"] = recall(retrieved, relevant_sources)
            metrics["mrr"] = mrr(retrieved, relevant_sources)
        if unanswerable:
            metrics["correctness"] = float(declines_to_answer(answer))
        elif expected_facts:
            passages = " ".join(d.page_content for d in docs)
            metrics["evidence_coverage"] = fact_coverage(passages, expected_facts)
            metrics["correctness"] = fact_coverage(answer, expected_facts)
        return metrics

    def compare(
        self,
        agentic_result: dict[str, Any],
        baseline_result: dict[str, Any],
        **labels: Any,
    ) -> dict[str, Any]:
        """Score both results; ``labels`` are the optional ones of ``evaluate_single``."""
        agentic = self.evaluate_single(agentic_result, **labels)
        baseline = self.evaluate_single(baseline_result, **labels)
        return {
            "question": agentic_result["question"],
            "agentic": agentic,
            "baseline": baseline,
            "delta_latency_s": round(agentic["latency_s"] - baseline["latency_s"], 3),
        }

    @staticmethod
    def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
        """
        Mean of each metric per pipeline, skipping questions where it is undefined.
        Latency uses the median, so one stalled run does not distort it.
        """
        def _average(key: str, pipeline: str) -> float | None:
            vals = [r[pipeline][key] for r in results if r[pipeline].get(key) is not None]
            average = np.median if key == "latency_s" else np.mean
            return round(float(average(vals)), 4) if vals else None

        return {
            "n_samples": len(results),
            **{p: {k: _average(k, p) for k in METRIC_KEYS} for p in ("agentic", "baseline")},
        }
