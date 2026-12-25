from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
from langchain_core.documents import Document

from src.rag.prompts import format_evidence
from src.utils.config import load_config
from src.utils.llm import build_llm, parse_json_object

logger = logging.getLogger(__name__)

METRIC_KEYS = [
    "latency_s",
    "n_retrieved",
    "precision",
    "recall",
    "mrr",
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


# ---------------------------------------------------------------------------
# Faithfulness (LLM-as-judge)
# ---------------------------------------------------------------------------

_FAITHFULNESS_PROMPT = """\
You are evaluating whether an answer is faithful to the provided context.
Score from 0 to 1 where:
  1.0 = every claim in the answer is directly supported by the context
  0.5 = most claims supported, minor unsupported statements
  0.0 = answer contains significant claims not in the context

Context:
{context}

Answer:
{answer}

Return ONLY a JSON object: {{"score": <number from 0 to 1>, "reason": "<one sentence>"}}
"""


class Evaluator:
    """Compare agentic and baseline RAG across retrieval, faithfulness, latency."""

    def __init__(self, cfg: dict | None = None):
        self._judge = build_llm(cfg or load_config(), json_mode=True, max_tokens=256)

    def _faithfulness(self, answer: str, docs: list[Document]) -> tuple[float | None, str]:
        """Score the answer against every passage the pipeline actually saw."""
        prompt = _FAITHFULNESS_PROMPT.format(context=format_evidence(docs), answer=answer)
        try:
            verdict = parse_json_object(self._judge.invoke(prompt).content)
            score = float(verdict["score"])
        except (KeyError, TypeError, ValueError) as e:
            logger.warning("Faithfulness output unusable: %s", e)
            return None, "judge output unusable"
        if not 0.0 <= score <= 1.0:
            logger.warning("Faithfulness score out of range: %s", score)
            return None, "judge score out of range"
        return score, str(verdict.get("reason", ""))

    def evaluate_single(
        self,
        result: dict[str, Any],
        relevant_sources: list[str] | None = None,
    ) -> dict[str, Any]:
        docs: list[Document] = result["retrieved_docs"]
        retrieved = [d.metadata.get("source", "") for d in docs]
        score, reason = self._faithfulness(result["answer"], docs)

        metrics: dict[str, Any] = {
            "pipeline": result["pipeline"],
            "latency_s": result["latency_s"],
            "n_retrieved": len(docs),
            "citation_accuracy": citation_accuracy(result["answer"], retrieved),
            "faithfulness": score,
            "faithfulness_reason": reason,
        }
        if relevant_sources:
            metrics["precision"] = precision(retrieved, relevant_sources)
            metrics["recall"] = recall(retrieved, relevant_sources)
            metrics["mrr"] = mrr(retrieved, relevant_sources)
        return metrics

    def compare(
        self,
        agentic_result: dict[str, Any],
        baseline_result: dict[str, Any],
        relevant_sources: list[str] | None = None,
    ) -> dict[str, Any]:
        agentic = self.evaluate_single(agentic_result, relevant_sources)
        baseline = self.evaluate_single(baseline_result, relevant_sources)
        return {
            "question": agentic_result["question"],
            "agentic": agentic,
            "baseline": baseline,
            "delta_latency_s": round(agentic["latency_s"] - baseline["latency_s"], 3),
        }

    @staticmethod
    def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
        """Mean of each metric per pipeline, skipping questions where it is undefined."""
        def _mean(key: str, pipeline: str) -> float | None:
            vals = [r[pipeline][key] for r in results if r[pipeline].get(key) is not None]
            return round(float(np.mean(vals)), 4) if vals else None

        return {
            "n_samples": len(results),
            **{p: {k: _mean(k, p) for k in METRIC_KEYS} for p in ("agentic", "baseline")},
        }
