from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from langchain_core.documents import Document

from src.utils.config import load_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Retrieval metrics (ground-truth optional)
# ---------------------------------------------------------------------------

def precision_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    top_k = retrieved[:k]
    hits = sum(1 for r in top_k if r in relevant)
    return hits / k if k else 0.0


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for r in top_k if r in relevant)
    return hits / len(relevant)


def mrr(retrieved: list[str], relevant: list[str]) -> float:
    for i, r in enumerate(retrieved, 1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def context_recall(retrieved_docs: list[Document], answer: str) -> float:
    """Fraction of retrieved passages whose content appears in the answer (proxy)."""
    if not retrieved_docs:
        return 0.0
    hits = sum(
        1 for d in retrieved_docs
        if any(phrase in answer for phrase in d.page_content.split(". ")[:3])
    )
    return hits / len(retrieved_docs)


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

Return ONLY a JSON object: {{"score": <float 0-1>, "reason": "<one sentence>"}}
"""


def _llm_faithfulness(answer: str, docs: list[Document], cfg: dict) -> dict:
    llm_cfg = cfg.get("llm", {})
    provider = llm_cfg.get("provider", "ollama")
    model = llm_cfg.get("model", "mistral")

    context = "\n\n".join(d.page_content for d in docs[:5])
    prompt = _FAITHFULNESS_PROMPT.format(context=context, answer=answer)

    try:
        import json
        if provider == "ollama":
            from langchain_ollama import ChatOllama
            llm = ChatOllama(
                model=model,
                base_url=llm_cfg.get("base_url", "http://localhost:11434"),
                temperature=0.0,
            )
        elif provider == "openai":
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model=model, temperature=0.0)
        else:
            from langchain_anthropic import ChatAnthropic
            llm = ChatAnthropic(model=model, temperature=0.0)

        raw = llm.invoke(prompt).content
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"Faithfulness LLM call failed: {e}")
        return {"score": None, "reason": "evaluation failed"}


# ---------------------------------------------------------------------------
# Main Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """Compare agentic and baseline RAG across retrieval, faithfulness, latency."""

    def __init__(self, cfg: dict | None = None):
        self._cfg = cfg or load_config()

    def evaluate_single(
        self,
        result: dict[str, Any],
        ground_truth_sources: list[str] | None = None,
    ) -> dict[str, Any]:
        docs: list[Document] = result.get("retrieved_docs", [])
        retrieved_sources = [d.metadata.get("source", "") for d in docs]
        answer = result.get("answer", "")
        k = len(docs)

        metrics: dict[str, Any] = {
            "pipeline": result.get("pipeline"),
            "latency_s": result.get("latency_s"),
            "n_retrieved": len(docs),
        }

        if ground_truth_sources:
            metrics["precision@k"] = precision_at_k(retrieved_sources, ground_truth_sources, k)
            metrics["recall@k"] = recall_at_k(retrieved_sources, ground_truth_sources, k)
            metrics["mrr"] = mrr(retrieved_sources, ground_truth_sources)

        metrics["context_recall_proxy"] = context_recall(docs, answer)
        metrics["faithfulness"] = _llm_faithfulness(answer, docs, self._cfg)

        return metrics

    def compare(
        self,
        agentic_result: dict[str, Any],
        baseline_result: dict[str, Any],
        ground_truth_sources: list[str] | None = None,
    ) -> dict[str, Any]:
        agentic_m = self.evaluate_single(agentic_result, ground_truth_sources)
        baseline_m = self.evaluate_single(baseline_result, ground_truth_sources)

        return {
            "question": agentic_result.get("question"),
            "agentic": agentic_m,
            "baseline": baseline_m,
            "delta_latency_s": round(
                (agentic_m.get("latency_s") or 0) - (baseline_m.get("latency_s") or 0), 3
            ),
        }

    def batch_compare(
        self,
        questions: list[str],
        agent_runner,
        baseline_runner,
        ground_truths: list[list[str]] | None = None,
    ) -> list[dict[str, Any]]:
        results = []
        for i, q in enumerate(questions):
            logger.info(f"Evaluating [{i+1}/{len(questions)}]: {q[:60]}")
            gt = ground_truths[i] if ground_truths else None
            a_res = agent_runner(q)
            b_res = baseline_runner(q)
            results.append(self.compare(a_res, b_res, gt))
        return results

    @staticmethod
    def aggregate(batch_results: list[dict[str, Any]]) -> dict[str, Any]:
        def _mean(key: str, pipeline: str) -> float | None:
            vals = [
                r[pipeline].get(key)
                for r in batch_results
                if r[pipeline].get(key) is not None
            ]
            return round(float(np.mean(vals)), 4) if vals else None

        keys = ["latency_s", "precision@k", "recall@k", "mrr", "context_recall_proxy"]
        return {
            "n_samples": len(batch_results),
            "agentic": {k: _mean(k, "agentic") for k in keys},
            "baseline": {k: _mean(k, "baseline") for k in keys},
        }
