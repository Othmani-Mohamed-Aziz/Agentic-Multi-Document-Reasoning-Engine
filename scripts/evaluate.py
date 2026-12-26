#!/usr/bin/env python3
"""
Batch evaluation: index the sample documents into a separate collection, run
both pipelines on a labelled question set and print a comparison.

    python scripts/evaluate.py
    python scripts/evaluate.py --n 3 --output results/evaluation.json

The questions file is a JSON list of objects with a "question" and, optionally:
  relevant_sources  file names that contain the answer
  expected_facts    facts the answer must state, each a list of accepted spellings
  unanswerable      true if the documents do not contain the answer
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from src.agents import run_agent  # noqa: E402
from src.evaluation import Evaluator  # noqa: E402
from src.evaluation.metrics import METRIC_KEYS  # noqa: E402
from src.rag import BaselineRAG, VectorStore, ingest_documents  # noqa: E402
from src.utils.config import load_config  # noqa: E402

console = Console()


def _fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}"


def main():
    parser = argparse.ArgumentParser(description="Batch evaluation: agentic vs baseline RAG")
    parser.add_argument("--questions", default=ROOT / "data" / "eval_questions.json")
    parser.add_argument("--docs", default=ROOT / "data" / "sample_docs")
    parser.add_argument("--config", help="Use another config file, to compare settings")
    parser.add_argument("--output", help="Save answers and metrics to this JSON file")
    parser.add_argument("--n", type=int, help="Limit to first N questions")
    args = parser.parse_args()

    cfg = copy.deepcopy(load_config(args.config))
    # Never touch the user's own index
    cfg["vector_store"]["collection_name"] = "evaluation"
    items = json.loads(Path(args.questions).read_text(encoding="utf-8"))[: args.n]

    store = VectorStore(cfg)
    ingest_documents(args.docs, store=store, reset=True, cfg=cfg)
    baseline = BaselineRAG(store=store, cfg=cfg)
    evaluator = Evaluator(cfg)

    # Fail now rather than after all the answers have been generated
    evaluator.judge.supports("The sky is blue.", "The sky is blue.")
    # Load the models first so the first timed question does not pay for it
    baseline.query("warm-up")

    answers = []
    for i, item in enumerate(items, 1):
        question = item["question"]
        console.print(f"[{i}/{len(items)}] {question}", markup=False)
        a = run_agent(question, store=store, cfg=cfg)
        b = baseline.query(question)
        answers.append((a, b))
        console.print(
            f"    agentic {a['latency_s']:.1f}s ({a['iterations']} iterations), "
            f"baseline {b['latency_s']:.1f}s"
        )

    # Judge afterwards: swapping models on the GPU would distort the latencies
    console.print("Judging answers...")
    results = []
    for item, (a, b) in zip(items, answers):
        row = evaluator.compare(a, b, **{k: v for k, v in item.items() if k != "question"})
        row["agentic"].update(
            answer=a["answer"], sub_questions=a["sub_questions"], iterations=a["iterations"]
        )
        row["baseline"]["answer"] = b["answer"]
        results.append(row)

    summary = Evaluator.aggregate(results)
    table = Table(title=f"Average over {summary['n_samples']} questions")
    table.add_column("Metric")
    table.add_column("Agentic", justify="right")
    table.add_column("Baseline", justify="right")
    for key in METRIC_KEYS:
        table.add_row(key, _fmt(summary["agentic"][key]), _fmt(summary["baseline"][key]))
    console.print(table)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": cfg["llm"]["model"],
            "judge": evaluator.judge.model,
            "summary": summary,
            "results": results,
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        console.print(f"Full results saved to {out}")


if __name__ == "__main__":
    main()
