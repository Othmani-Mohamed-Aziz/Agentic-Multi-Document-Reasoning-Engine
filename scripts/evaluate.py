#!/usr/bin/env python3
"""
Batch evaluation script: runs both pipelines on a question set
and prints a comparison table.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --questions questions.txt --output results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.console import Console
from rich.table import Table
from rich import box

from src.agents import run_agent
from src.rag import BaselineRAG
from src.evaluation import Evaluator
from src.utils.config import load_config

console = Console()

DEFAULT_QUESTIONS = [
    "What is the relationship between CO2 concentrations and global temperature rise?",
    "How has the cost of solar and wind energy changed over the past decade?",
    "What are the main techniques used to align large language models with human preferences?",
    "How does Arctic warming compare to the global average, and what causes this?",
    "What frameworks are commonly used to build agentic AI systems?",
    "What is Retrieval-Augmented Generation and how does it reduce hallucinations?",
    "How much has global sea level risen since 1900, and what is the current rate?",
    "What policy measures have been introduced to accelerate the renewable energy transition?",
]


def load_questions(path: str | None) -> list[str]:
    if path:
        return [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]
    return DEFAULT_QUESTIONS


def run_evaluation(questions: list[str], cfg: dict) -> list[dict]:
    baseline = BaselineRAG(cfg=cfg)
    evaluator = Evaluator(cfg=cfg)
    results = []

    with console.status("[bold green]Running evaluation...") as status:
        for i, q in enumerate(questions, 1):
            status.update(f"[bold green]Question {i}/{len(questions)}: {q[:55]}...")
            a_res = run_agent(q, cfg=cfg)
            b_res = baseline.query(q)
            comparison = evaluator.compare(a_res, b_res)
            results.append(comparison)

    return results


def print_table(results: list[dict], summary: dict):
    # Per-question table
    table = Table(title="Per-Question Results", box=box.ROUNDED, show_lines=True)
    table.add_column("#", style="dim", width=3)
    table.add_column("Question", max_width=40)
    table.add_column("Agentic\nLatency", justify="right")
    table.add_column("Baseline\nLatency", justify="right")
    table.add_column("Agent\nCtx Recall", justify="right")
    table.add_column("Base\nCtx Recall", justify="right")
    table.add_column("Agent\nFaithfulness", justify="right")
    table.add_column("Base\nFaithfulness", justify="right")

    for i, r in enumerate(results, 1):
        a = r["agentic"]
        b = r["baseline"]

        def _fmt_faith(m):
            s = m.get("faithfulness", {}).get("score")
            return f"{s:.2f}" if s is not None else "N/A"

        def _lat(m):
            v = m.get("latency_s")
            return f"{v:.2f}s" if v else "N/A"

        def _cr(m):
            v = m.get("context_recall_proxy")
            return f"{v:.2f}" if v is not None else "N/A"

        q_short = r["question"][:38] + "…" if len(r["question"]) > 38 else r["question"]
        table.add_row(
            str(i), q_short,
            _lat(a), _lat(b),
            _cr(a), _cr(b),
            _fmt_faith(a), _fmt_faith(b),
        )

    console.print(table)

    # Summary table
    stab = Table(title="Aggregate Summary", box=box.SIMPLE_HEAVY)
    stab.add_column("Metric", style="bold")
    stab.add_column("Agentic RAG", justify="right", style="green")
    stab.add_column("Baseline RAG", justify="right", style="yellow")

    keys = [
        ("latency_s", "Avg Latency (s)"),
        ("context_recall_proxy", "Avg Context Recall"),
    ]
    for key, label in keys:
        av = summary["agentic"].get(key)
        bv = summary["baseline"].get(key)
        stab.add_row(
            label,
            f"{av:.3f}" if av is not None else "N/A",
            f"{bv:.3f}" if bv is not None else "N/A",
        )

    console.print(stab)


def main():
    parser = argparse.ArgumentParser(description="Batch evaluation: agentic vs baseline RAG")
    parser.add_argument("--questions", help="Path to newline-separated questions file")
    parser.add_argument("--output", help="Save full results to JSON file")
    parser.add_argument("--n", type=int, default=None, help="Limit to first N questions")
    args = parser.parse_args()

    cfg = load_config()
    questions = load_questions(args.questions)
    if args.n:
        questions = questions[: args.n]

    console.print(f"\n[bold]Evaluating {len(questions)} questions[/bold] on both pipelines...\n")

    results = run_evaluation(questions, cfg)
    summary = Evaluator.aggregate(results)

    print_table(results, summary)

    if args.output:
        Path(args.output).write_text(
            json.dumps({"results": results, "summary": summary}, indent=2, default=str)
        )
        console.print(f"\n[dim]Full results saved to {args.output}[/dim]")


if __name__ == "__main__":
    main()
