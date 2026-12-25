#!/usr/bin/env python3
"""
Quickstart: index sample docs and run a demo comparison in one shot.
Run after `pip install -r requirements.txt` and `ollama pull mistral`.

    python scripts/quickstart.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

console = Console()

DEMO_QUESTIONS = [
    "How do climate change trends and AI research relate to each other?",
    "What has caused solar energy costs to drop so dramatically?",
]


def main():
    console.print(Panel.fit(
        "[bold cyan]Agentic Multi-Document Reasoning Engine[/bold cyan]\n"
        "[dim]Quickstart demo[/dim]",
        border_style="cyan",
    ))

    # 1. Load config & store
    from src.utils.config import load_config
    from src.rag import ingest_documents, VectorStore, BaselineRAG
    from src.agents import run_agent
    from src.evaluation import Evaluator

    cfg = load_config()
    store = VectorStore(cfg)

    # 2. Ingest sample docs
    console.print("\n[bold]Step 1:[/bold] Indexing sample documents...")
    sample_dir = Path(__file__).resolve().parents[1] / "data" / "sample_docs"
    n = ingest_documents(sample_dir, store=store, reset=True, cfg=cfg)
    console.print(f"  [green]OK[/green] Indexed {n} chunks from {sample_dir.name}/")

    baseline = BaselineRAG(store=store, cfg=cfg)
    evaluator = Evaluator(cfg=cfg)

    for question in DEMO_QUESTIONS:
        console.print(f"\n[bold]Question:[/bold] {question}\n")

        # Agentic
        console.print("[cyan]Running agentic pipeline...[/cyan]")
        a = run_agent(question, store=store, cfg=cfg)
        console.print(f"  Sub-questions: {a['sub_questions']}")
        console.print(f"  Iterations: {a['iterations']} | Docs: {len(a['retrieved_docs'])} | Latency: {a['latency_s']}s")
        console.print(Panel(Markdown(a["answer"]), title="[green]Agentic Answer[/green]", border_style="green"))

        # Baseline
        console.print("[yellow]Running baseline pipeline...[/yellow]")
        b = baseline.query(question)
        console.print(f"  Docs: {len(b['retrieved_docs'])} | Latency: {b['latency_s']}s")
        console.print(Panel(Markdown(b["answer"]), title="[yellow]Baseline Answer[/yellow]", border_style="yellow"))

        # Compare
        metrics = evaluator.compare(a, b)
        console.print(
            f"\n  [bold]Metrics[/bold]  "
            f"Latency delta: {metrics['delta_latency_s']:+.2f}s  |  "
            f"Agentic ctx recall: {metrics['agentic'].get('context_recall_proxy', 0):.2f}  |  "
            f"Baseline ctx recall: {metrics['baseline'].get('context_recall_proxy', 0):.2f}"
        )

    console.print("\n[bold green]Quickstart complete![/bold green]")
    console.print("  Run [cyan]python main.py ui[/cyan] to open the Streamlit interface.")
    console.print("  Run [cyan]python scripts/evaluate.py[/cyan] for a full batch evaluation.\n")


if __name__ == "__main__":
    main()
