#!/usr/bin/env python3
"""
CLI entrypoint for the Agentic Multi-Document Reasoning Engine.

Usage:
    python main.py ingest <path>          # index documents
    python main.py query "<question>"     # agentic query
    python main.py baseline "<question>"  # baseline RAG query
    python main.py compare "<question>"   # compare both pipelines
    python main.py serve                  # start FastAPI server
    python main.py ui                     # start Streamlit UI
"""
from __future__ import annotations

import sys
import json
import logging
import argparse

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def cmd_ingest(args):
    from src.rag import ingest_documents
    n = ingest_documents(args.path, reset=args.reset)
    print(f"Indexed {n} chunks from '{args.path}'")


def cmd_query(args):
    from src.agents import run_agent
    result = run_agent(args.question)
    _print_result(result)


def cmd_baseline(args):
    from src.rag import BaselineRAG
    rag = BaselineRAG()
    result = rag.query(args.question)
    _print_result(result)


def cmd_compare(args):
    from src.agents import run_agent
    from src.rag import BaselineRAG
    from src.evaluation import Evaluator

    print("Running agentic pipeline...")
    a_result = run_agent(args.question)
    print("Running baseline pipeline...")
    b_result = BaselineRAG().query(args.question)

    print("\n" + "="*60)
    print("AGENTIC RAG")
    print("="*60)
    _print_result(a_result)

    print("\n" + "="*60)
    print("BASELINE RAG")
    print("="*60)
    _print_result(b_result)

    print("\n" + "="*60)
    print("EVALUATION")
    print("="*60)
    metrics = Evaluator().compare(a_result, b_result)
    print(json.dumps(metrics, indent=2, default=str))


def cmd_serve(args):
    import uvicorn
    uvicorn.run("app.api:app", host="0.0.0.0", port=args.port, reload=args.reload)


def cmd_ui(args):
    import subprocess
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app/ui.py"])


def _print_result(result: dict):
    print(f"\nQuestion: {result['question']}")
    if result.get("sub_questions"):
        print(f"Sub-questions: {result['sub_questions']}")
    print(f"\nAnswer:\n{result['answer']}")
    print(f"\nSources: {result['sources']}")
    print(f"Latency: {result['latency_s']}s | Pipeline: {result['pipeline']}")


def main():
    parser = argparse.ArgumentParser(description="Agentic Multi-Document Reasoning Engine")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index documents into vector store")
    p_ingest.add_argument("path", help="File or directory to index")
    p_ingest.add_argument("--reset", action="store_true", help="Reset index first")
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = sub.add_parser("query", help="Run agentic RAG query")
    p_query.add_argument("question")
    p_query.set_defaults(func=cmd_query)

    p_base = sub.add_parser("baseline", help="Run baseline RAG query")
    p_base.add_argument("question")
    p_base.set_defaults(func=cmd_baseline)

    p_cmp = sub.add_parser("compare", help="Compare agentic vs baseline")
    p_cmp.add_argument("question")
    p_cmp.set_defaults(func=cmd_compare)

    p_serve = sub.add_parser("serve", help="Start FastAPI server")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    p_ui = sub.add_parser("ui", help="Start Streamlit UI")
    p_ui.set_defaults(func=cmd_ui)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
