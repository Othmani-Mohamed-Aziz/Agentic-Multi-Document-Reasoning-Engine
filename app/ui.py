"""Streamlit UI for the Agentic Multi-Document Reasoning Engine."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.agents import run_agent
from src.evaluation import Evaluator
from src.rag import BaselineRAG, VectorStore, ingest_documents
from src.utils.config import load_config

st.set_page_config(
    page_title="Agentic Multi-Doc Reasoning",
    page_icon="🔍",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------
@st.cache_resource
def get_resources():
    cfg = load_config()
    store = VectorStore(cfg)
    baseline = BaselineRAG(store=store, cfg=cfg)
    evaluator = Evaluator(cfg)
    return cfg, store, baseline, evaluator


cfg, store, baseline_rag, evaluator = get_resources()

# ---------------------------------------------------------------------------
# Sidebar – Document ingestion
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📁 Document Ingestion")
    st.markdown("Upload documents or provide a directory path.")

    uploaded = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "md", "docx"],
        accept_multiple_files=True,
    )
    if uploaded and st.button("Index uploaded documents"):
        with tempfile.TemporaryDirectory() as tmpdir:
            for f in uploaded:
                (Path(tmpdir) / f.name).write_bytes(f.read())
            with st.spinner("Indexing..."):
                n = ingest_documents(tmpdir, store=store, cfg=cfg)
        st.success(f"Indexed {n} chunks from {len(uploaded)} file(s).")

    st.divider()
    dir_path = st.text_input("Or index a local directory path:")
    reset = st.checkbox("Reset index before ingestion")
    if dir_path and st.button("Index directory"):
        with st.spinner("Indexing..."):
            try:
                n = ingest_documents(dir_path, store=store, reset=reset, cfg=cfg)
                st.success(f"Indexed {n} chunks.")
            except Exception as e:
                st.error(str(e))

    st.divider()
    st.markdown("**Config**")
    st.json({k: v for k, v in cfg.get("llm", {}).items() if k != "base_url"})

# ---------------------------------------------------------------------------
# Main – Query
# ---------------------------------------------------------------------------
st.title("🔍 Agentic Multi-Document Reasoning Engine")
st.markdown(
    "Ask complex questions across your document collection. "
    "The agentic pipeline decomposes questions, retrieves evidence iteratively, "
    "and synthesizes answers with citations."
)

question = st.text_area("Enter your question:", height=80)
mode = st.radio(
    "Pipeline",
    ["Agentic RAG", "Baseline RAG", "Compare Both"],
    horizontal=True,
)

if st.button("Submit", type="primary") and question.strip():
    if mode == "Agentic RAG":
        with st.spinner("Thinking (agentic)..."):
            result = run_agent(question, store=store, cfg=cfg)
        st.subheader("Answer")
        st.write(result["answer"])
        with st.expander("Sub-questions decomposed"):
            for q in result.get("sub_questions", []):
                st.markdown(f"- {q}")
        with st.expander(f"Sources ({len(result['sources'])})"):
            for s in result["sources"]:
                st.markdown(f"- `{s}`")
        st.caption(
            f"Pipeline: `{result['pipeline']}` | "
            f"Iterations: {result.get('iterations', 1)} | "
            f"Latency: {result['latency_s']}s | "
            f"Docs retrieved: {len(result['retrieved_docs'])}"
        )

    elif mode == "Baseline RAG":
        with st.spinner("Thinking (baseline)..."):
            result = baseline_rag.query(question)
        st.subheader("Answer")
        st.write(result["answer"])
        with st.expander(f"Sources ({len(result['sources'])})"):
            for s in result["sources"]:
                st.markdown(f"- `{s}`")
        st.caption(f"Pipeline: `{result['pipeline']}` | Latency: {result['latency_s']}s")

    else:  # Compare Both
        col1, col2 = st.columns(2)
        with st.spinner("Running both pipelines..."):
            a_result = run_agent(question, store=store, cfg=cfg)
            b_result = baseline_rag.query(question)

        with col1:
            st.subheader("🤖 Agentic RAG")
            st.write(a_result["answer"])
            with st.expander("Sub-questions"):
                for q in a_result.get("sub_questions", []):
                    st.markdown(f"- {q}")
            st.caption(f"Latency: {a_result['latency_s']}s | Docs: {len(a_result['retrieved_docs'])}")

        with col2:
            st.subheader("📄 Baseline RAG")
            st.write(b_result["answer"])
            st.caption(f"Latency: {b_result['latency_s']}s | Docs: {len(b_result['retrieved_docs'])}")

        st.divider()
        st.subheader("Evaluation Metrics")
        with st.spinner("Evaluating..."):
            metrics = evaluator.compare(a_result, b_result)

        st.caption(f"Agentic latency vs baseline: {metrics['delta_latency_s']:+.1f}s")
        st.table({
            label: {
                key: "N/A" if metrics[name][key] is None else f"{metrics[name][key]:.2f}"
                for key in ("latency_s", "n_retrieved", "citation_accuracy", "faithfulness")
            }
            for label, name in (("Agentic", "agentic"), ("Baseline", "baseline"))
        })
        for label, name in (("Agentic", "agentic"), ("Baseline", "baseline")):
            for claim in metrics[name]["unsupported_claims"] or []:
                st.warning(f"{label}, not supported by its passages: {claim}")
