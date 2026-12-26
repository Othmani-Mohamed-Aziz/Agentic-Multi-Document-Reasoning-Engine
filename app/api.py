from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.agents import run_agent
from src.evaluation import Evaluator
from src.rag import BaselineRAG, VectorStore, ingest_documents
from src.utils.config import load_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Agentic Multi-Document Reasoning Engine",
    description="Multi-document QA using LangGraph agentic RAG vs. baseline RAG",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_cfg = load_config()
_store = VectorStore(_cfg)
_baseline = BaselineRAG(store=_store, cfg=_cfg)
_evaluator = Evaluator(_cfg)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str
    pipeline: str = "agentic"  # agentic | baseline | both


class CompareRequest(BaseModel):
    question: str
    relevant_sources: list[str] | None = None
    expected_facts: list[list[str]] | None = None


class IngestRequest(BaseModel):
    directory: str
    reset: bool = False


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest):
    try:
        n = ingest_documents(req.directory, store=_store, reset=req.reset, cfg=_cfg)
        return {"status": "ok", "chunks_indexed": n}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ingest/file")
def ingest_file(file: UploadFile = File(...), reset: bool = False):
    # Keep only the final component: the client controls this name
    name = Path(file.filename or "").name
    if not name:
        raise HTTPException(status_code=400, detail="Missing file name")
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / name
        path.write_bytes(file.file.read())
        try:
            n = ingest_documents(path, store=_store, reset=reset, cfg=_cfg)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
    return {"status": "ok", "chunks_indexed": n, "filename": name}


@app.post("/query")
def query(req: QueryRequest) -> dict[str, Any]:
    if req.pipeline == "agentic":
        return run_agent(req.question, store=_store, cfg=_cfg)
    elif req.pipeline == "baseline":
        return _baseline.query(req.question)
    elif req.pipeline == "both":
        agentic = run_agent(req.question, store=_store, cfg=_cfg)
        baseline = _baseline.query(req.question)
        return {"agentic": agentic, "baseline": baseline}
    else:
        raise HTTPException(status_code=400, detail=f"Unknown pipeline: {req.pipeline}")


@app.post("/compare")
def compare(req: CompareRequest) -> dict[str, Any]:
    agentic = run_agent(req.question, store=_store, cfg=_cfg)
    baseline = _baseline.query(req.question)
    comparison = _evaluator.compare(
        agentic,
        baseline,
        relevant_sources=req.relevant_sources,
        expected_facts=req.expected_facts,
    )
    return {
        "agentic_answer": agentic["answer"],
        "baseline_answer": baseline["answer"],
        "metrics": comparison,
    }
