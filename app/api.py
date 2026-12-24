from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.agents import run_agent
from src.rag import BaselineRAG, ingest_documents, VectorStore
from src.evaluation import Evaluator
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
    ground_truth_sources: list[str] | None = None


class IngestRequest(BaseModel):
    directory: str
    reset: bool = False


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(req: IngestRequest):
    try:
        n = ingest_documents(req.directory, store=_store, reset=req.reset, cfg=_cfg)
        return {"status": "ok", "chunks_indexed": n}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...), reset: bool = False):
    tmp = Path(f"/tmp/{file.filename}")
    tmp.write_bytes(await file.read())
    try:
        n = ingest_documents(tmp, store=_store, reset=reset, cfg=_cfg)
        return {"status": "ok", "chunks_indexed": n, "filename": file.filename}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        tmp.unlink(missing_ok=True)


@app.post("/query")
async def query(req: QueryRequest) -> dict[str, Any]:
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
async def compare(req: CompareRequest) -> dict[str, Any]:
    agentic = run_agent(req.question, store=_store, cfg=_cfg)
    baseline = _baseline.query(req.question)
    comparison = _evaluator.compare(agentic, baseline, req.ground_truth_sources)
    return {
        "agentic_answer": agentic["answer"],
        "baseline_answer": baseline["answer"],
        "metrics": comparison,
    }
