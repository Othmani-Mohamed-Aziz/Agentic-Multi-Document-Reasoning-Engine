# Project Context: Agentic Multi-Document Reasoning Engine

> Living state file. Update this every time the project state changes (new commits, fixes, blockers, next steps).

**Last updated:** 2026-12-25

## Overview
Multi-document QA system built on LangGraph, RAG and open-weight LLMs. Breaks questions into sub-questions, retrieves evidence across documents, and answers with source citations. Compared against a single-pass baseline RAG on retrieval quality, faithfulness, and latency.

- Repo: https://github.com/Othmani-Mohamed-Aziz/Agentic-Multi-Document-Reasoning-Engine
- Branch: `master`
- Local path: `C:\Users\othma\Agentic Multi-Document Reasoning Engine`

## Architecture
LangGraph agent: `decompose_query -> retrieve_evidence -> check_sufficiency -> (loop to retrieve | synthesize_answer) -> END`

| Component | File |
|---|---|
| Agent state | `src/agents/state.py` |
| Graph nodes | `src/agents/nodes.py` |
| Graph assembly / `run_agent()` | `src/agents/graph.py` |
| Vector store (Chroma + HF embeddings) | `src/rag/store.py` |
| Ingestion (load + chunk) | `src/rag/ingestion.py` |
| Baseline RAG | `src/rag/baseline.py` |
| HyDE retrieval | `src/rag/hyde.py` |
| Cross-encoder reranker | `src/rag/reranker.py` |
| Metrics + LLM-judge faithfulness | `src/evaluation/metrics.py` |
| FastAPI | `app/api.py` |
| Streamlit UI | `app/ui.py` |
| CLI | `main.py` |
| Scripts | `scripts/quickstart.py`, `scripts/evaluate.py` |
| Config | `config.yaml` |

## Stack
- LLM: Ollama `mistral` (default); OpenAI / Anthropic supported via `config.yaml`
- Embeddings: `all-MiniLM-L6-v2` (sentence-transformers / `langchain-huggingface`)
- Vector DB: ChromaDB via `langchain-chroma`
- Python 3.13 on the dev machine (CI matrix targets 3.11 / 3.12)

## Commit History
| Commit | Summary |
|---|---|
| `d0c93b4` | Initial commit: core agent, RAG, evaluation, API, UI, CLI |
| `4d28e4b` | first-comit |
| `70f7f47` | CI, Docker, evaluate script, demo notebook, packaging |
| `1701e31` | HyDE retrieval, cross-encoder reranking, quickstart script |

## Current Status
- [x] All source code written and pushed
- [x] Dependencies installed (`pip install -r requirements.txt`)
- [x] Import fixes: `langchain_text_splitters`, `langchain_chroma`, `langchain_huggingface`
- [x] Document indexing verified (17 chunks from 3 sample docs)
- [x] Windows console encoding fix (quickstart uses ASCII `OK`)
- [ ] Ollama server running + `mistral` model pulled (in progress)
- [ ] End-to-end `scripts/quickstart.py` run succeeds
- [ ] Batch evaluation run (`scripts/evaluate.py`)
- [ ] Unit tests pass (`pytest tests/`)
- [ ] Update `langchain.Chroma` / `HuggingFaceEmbeddings` usage elsewhere if any remain

## Known Issues
- `ollama serve` is not auto-started; it must be running before any LLM call. Error seen: `WinError 10061` on `localhost:11434`.
- HF Hub is unauthenticated (rate-limited). Set `HF_TOKEN` to speed up model downloads.
- Windows lacks symlink support for HF cache; harmless warning, slower disk use.
- `pyproject.toml` uses `setuptools.backends.legacy:build` which may not be valid; verify before relying on `pip install -e .`.

## Next Steps
1. Wait for `ollama pull mistral` to finish, then run `python scripts/quickstart.py`.
2. Fix any runtime errors found in the agent path.
3. Run `pytest tests/ -v` and fix failures.
4. Run `python scripts/evaluate.py --n 3` to validate the evaluation path.
5. Commit and push fixes.

## Blockers
- None code-side. Runtime depends on Ollama being up and `mistral` being pulled.

## How to Run
```powershell
ollama serve            # if not already running
ollama pull mistral     # first time only
python scripts/quickstart.py
```
