# Project Context

> Living state file. Updated with every change to the project state (see `CLAUDE.md`).

**Last updated:** 2026-12-25

## What this is
Multi-document QA on LangGraph, RAG and open-weight LLMs. It splits a question into
sub-questions, retrieves evidence across documents, answers with cited sources, and is
compared with a single-pass baseline RAG. See `README.md` for architecture and usage.

## Status
Working end to end with Ollama + `mistral`.

| Check | State |
|---|---|
| Unit tests (13, no LLM needed) and lint | Pass locally |
| `scripts/quickstart.py` | Runs end to end |
| `scripts/evaluate.py` (8 questions) | Runs; output in `results/evaluation.json` |
| API: health, file upload, `/query` response format | Smoke-tested with the LLM stubbed |
| Streamlit UI | Loads without errors; queries not tested |
| Package build | Wheel builds |
| Docker, notebook, PDF/DOCX loading, HyDE, reranking, OpenAI/Anthropic | **Not tested** |

## Latest evaluation
| | Agentic | Baseline |
|---|---:|---:|
| Latency (s) | 19.3 | 10.6 |
| Precision | 0.96 | 0.90 |
| Recall | 1.00 | 1.00 |
| Faithfulness | 0.94 | 0.85 |

Too small to show a real advantage; the README lists the caveats.

## Decisions
- Both pipelines share one answer prompt and model (`src/rag/prompts.py`), so the
  comparison isolates decomposition and iterative retrieval.
- When evidence falls short the agent must propose *new* queries; repeating old ones
  would return the same passages, so it answers instead.
- Relevance is labelled per document, not per passage.
- Quickstart and evaluation use their own Chroma collections, never the user's index.

## Known issues
- On simple questions Mistral 7B sometimes asks for more evidence it already has, which
  adds latency (3 iterations on the "agentic frameworks" question).
- The API has no authentication, allows any CORS origin and can index any local
  directory. Keep it on a trusted machine.
- An index created before 2026-12-25 holds full paths and mis-decoded characters.
  Rebuild it with `python main.py ingest <path> --reset`.

## Next steps
1. Evaluate on a larger multi-hop set (e.g. a HotpotQA subset) with a stronger judge.
2. Measure HyDE and reranking against the default agent.
3. Test Docker, the notebook and PDF/DOCX loading.

## Run
```bash
ollama serve            # if not already running
ollama pull mistral     # first time only
python scripts/quickstart.py
```
