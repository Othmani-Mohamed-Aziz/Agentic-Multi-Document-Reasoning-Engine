# Project Context

> Living state file. Updated with every change to the project state (see `CLAUDE.md`).

**Last updated:** 2026-12-26

## What this is
Multi-document QA on LangGraph, RAG and open-weight LLMs. It splits a question into
sub-questions, retrieves evidence across documents, answers with cited sources, and is
compared with a single-pass baseline RAG. See `README.md` for architecture and usage.

## Status
Working end to end with Ollama: `mistral` answers, `bespoke-minicheck` judges.

| Check | State |
|---|---|
| Unit tests (29, no LLM needed) and lint | Pass |
| `scripts/evaluate.py` on papers (20 questions) and sample documents (8) | Runs; output in `results/` |
| Streamlit UI, "Compare Both" | Tested with a real question |
| API `/compare` | Tested with a real question |
| PDF loading | Tested on 3 text-based papers, 60 pages |
| Docker, notebook, DOCX loading, HyDE, OpenAI/Anthropic | **Not tested** |
| `scripts/quickstart.py` | Not rerun since the search and judge changes |

## Latest evaluation
| | Agentic | Baseline |
|---|---:|---:|
| Papers: evidence coverage | 0.97 | 0.86 |
| Papers: correctness | 0.87 | 0.80 |
| Papers: faithfulness | 0.91 | 0.86 |
| Papers: median latency (s) | 32.6 | 10.0 |
| Samples: correctness | 1.00 | 0.96 |

With the old search, correctness on the papers was 0.68 and 0.64, so the search fix
mattered more than the agent loop. The agent's lead is not conclusive: 3 wins and 17 ties
in 20 questions, at about 3x the latency. The README lists the caveats.

## Decisions
- Both pipelines share one search, answer prompt and model, so the comparison isolates
  decomposition and iterative retrieval.
- Search pools the top 15 from embeddings and from BM25, then a cross-encoder chooses.
  Averaging the two rankings (RRF) was measured and was worse. On 12 questions not used
  for tuning, the right passage reached the top 3 for 10 (was 3) and the top 6 for 12 (was 4).
- The file name is indexed with each passage but not stored in its text.
- The agent always searches the original question as well as the sub-questions. Without
  that it only tied with the baseline, because Mistral's rewrites can lose the point.
- When evidence falls short the agent must propose *new* queries, otherwise it answers.
- Faithfulness is judged claim by claim by a separate model: 29/31 on hand-labelled claims,
  against 27/31 for Mistral, which accepted 4 of 15 false claims.
- Correctness uses known facts and no model. Every expected fact was checked to be in its document.
- Judging runs after all answers, because swapping models on the GPU distorts latency.
- Quickstart and evaluation use their own Chroma collections, never the user's index.

## Known issues
- Neither pipeline finds Llama 2 for "Which language models do HyDE and Self-RAG rely on?".
  The paper says "generator base LM", which matches neither search.
- `correctness` can credit an answer that adds a wrong statement to a right one.
- Mistral 7B misreads evidence it was given (it names BM25 instead of FAISS as RAG's index library).
- Search and reranking models are English; other languages would search poorly.
- Keyword search holds all passages in memory. Fine for thousands, not for millions.
- The judge is licensed CC BY-NC 4.0: no commercial use.
- The API has no authentication, allows any CORS origin and can index any local
  directory. Keep it on a trusted machine.
- Indexes created before 2026-12-26 use the old chunking. Rebuild them with
  `python main.py ingest <path> --reset`.

## Next steps
1. Try a stronger answer model, now that search is no longer the main limit.
2. Evaluate on a larger multi-hop set (e.g. a HotpotQA subset) to settle agent vs baseline.
3. Reduce agent latency, for example by skipping decomposition for simple questions.
4. Test Docker, the notebook and DOCX loading; measure HyDE.

## Run
```bash
ollama serve            # if not already running
ollama pull mistral             # first time only
ollama pull bespoke-minicheck   # first time only, for evaluation
python scripts/quickstart.py
```
