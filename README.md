# Agentic Multi-Document Reasoning Engine

A multi-document question-answering system built on **LangGraph**, **RAG**, and **open-weight LLMs**.

The system decomposes complex questions into sub-queries, retrieves evidence across documents iteratively, and synthesizes answers with citations — all orchestrated by a LangGraph stateful agent. It can be benchmarked against a standard single-pass RAG baseline across retrieval quality, faithfulness, and latency.

---

## Architecture

```
                        ┌──────────────────────────────┐
                        │       User Question           │
                        └────────────┬─────────────────┘
                                     │
                        ┌────────────▼─────────────────┐
                        │     decompose_query           │  LLM breaks question into
                        │  (LangGraph node)             │  2-4 targeted sub-questions
                        └────────────┬─────────────────┘
                                     │
                        ┌────────────▼─────────────────┐
                        │     retrieve_evidence         │  Similarity search per
                        │  (LangGraph node)             │  sub-question → deduplicated
                        └────────────┬─────────────────┘  passages
                                     │
                        ┌────────────▼─────────────────┐
                        │     check_sufficiency         │  LLM judges the evidence and
                        │  (LangGraph node)             │  proposes follow-up queries
                        └──────┬─────────────┬─────────┘
                     sufficient│             │insufficient (up to max_iterations)
                        ┌──────▼──────────┐  │
                        │ synthesize_answer│◄─┘
                        │ (LangGraph node) │  Grounded answer with [source] citations
                        └─────────────────┘
```

**Baseline RAG** (single-pass): embed question → retrieve top-k → generate answer (no decomposition, no iteration).

---

## Features

- **Query decomposition** — LLM breaks complex multi-hop questions into focused sub-questions
- **Iterative retrieval** — when evidence falls short, the LLM proposes new queries and the agent retrieves again (configurable max iterations)
- **Source citations** — answers cite `[document_name]` inline, and citation accuracy is measured
- **Pluggable LLMs** — Ollama (local), OpenAI, Anthropic via `config.yaml`
- **Hybrid search** — embedding search (ChromaDB, `all-MiniLM-L6-v2`) and BM25 keyword search nominate passages, and a cross-encoder picks the best; used by both pipelines
- **Evaluation suite** — precision, recall, MRR, evidence coverage, correctness against known facts, citation accuracy, claim-level faithfulness, latency
- **REST API** — FastAPI with `/ingest`, `/query`, `/compare` endpoints
- **Streamlit UI** — side-by-side comparison with metrics dashboard

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up an LLM

**Option A — Ollama (recommended, fully local):**
```bash
# Install Ollama from https://ollama.com
ollama pull mistral             # answers questions
ollama pull bespoke-minicheck   # checks answers, only needed for evaluation
```

**Option B — OpenAI / Anthropic:**
```bash
cp .env.example .env
# Edit .env and add your API key
# Edit config.yaml: set llm.provider to openai or anthropic
```

### 3. Index documents

```bash
# Index the included sample documents
python main.py ingest data/sample_docs

# Or index your own PDFs / TXT / DOCX
python main.py ingest /path/to/your/documents
```

### 4. Ask a question

```bash
# Agentic pipeline (recommended)
python main.py query "How do climate change and renewable energy deployment interact?"

# Baseline RAG
python main.py baseline "What is RAG?"

# Compare both pipelines on the same question
python main.py compare "What are the latest trends in AI and their environmental impact?"
```

### 5. Launch the web UI

```bash
python main.py ui
# Open http://localhost:8501
```

### 6. Launch the REST API

```bash
python main.py serve
# Open http://localhost:8000/docs for Swagger UI
```

---

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/ingest` | POST | Index a local directory |
| `/ingest/file` | POST | Upload and index a file |
| `/query` | POST | Query with agentic, baseline, or both |
| `/compare` | POST | Side-by-side comparison with metrics |

**Example:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What causes Arctic amplification?", "pipeline": "agentic"}'
```

---

## Configuration

Edit `config.yaml` to adjust:

```yaml
llm:
  provider: ollama      # ollama | openai | anthropic
  model: mistral        # any model name supported by provider
  temperature: 0.0

embeddings:
  model: all-MiniLM-L6-v2

retrieval:
  hybrid: true          # add keyword search to embedding search
  candidates: 15        # passages each search nominates
  rerank: true          # cross-encoder picks the best candidates
  top_k: 6              # passages for the baseline

agent:
  max_iterations: 3     # max retrieve-check loops
  top_k_per_query: 3    # passages per sub-question
  hyde: false           # Hypothetical Document Embeddings
```

---

## Evaluation

```bash
python scripts/evaluate.py --output results/evaluation.json
```

This indexes the sample documents into a separate collection and runs both pipelines on
the labelled questions in `data/eval_questions.json`. Both use the same search, model
and answer prompt, so differences come from decomposition and iterative retrieval.

To evaluate your own documents, write a questions file in the same format:

```bash
python scripts/evaluate.py --docs my_docs --questions my_questions.json
```

| Metric | Description |
|--------|-------------|
| `latency_s` | End-to-end wall clock time (median; the other metrics are means) |
| `n_retrieved` | Passages given to the LLM |
| `precision` | Fraction of retrieved passages that come from a relevant document |
| `recall` | Fraction of relevant documents with at least one retrieved passage |
| `mrr` | Reciprocal rank of the first passage from a relevant document |
| `evidence_coverage` | Fraction of expected facts present in the retrieved passages (measures search) |
| `correctness` | Fraction of expected facts stated in the answer; for unanswerable questions, whether it declines |
| `citation_accuracy` | Fraction of cited file names that were actually retrieved |
| `faithfulness` | Fraction of the answer's claims supported by its passages, checked one by one |

### How faithfulness is judged

Each sentence of an answer is checked against the retrieved passages by
[Bespoke-MiniCheck-7B](https://ollama.com/library/bespoke-minicheck), a model trained for
fact-checking and separate from the one writing the answers. On 31 hand-labelled claims
(16 true, 15 false) about the test documents:

| Judge | Correct | False claims caught | Time per claim |
|---|---:|---:|---:|
| Bespoke-MiniCheck-7B (current) | **29/31** | 14/15 | 1.0 s |
| Mistral 7B (previous) | 27/31 | 11/15 | 3.9 s |
| MiniCheck-RoBERTa-Large | 26/31 | 14/15 | 2.4 s |
| nli-deberta-v3-base | 21/31 | 15/15 | 1.0 s |

Sentences saying that information is missing are not counted as claims. The judge model is
licensed CC BY-NC 4.0 (non-commercial); set `evaluation.judge_model` to use another one.

### Results

`mistral` (7B) on an RTX 4050 Laptop GPU. Answers and unsupported claims are in
[results/](results/).

**Three research papers** (RAG, Self-RAG and HyDE; 60 pages, 20 questions). "Old search"
is embedding search alone with 512-character chunks.

| Metric | Agentic | Baseline | Agentic, old search | Baseline, old search |
|---|---:|---:|---:|---:|
| Evidence coverage | **0.97** | 0.86 | 0.72 | 0.57 |
| Correctness | **0.87** | 0.80 | 0.68 | 0.64 |
| Faithfulness | **0.91** | 0.86 | 0.70 | 0.78 |
| Median latency (s) | 32.6 | 10.0 | 22.1 | **7.4** |

**Bundled sample documents** (3 short texts, 8 questions)

| Metric | Agentic | Baseline |
|---|---:|---:|
| Evidence coverage | 1.00 | 1.00 |
| Correctness | **1.00** | 0.96 |
| Faithfulness | **0.97** | 0.93 |
| Median latency (s) | 25.6 | **15.4** |

What this does and does not show:

- **Better search helped both pipelines**, far more than the agent loop did.
- **The agent's lead is small and not conclusive.** On the papers it scored higher on 3 of
  20 questions and tied on 17, at about 3x the latency.
- The agent was changed after seeing the first 12 paper questions. On the 8 written
  afterwards, correctness was 0.90 against 0.85.
- `correctness` looks for expected facts in the answer, so it can credit an answer that
  states the right fact alongside a wrong one. This happened on at least two questions.
- The remaining errors are mostly the 7B model misreading passages it was given: evidence
  coverage is higher than correctness.
- Latency was measured on a laptop in normal use and varies between runs.

The papers are not redistributed here. To reproduce, save
[RAG](https://arxiv.org/abs/2005.11401), [Self-RAG](https://arxiv.org/abs/2310.11511) and
[HyDE](https://arxiv.org/abs/2212.10496) as `rag.pdf`, `self_rag.pdf` and `hyde.pdf`, then:

```bash
python scripts/evaluate.py --docs pdf_test --questions data/eval_questions_papers.json
```

---

## Project Structure

```
├── src/
│   ├── agents/
│   │   ├── state.py        # AgentState TypedDict
│   │   ├── nodes.py        # LangGraph node functions
│   │   └── graph.py        # Graph assembly & run_agent()
│   ├── rag/
│   │   ├── store.py        # Hybrid search over ChromaDB
│   │   ├── ingestion.py    # Document loading & chunking
│   │   ├── prompts.py      # Answer prompt shared by both pipelines
│   │   ├── hyde.py         # Optional HyDE retrieval
│   │   ├── reranker.py     # Cross-encoder reranking
│   │   └── baseline.py     # Single-pass RAG
│   ├── evaluation/
│   │   └── metrics.py      # Retrieval, correctness and faithfulness
│   └── utils/
│       ├── config.py       # YAML config loader
│       └── llm.py          # LLM construction and JSON parsing
├── app/
│   ├── api.py              # FastAPI REST server
│   └── ui.py               # Streamlit demo UI
├── data/
│   ├── sample_docs/        # Sample documents (3 included)
│   └── eval_questions.json # Labelled evaluation questions
├── scripts/                # quickstart.py, evaluate.py
├── results/                # Saved evaluation output
├── tests/                  # pytest test suite
├── main.py                 # CLI entrypoint
├── config.yaml             # Main configuration
└── requirements.txt
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## LangGraph Workflow

The agent is a compiled `StateGraph` with the following nodes and routing:

```
START → decompose_query → retrieve_evidence → check_sufficiency
                                 ↑                    │
                                 └── (insufficient) ──┘
                                                      │
                                              (sufficient)
                                                      ↓
                                           synthesize_answer → END
```

State is accumulated across iterations — retrieved passages are deduplicated by content on each loop.

---

## License

MIT
