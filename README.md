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
- **Persistent vector store** — ChromaDB with HuggingFace `all-MiniLM-L6-v2` embeddings
- **Evaluation suite** — precision, recall, MRR, citation accuracy, faithfulness (LLM-as-judge), latency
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
ollama pull mistral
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
  top_k: 6

agent:
  max_iterations: 3     # max retrieve-check loops
  top_k_per_query: 3    # passages per sub-question
  rerank: false         # cross-encoder reranking
  hyde: false           # Hypothetical Document Embeddings
```

---

## Evaluation

```bash
python scripts/evaluate.py --output results/evaluation.json
```

This indexes the sample documents into a separate collection and runs both pipelines on
the labelled questions in `data/eval_questions.json`. Both use the same model and answer
prompt, so differences come from decomposition and iterative retrieval.

| Metric | Description |
|--------|-------------|
| `latency_s` | End-to-end wall clock time |
| `n_retrieved` | Passages given to the LLM |
| `precision` | Fraction of retrieved passages that come from a relevant document |
| `recall` | Fraction of relevant documents with at least one retrieved passage |
| `mrr` | Reciprocal rank of the first passage from a relevant document |
| `citation_accuracy` | Fraction of cited file names that were actually retrieved |
| `faithfulness` | LLM-as-judge: how grounded the answer is in its passages (0-1) |

### Results

Means over the 8 bundled questions, with `mistral` (7B) on an RTX 4050 Laptop GPU.
Full answers are in [results/evaluation.json](results/evaluation.json).

| Metric | Agentic | Baseline |
|--------|--------:|---------:|
| Latency (s) | 19.3 | **10.6** |
| Passages retrieved | 5.75 | 6.00 |
| Precision | **0.96** | 0.90 |
| Recall | 1.00 | 1.00 |
| MRR | 1.00 | 1.00 |
| Citation accuracy | 1.00 | 1.00 |
| Faithfulness | **0.94** | 0.85 |

The agent takes about 1.8x as long. Its precision and faithfulness are slightly higher,
but this run is too small to show a real advantage:

- Three short documents (17 chunks) are easy to search, so both pipelines reach full recall.
- The faithfulness gap comes from 2 of the 8 questions; the other 6 are ties.
- The judge is the same 7B model that writes the answers, and some of its reasons mark
  answers down for missing information rather than for unsupported claims.
- `citation_accuracy` checks that a cited file was retrieved, not that it supports the claim.

A meaningful comparison needs a larger corpus, more multi-hop questions and a stronger judge.

---

## Project Structure

```
├── src/
│   ├── agents/
│   │   ├── state.py        # AgentState TypedDict
│   │   ├── nodes.py        # LangGraph node functions
│   │   └── graph.py        # Graph assembly & run_agent()
│   ├── rag/
│   │   ├── store.py        # ChromaDB vector store wrapper
│   │   ├── ingestion.py    # Document loading & chunking
│   │   ├── prompts.py      # Answer prompt shared by both pipelines
│   │   ├── hyde.py         # Optional HyDE retrieval
│   │   ├── reranker.py     # Optional cross-encoder reranking
│   │   └── baseline.py     # Single-pass RAG
│   ├── evaluation/
│   │   └── metrics.py      # Retrieval + faithfulness metrics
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
