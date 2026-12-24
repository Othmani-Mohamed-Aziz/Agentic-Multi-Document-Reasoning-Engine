# Agentic Multi-Document Reasoning Engine

A multi-document question-answering system built on **LangGraph**, **RAG**, and **open-weight LLMs**.

The system decomposes complex questions into sub-queries, retrieves evidence across documents iteratively, and synthesizes answers with citations — all orchestrated by a LangGraph stateful agent. It is benchmarked against a standard single-pass RAG baseline across retrieval quality, faithfulness, and latency.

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
                        │     check_sufficiency         │  LLM judges: is evidence
                        │  (LangGraph node)             │  enough to answer?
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
- **Iterative retrieval** — loops back if evidence is insufficient (configurable max iterations)
- **Source citations** — every answer includes `[document_name]` inline citations
- **Pluggable LLMs** — Ollama (local), OpenAI, Anthropic via `config.yaml`
- **Persistent vector store** — ChromaDB with HuggingFace `all-MiniLM-L6-v2` embeddings
- **Evaluation suite** — Precision@k, Recall@k, MRR, context recall, faithfulness (LLM-as-judge)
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
  min_evidence_docs: 3  # docs before attempting answer
```

---

## Evaluation

Run a batch comparison on a set of questions:

```python
from src.agents import run_agent
from src.rag import BaselineRAG
from src.evaluation import Evaluator

rag = BaselineRAG()
evaluator = Evaluator()

questions = [
    "What is the relationship between CO2 levels and temperature?",
    "How has the cost of solar energy changed over time?",
]

results = evaluator.batch_compare(
    questions=questions,
    agent_runner=run_agent,
    baseline_runner=rag.query,
)

summary = Evaluator.aggregate(results)
print(summary)
```

### Metrics

| Metric | Description |
|--------|-------------|
| `precision@k` | Fraction of retrieved docs that are relevant |
| `recall@k` | Fraction of relevant docs that were retrieved |
| `mrr` | Mean Reciprocal Rank of first relevant doc |
| `context_recall_proxy` | Fraction of retrieved passages referenced in answer |
| `faithfulness` | LLM-as-judge: how grounded the answer is in context (0–1) |
| `latency_s` | End-to-end wall clock time |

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
│   │   └── baseline.py     # Single-pass RAG
│   ├── evaluation/
│   │   └── metrics.py      # Retrieval + faithfulness metrics
│   └── utils/
│       └── config.py       # YAML config loader
├── app/
│   ├── api.py              # FastAPI REST server
│   └── ui.py               # Streamlit demo UI
├── data/
│   └── sample_docs/        # Sample documents (3 included)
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

State is accumulated across iterations — retrieved documents are deduplicated by content hash on each loop.

---

## License

MIT
