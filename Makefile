.PHONY: install ingest query ui serve test lint clean docker-up docker-down

# ── Setup ────────────────────────────────────────────────────────────────────
install:
	pip install -r requirements.txt

# ── Document ingestion ────────────────────────────────────────────────────────
ingest:
	python main.py ingest data/sample_docs

ingest-reset:
	python main.py ingest data/sample_docs --reset

# ── Query ────────────────────────────────────────────────────────────────────
query:
	@read -p "Question: " q; python main.py query "$$q"

compare:
	@read -p "Question: " q; python main.py compare "$$q"

# ── Run servers ───────────────────────────────────────────────────────────────
serve:
	python main.py serve --reload

ui:
	python main.py ui

# ── Evaluate ─────────────────────────────────────────────────────────────────
evaluate:
	python scripts/evaluate.py

# ── Tests & lint ──────────────────────────────────────────────────────────────
test:
	python -m pytest tests/ -v

test-cov:
	python -m pytest tests/ -v --cov=src --cov-report=html
	@echo "Coverage report: htmlcov/index.html"

lint:
	ruff check src/ app/ tests/ scripts/ main.py --select E,F,W --ignore E501

# ── Docker ───────────────────────────────────────────────────────────────────
docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

# ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache htmlcov .coverage
