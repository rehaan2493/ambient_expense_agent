.PHONY: install playground run-test lint clean

# ── Install dependencies ────────────────────────────────────
install:
	uv sync

# ── Launch Ambient Server (Pub/Sub Webhook + UI) ────────────
playground:
	uv run python -m app.fast_api_app

# ── Quick smoke test (auto-approve path) ────────────────────
run-test-auto:
	uv run adk run expense_agent "{ \"data\": { \"amount\": 42.50, \"submitter\": \"alice@company.com\", \"category\": \"office_supplies\", \"description\": \"Printer paper\", \"date\": \"2026-06-19\" } }"

# ── Quick smoke test (review path) ──────────────────────────
run-test-review:
	uv run adk run expense_agent "{ \"data\": { \"amount\": 150.0, \"submitter\": \"alice@company.com\", \"category\": \"software\", \"description\": \"IDE License\", \"date\": \"2026-06-06\" } }"

# ── Lint ────────────────────────────────────────────────────
lint:
	uv run ruff check .

# ── Clean build artifacts ──────────────────────────────────
clean:
	if exist .venv rmdir /s /q .venv
	if exist __pycache__ rmdir /s /q __pycache__

# ── Evaluations ─────────────────────────────────────────────
generate-traces:
	uv run python tests/eval/generate_traces.py

grade:
	uv run python tests/eval/run_grade.py
