# ── Expense Approval Configuration ──────────────────────────
# All tunables live here so the graph nodes stay pure logic.

APPROVAL_THRESHOLD: float = 100.0
"""Expenses below this amount are auto-approved (no LLM, no human)."""

MODEL_NAME: str = "gemini-3.1-flash-lite"
"""Model used by the risk-reviewer LLM node."""
