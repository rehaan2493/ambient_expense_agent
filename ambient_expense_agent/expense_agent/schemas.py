"""Pydantic schemas shared across nodes and the LLM output_schema."""

from pydantic import BaseModel


class ExpenseReport(BaseModel):
    """Incoming expense payload — must match the JSON event contract."""
    amount: float
    submitter: str
    category: str
    description: str
    date: str


class RiskAssessment(BaseModel):
    """Structured output the LLM risk-reviewer must produce."""
    risk_level: str          # low | medium | high
    risk_factors: list[str]
    recommendation: str
