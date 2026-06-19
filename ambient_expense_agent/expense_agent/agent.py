"""Expense-approval agent — ADK 2.0 Workflow graph.

Graph:
  START → parse_expense → route_by_amount
    ├── "auto"   → auto_approve
    └── "review" → security_checkpoint
                     ├─ "clean"   → risk_reviewer (LlmAgent)
                     │                → request_human_approval (HITL)
                     │                    → record_decision
                     └─ "flagged" → request_human_approval (HITL)
                                      → record_decision
"""

from google.adk.agents import LlmAgent
from google.adk.workflow import Workflow

from . import config
from .schemas import RiskAssessment
from .nodes import (
    parse_expense,
    route_by_amount,
    auto_approve,
    security_checkpoint,
    request_human_approval,
    record_decision,
)


# ── The only LLM node in the graph ─────────────────────────
risk_reviewer = LlmAgent(
    name="risk_reviewer",
    model=config.MODEL_NAME,
    instruction=(
        "You are an expense auditing specialist. Analyze the submitted "
        "expense report for risk factors such as:\n"
        "- Unusually high amounts for the category\n"
        "- Vague or missing descriptions\n"
        "- Weekend or holiday submissions\n"
        "- Categories prone to fraud (entertainment, travel)\n\n"
        "Provide a structured risk assessment with risk_level "
        "(low, medium, or high), a list of specific risk_factors, "
        "and a recommendation."
    ),
    output_schema=RiskAssessment,
    output_key="risk_assessment",
)


# ── Wire the graph ──────────────────────────────────────────
root_agent = Workflow(
    name="expense_approval",
    description=(
        "Ambient expense approval workflow. Auto-approves small expenses, "
        "routes large ones through LLM risk review and human approval."
    ),
    edges=[
        ("START", parse_expense),
        (parse_expense, route_by_amount),
        (route_by_amount, {
            "auto": auto_approve,
            "review": security_checkpoint
        }),
        (security_checkpoint, {
            "clean": risk_reviewer,
            "flagged": request_human_approval
        }),
        (risk_reviewer, request_human_approval),
        (request_human_approval, record_decision),
    ],
)
