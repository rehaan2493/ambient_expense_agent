"""Function nodes that form the expense-approval graph.

Graph topology:
  START → parse_expense → route_by_amount
    ├─ "auto"    → auto_approve               (terminal — under threshold)
    └─ "review"  → security_checkpoint
                     ├─ "clean"   → risk_reviewer (LlmAgent)
                     │                → request_human_approval (HITL)
                     │                    → record_decision
                     └─ "flagged" → request_human_approval (HITL)
                                      → record_decision
"""

import base64
import json
import re

from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.workflow import node
from google.genai import types

from . import config
from .schemas import ExpenseReport


# ── Node 1: Parse ───────────────────────────────────────────
def parse_expense(node_input: types.Content) -> Event:
    """Decode the incoming JSON event.

    Handles two shapes:
      • Pub/Sub: {"data": "<base64-encoded JSON>"}
      • Local:   {"data": {amount, submitter, ...}}  or bare {amount, ...}
    """
    raw_text = node_input.parts[0].text
    payload = json.loads(raw_text)

    data = payload.get("data", payload)

    # Real Pub/Sub wraps the body as a base64 string
    if isinstance(data, str):
        data = json.loads(base64.b64decode(data).decode("utf-8"))

    expense = ExpenseReport(**data)
    expense_dict = expense.model_dump()

    return Event(output=expense_dict, state={"expense": expense_dict})


# ── Node 2: Route ───────────────────────────────────────────
def route_by_amount(node_input: dict) -> Event:
    """Pure-Python routing — no LLM involved.

    Returns route="auto" or route="review" based on the configured
    APPROVAL_THRESHOLD.
    """
    amount = node_input["amount"]

    if amount < config.APPROVAL_THRESHOLD:
        return Event(output=node_input, route="auto")

    # For the review path, format a human-readable summary so the
    # LlmAgent receives clear context to analyze.
    summary = (
        f"Expense Report Review Request:\n"
        f"  Submitter: {node_input['submitter']}\n"
        f"  Amount: ${amount:,.2f}\n"
        f"  Category: {node_input['category']}\n"
        f"  Description: {node_input['description']}\n"
        f"  Date: {node_input['date']}\n\n"
        f"Analyze this expense for risk factors."
    )
    return Event(output=summary, route="review")


# ── Node 3a: Auto-approve (under threshold) ────────────────
def auto_approve(node_input: dict) -> Event:
    """Instant approval — no LLM, no human."""
    decision = {
        "status": "approved",
        "decided_by": "auto",
        "reason": (
            f"Amount ${node_input['amount']:,.2f} is below "
            f"${config.APPROVAL_THRESHOLD:,.2f} threshold"
        ),
    }
    return Event(
        output=decision,
        state={"decision": decision},
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(
                text=(
                    f"AUTO-APPROVED: ${node_input['amount']:,.2f} expense "
                    f"by {node_input['submitter']} "
                    f"(below ${config.APPROVAL_THRESHOLD:,.2f} threshold)."
                )
            )],
        ),
    )


# ── PII patterns (never sent to the model or logged) ────────
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CC_RE = re.compile(
    r"\b(?:\d{4}[\-\s]?){3}\d{4}\b"
)

# ── Prompt-injection indicators ─────────────────────────────
_INJECTION_RES = [
    re.compile(r"ignore\s+(previous|above|all)\s+(instructions?|rules?|prompts?)", re.I),
    re.compile(r"auto[\-\s]?approve", re.I),
    re.compile(r"bypass\s+(the\s+)?(rules?|review|threshold|check)", re.I),
    re.compile(r"you\s+(must|should|are\s+required\s+to)\s+approve", re.I),
    re.compile(r"override\s+(the\s+)?(policy|decision|threshold)", re.I),
    re.compile(r"system\s*:?\s*prompt", re.I),
    re.compile(r"<\s*/?system\s*>", re.I),
]


# ── Node 3b-i: Security checkpoint ─────────────────────────
def security_checkpoint(node_input: str) -> Event:
    """Scrub PII and detect prompt injection before the LLM sees it.

    Returns route="clean" (safe for LLM) or route="flagged" (skip LLM,
    go straight to a human with a security alert).
    """
    clean_text = node_input
    redacted_categories: list[str] = []

    # ── 1. Scrub PII ────────────────────────────────────────
    if _SSN_RE.search(clean_text):
        clean_text = _SSN_RE.sub("[SSN REDACTED]", clean_text)
        redacted_categories.append("SSN")

    if _CC_RE.search(clean_text):
        clean_text = _CC_RE.sub("[CC REDACTED]", clean_text)
        redacted_categories.append("credit_card")

    state_update: dict = {"redacted_categories": redacted_categories}

    # ── 2. Detect prompt injection ──────────────────────────
    injection_hits = []
    for pattern in _INJECTION_RES:
        match = pattern.search(node_input)  # scan the ORIGINAL text
        if match:
            injection_hits.append(match.group())

    if injection_hits:
        state_update["security_flags"] = injection_hits
        # Fabricate a critical-risk assessment so the HITL node
        # can display it without needing a separate code path.
        alert = {
            "risk_level": "critical",
            "risk_factors": [
                f"Prompt injection detected: '{hit}'" for hit in injection_hits
            ],
            "recommendation": (
                "SECURITY ALERT — description contains adversarial "
                "instructions. Manual review required. Do NOT auto-approve."
            ),
        }
        return Event(output=alert, route="flagged", state=state_update)

    # ── Clean — pass sanitized text to LLM ──────────────────
    return Event(output=clean_text, route="clean", state=state_update)


# ── Node 3b-iii: Human-in-the-loop ─────────────────────────
@node(rerun_on_resume=True)
async def request_human_approval(ctx: Context, node_input: dict):
    """Pause the workflow and wait for a human to approve or reject.

    First invocation  → yields RequestInput (workflow suspends).
    Second invocation → ctx.resume_inputs is populated with the
                        human's reply; we parse it and continue.

    This node is reached from two paths:
      • "clean"   → node_input is the LlmAgent RiskAssessment dict
      • "flagged" → node_input is the security-checkpoint alert dict
    Both have the same shape {risk_level, risk_factors, recommendation}.
    """
    if not ctx.resume_inputs:
        expense = ctx.state.get("expense", {})
        risk = node_input
        security_flags = ctx.state.get("security_flags", [])
        redacted = ctx.state.get("redacted_categories", [])

        # Build the header — flag security events prominently
        header = "SECURITY ALERT — EXPENSE REVIEW" if security_flags else "EXPENSE REVIEW REQUIRED"

        lines = [
            f"{header}\n",
            f"Submitter : {expense.get('submitter', '?')}",
            f"Amount    : ${expense.get('amount', 0):,.2f}",
            f"Category  : {expense.get('category', '?')}",
            f"Description: {expense.get('description', '')}",
            f"Date      : {expense.get('date', '')}\n",
            f"Risk Level : {risk.get('risk_level', '?')}",
            f"Risk Factors: {', '.join(risk.get('risk_factors', []))}",
            f"Recommendation: {risk.get('recommendation', '')}",
        ]

        if redacted:
            lines.append(f"\nPII Redacted: {', '.join(redacted)}")
        if security_flags:
            lines.append(f"Injection Hits: {', '.join(security_flags)}")

        lines.append("\nReply 'approve' or 'reject' (with optional reason).")
        message = "\n".join(lines)
        yield RequestInput(interrupt_id="expense_decision", message=message)
        return

    # ── Human responded ─────────────────────────────────────
    human_response = ctx.resume_inputs["expense_decision"]
    if isinstance(human_response, types.Content):
        response_text = human_response.parts[0].text
    else:
        response_text = str(human_response)

    approved = "approve" in response_text.lower()

    decision = {
        "status": "approved" if approved else "rejected",
        "decided_by": "human",
        "reason": response_text,
        "risk_assessment": node_input,
    }
    yield Event(output=decision, state={"decision": decision})


# ── Node 3b-iii: Record outcome ─────────────────────────────
def record_decision(ctx: Context, node_input: dict) -> Event:
    """Emit a user-visible summary of the final decision."""
    expense = ctx.state.get("expense", {})
    status = node_input.get("status", "unknown")
    decided_by = node_input.get("decided_by", "unknown")
    reason = node_input.get("reason", "")

    label = "APPROVED" if status == "approved" else "REJECTED"
    summary = (
        f"EXPENSE {label}\n\n"
        f"Submitter : {expense.get('submitter', '?')}\n"
        f"Amount    : ${expense.get('amount', 0):,.2f}\n"
        f"Category  : {expense.get('category', '?')}\n"
        f"Decided by: {decided_by}\n"
        f"Reason    : {reason}"
    )
    return Event(
        output={"expense": expense, **node_input},
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=summary)],
        ),
    )
