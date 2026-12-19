"""Several steps between your data and the agent? Pass them all.
The report names the step that lost each field.

Run:  python examples/pipeline.py
"""
from canitknow import check

INVOICE = {"invoice": "INV-42", "days_overdue": 14}

cases = [
    {"name": "not paid",
     "situation": {**INVOICE, "balance_due": 12000, "dispute_open": False},
     "decision": "send a reminder"},
    {"name": "already paid",
     "situation": {**INVOICE, "balance_due": 0, "dispute_open": False},
     "decision": "do nothing"},
    {"name": "customer disputes it",
     "situation": {**INVOICE, "balance_due": 12000, "dispute_open": True},
     "decision": "hand over to a human"},
]


def merge_tools(record):
    """Joins the ERP and the support desk. Forgets the dispute."""
    return {k: v for k, v in record.items() if k != "dispute_open"}


def summarize(record):
    """Shortens the result to save tokens. Forgets the balance."""
    return {"invoice": record["invoice"], "days_overdue": record["days_overdue"]}


print(check(cases, [merge_tools, summarize]))
