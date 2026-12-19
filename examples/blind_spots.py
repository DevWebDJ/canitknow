"""No labelled cases yet? Start with ONE real payload.
CanItKnow changes one field at a time and tells you which changes the agent never sees.

Run:  python examples/blind_spots.py
"""
from canitknow import blind_spots

payload = {
    "text": "50 issues",
    "is_error": False,
    "took_ms": 212,
    "paging": {"is_last_page": False, "next_cursor": "abc123"},
}


def to_agent_input(result):
    return result["text"]


print(blind_spots(payload, to_agent_input))
