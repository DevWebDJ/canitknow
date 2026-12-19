"""The smallest possible check. Run:  python examples/quickstart.py"""
from canitknow import check

# 1. A few situations, and the right decision for each.
cases = [
    {"name": "search worked, found nothing",
     "situation": {"text": "not found", "is_error": False},
     "decision": "say that nothing matched"},
    {"name": "search crashed",
     "situation": {"text": "not found", "is_error": True},
     "decision": "say the search failed"},
]


# 2. The function that builds what your agent sees. In your project, import your real one.
def to_agent_input(result):
    return {"text": result["text"]}          # the bug: is_error is left behind


# 3. Ask.
print(check(cases, to_agent_input))


# 4. Fix the function and ask again.
def to_agent_input(result):                  # noqa: F811
    return {"text": result["text"], "is_error": result["is_error"]}


print()
print(check(cases, to_agent_input))
