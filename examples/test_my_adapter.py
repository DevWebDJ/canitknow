"""Use it in your test suite. Run:  pytest examples/test_my_adapter.py

The first test passes. The second one is marked as an expected failure: it shows
what you see when somebody removes the flag from the adapter.
"""
import pytest

from canitknow import assert_can_know

CASES = [
    {"name": "search worked, found nothing",
     "situation": {"text": "not found", "is_error": False},
     "decision": "say that nothing matched"},
    {"name": "search crashed",
     "situation": {"text": "not found", "is_error": True},
     "decision": "say the search failed"},
]


def good_adapter(result):
    return {"text": result["text"], "is_error": result["is_error"]}


def broken_adapter(result):
    return {"text": result["text"]}


def test_agent_can_tell_a_failure_from_an_empty_result():
    assert_can_know(CASES, good_adapter)


@pytest.mark.xfail(strict=True, reason="demonstrates the failure message")
def test_broken_adapter_is_caught():
    assert_can_know(CASES, broken_adapter)
