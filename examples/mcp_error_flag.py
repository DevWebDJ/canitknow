"""An MCP tool result carries an `isError` flag next to its text content.
A common shortcut is to hand the model the text only. This shows what that costs,
and that keeping the flag fixes it.

The dicts below have the shape of an MCP `CallToolResult`. No MCP library is needed.

Run:  python examples/mcp_error_flag.py
"""
from canitknow import check


def tool_result(is_error):
    return {"content": [{"type": "text", "text": "not found"}], "isError": is_error}


cases = [
    {"name": "tool worked, found nothing", "situation": tool_result(False),
     "decision": "tell the user nothing matched"},
    {"name": "tool failed", "situation": tool_result(True),
     "decision": "tell the user the lookup failed"},
]


def text_only(result):
    return "\n".join(block["text"] for block in result["content"] if block["type"] == "text")


def text_and_flag(result):
    prefix = "TOOL ERROR: " if result["isError"] else ""
    return prefix + text_only(result)


print("Text only")
print("---------")
print(check(cases, text_only))
print()
print("Text and error flag")
print("-------------------")
print(check(cases, text_and_flag))
