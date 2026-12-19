"""A stand-in for a model API, for the tests. It runs on this machine and calls no model.

It answers in five formats (Anthropic Messages, OpenAI Chat Completions, OpenAI
Responses, Gemini, Bedrock Converse). Whatever it is asked, it requests the tool
calls of SCRIPT, one round after the other, then says "Done.".
"""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT = [
    [("server_time", {}), ("find_orders", {"customer": "ada"}), ("find_orders", {"customer": "nobody"})],
    [("find_orders", {"customer": "grace"}), ("get_invoice", {"invoice_id": "INV-7"}),
     ("get_invoice", {"invoice_id": "INV-8"}), ("get_invoice", {"invoice_id": "INV-0"})],
    [("read_log", {"service": "payments"}), ("read_log", {"service": "emails"}), ("sales_chart", {"month": "March"})],
]


def _declared(body, wanted):
    """The name under which the client offers the tool (frameworks add prefixes)."""
    offered = []
    for tool in list(body.get("tools") or []) + list((body.get("toolConfig") or {}).get("tools") or []):
        offered.append(tool.get("name") or (tool.get("function") or {}).get("name")
                       or (tool.get("toolSpec") or {}).get("name") or "")
        for declared in tool.get("functionDeclarations") or tool.get("function_declarations") or []:   # Gemini
            offered.append(declared.get("name") or "")
    for name in offered:
        if name == wanted or name.endswith(wanted):
            return name
    return wanted


def _round(body):
    """How many rounds of tool calls the conversation already holds."""
    # A client that leaves the history with the server (Anthropic message threads, OpenAI
    # `previous_response_id`) sends only the newest results: their ids say which round they answer.
    answered = [int(n) for n in re.findall(r'"(?:tool_use_id|call_id|tool_call_id|toolUseId)": "call_(\d+)_', json.dumps(body))]
    if answered:
        return max(answered) + 1
    done = 0
    for message in body.get("messages") or []:
        content = message.get("content")
        if message.get("role") == "assistant" and (message.get("tool_calls") or (
                isinstance(content, list) and any(isinstance(b, dict) and (b.get("type") == "tool_use" or "toolUse" in b)
                                                  for b in content))):
            done += 1
    for content in body.get("contents") or []:                                   # Gemini
        parts = content.get("parts") if isinstance(content, dict) else None
        if any(isinstance(p, dict) and ("functionCall" in p or "function_call" in p) for p in parts or []):
            done += 1
    items = body.get("input") if isinstance(body.get("input"), list) else []
    calls = sum(1 for item in items if isinstance(item, dict) and item.get("type") == "function_call")
    spent = 0
    while calls > 0 and done + spent < len(SCRIPT):
        calls -= len(SCRIPT[done + spent])
        spent += 1
    return done + spent


class Handler(BaseHTTPRequestHandler):
    seen = []                           # the bodies of the requests received, for the tests

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        Handler.seen.append(body)
        n = _round(body)
        calls = [(f"call_{n}_{i}", _declared(body, name), args) for i, (name, args) in
                 enumerate(SCRIPT[n] if n < len(SCRIPT) else [])]
        usage = {"input_tokens": 1, "output_tokens": 1}
        path = self.path.split("?")[0]
        if path.endswith("/messages"):
            content = [{"type": "tool_use", "id": i, "name": name, "input": args} for i, name, args in calls]
            reply = {"id": "msg_1", "type": "message", "role": "assistant", "model": body.get("model", "fake"),
                     "content": content or [{"type": "text", "text": "Done."}],
                     "stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None, "usage": usage}
        elif "generateContent" in path:                                     # Gemini
            parts = [{"functionCall": {"name": name, "args": args}} for _, name, args in calls]
            reply = {"candidates": [{"content": {"role": "model", "parts": parts or [{"text": "Done."}]},
                                     "finishReason": "STOP", "index": 0}],
                     "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
                     "modelVersion": "fake"}
        elif path.endswith("/converse"):                                    # Bedrock Converse
            content = [{"toolUse": {"toolUseId": i, "name": name, "input": args}} for i, name, args in calls]
            reply = {"output": {"message": {"role": "assistant", "content": content or [{"text": "Done."}]}},
                     "stopReason": "tool_use" if calls else "end_turn",
                     "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}
        elif path.endswith("/chat/completions"):
            message = {"role": "assistant", "content": None if calls else "Done."}
            if calls:
                message["tool_calls"] = [{"id": i, "type": "function",
                                          "function": {"name": name, "arguments": json.dumps(args)}}
                                         for i, name, args in calls]
            reply = {"id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": body.get("model", "fake"),
                     "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}],
                     "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        else:
            output = [{"type": "function_call", "id": "fc_" + i, "call_id": i, "name": name,
                       "arguments": json.dumps(args), "status": "completed"} for i, name, args in calls]
            output = output or [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                                 "content": [{"type": "output_text", "text": "Done.", "annotations": []}]}]
            reply = {"id": "resp_1", "object": "response", "created_at": 0, "status": "completed",
                     "model": body.get("model", "fake"), "output": output, "parallel_tool_calls": True,
                     "tool_choice": "auto", "tools": [], "usage": {"input_tokens": 1, "output_tokens": 1,
                                                                    "total_tokens": 2}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start(port=0):
    """Start the stand-in on a free port. Returns (server, base URL)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


if __name__ == "__main__":              # python fake_model.py 4150   (for agents in other languages)
    import sys
    import time
    _, where = start(int(sys.argv[1]) if len(sys.argv) > 1 else 4150)
    print("stand-in model on", where, flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
