"""A stand-in for a model API, for the tests. It runs on this machine and calls no model.

It answers in three formats (Anthropic Messages, OpenAI Chat Completions, OpenAI
Responses). Whatever it is asked, it requests the tool calls of SCRIPT, one round
after the other, then says "Done.".

A copy of fake_model.py with one addition: at default settings Pydantic AI's AnthropicModel
asks for the model's full output size (max_tokens 128000), which the Anthropic SDK only
sends as a stream, so an Anthropic Messages request with "stream": true is answered as
server-sent events (the same reply, cut into the events of the streaming format).
"""
import json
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
    for tool in body.get("tools") or []:
        name = tool.get("name") or (tool.get("function") or {}).get("name") or ""
        if name == wanted or name.endswith(wanted):
            return name
    return wanted


def _round(body):
    """How many rounds of tool calls the conversation already holds."""
    done = 0
    for message in body.get("messages") or []:
        content = message.get("content")
        if message.get("role") == "assistant" and (message.get("tool_calls") or (
                isinstance(content, list) and any(isinstance(b, dict) and b.get("type") == "tool_use" for b in content))):
            done += 1
    items = body.get("input") if isinstance(body.get("input"), list) else []
    calls = sum(1 for item in items if isinstance(item, dict) and item.get("type") == "function_call")
    spent = 0
    while calls > 0 and done + spent < len(SCRIPT):
        calls -= len(SCRIPT[done + spent])
        spent += 1
    return done + spent


def _anthropic_events(reply):
    """The Anthropic Messages reply as the events of a stream."""
    events = [{"type": "message_start", "message": {**reply, "content": [], "stop_reason": None}}]
    for index, block in enumerate(reply["content"]):
        if block["type"] == "tool_use":
            start = {**block, "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        else:
            start, delta = {"type": "text", "text": ""}, {"type": "text_delta", "text": block["text"]}
        events += [{"type": "content_block_start", "index": index, "content_block": start},
                   {"type": "content_block_delta", "index": index, "delta": delta},
                   {"type": "content_block_stop", "index": index}]
    events += [{"type": "message_delta", "delta": {"stop_reason": reply["stop_reason"], "stop_sequence": None},
                "usage": {"output_tokens": 1}}, {"type": "message_stop"}]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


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
        if self.path.endswith("/messages"):
            content = [{"type": "tool_use", "id": i, "name": name, "input": args} for i, name, args in calls]
            reply = {"id": "msg_1", "type": "message", "role": "assistant", "model": body.get("model", "fake"),
                     "content": content or [{"type": "text", "text": "Done."}],
                     "stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None, "usage": usage}
        elif self.path.endswith("/chat/completions"):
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
        streamed = bool(body.get("stream")) and self.path.endswith("/messages")
        data = _anthropic_events(reply) if streamed else json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream" if streamed else "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def start():
    """Start the stand-in on a free port. Returns (server, base URL)."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"
