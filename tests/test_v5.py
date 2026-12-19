"""More model formats, results sent without the name of their tool, `canitknow mcp`, `proxy`, `wrap` and `probe`."""
import base64
import importlib.util
import io
import json
import os
import struct
import subprocess
import sys
import threading
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from canitknow import Recording, find_hidden
from canitknow import auto
from canitknow.auto import _clean, _returned, _sent, tool_results_in
from canitknow.cli import main
from canitknow.mcpserver import Server, text_result
from canitknow.traffic import load_recordings

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.join(HERE, "agents")
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("CANITKNOW_DIR", str(tmp_path / ".canitknow"))
    monkeypatch.setenv("CANITKNOW_PROBES", str(tmp_path / "probes"))
    monkeypatch.delenv("CANITKNOW", raising=False)
    monkeypatch.chdir(tmp_path)
    auto._reset()
    yield
    auto._reset()


def tool(pairs, api, name="tool find_orders"):
    return find_hidden(Recording(name, "", list(pairs), kind="tool", api=api))


def raw(text="", error=False, structured=None, attachments=None):
    out = {"isError": error, "text": text}
    if structured is not None:
        out["structuredContent"] = structured
    if attachments:
        out["attachments"] = attachments
    return out


def what(traffic):
    return [d.what for d in traffic.dropped if not d.minor]


def recorded():
    return {r.name[5:]: find_hidden(r) for r in load_recordings()}


# -------------------------------------------------------- Gemini and Bedrock ----

GEMINI = {"contents": [
    {"role": "user", "parts": [{"text": "Check on the shop."}]},
    {"role": "model", "parts": [{"functionCall": {"name": "find_orders", "args": {"customer": "ada"}}},
                                {"functionCall": {"name": "find_orders", "args": {"customer": "grace"}}}]},
    {"role": "user", "parts": [
        {"functionResponse": {"name": "find_orders", "response": {"result": "Found 2 orders."}}},
        {"functionResponse": {"name": "find_orders", "response": {"error": "No orders found."}}}]}]}


def test_gemini_request_pairs_each_answer_with_the_call_before_it():
    found = tool_results_in(GEMINI)
    assert [(name, args, api) for _, name, args, _, api in found] == [
        ("find_orders", {"customer": "ada"}, "gemini"), ("find_orders", {"customer": "grace"}, "gemini")]
    assert found[0][3] == {"response": {"result": "Found 2 orders."}}
    assert found[0][0] != found[1][0]                       # two ids, though the format gives none


def test_gemini_ids_stay_the_same_when_the_history_is_sent_again():
    longer = {"contents": GEMINI["contents"] + [{"role": "model", "parts": [{"text": "Done."}]}]}
    assert [r[0] for r in tool_results_in(GEMINI)] == [r[0] for r in tool_results_in(longer)]


def test_gemini_snake_case_ids_and_media():
    body = {"contents": [
        {"role": "model", "parts": [{"function_call": {"id": "c1", "name": "sales_chart", "args": {"month": "March"}}}]},
        {"role": "user", "parts": [
            {"function_response": {"id": "c1", "name": "sales_chart", "response": {"output": "A chart."},
                                   "parts": [{"inlineData": {"mimeType": "image/png", "data": "aGVsbG8="}}]}},
            {"inline_data": {"mime_type": "image/png", "data": "aGVsbG8="}}]}]}
    (call_id, name, args, sees, api), = tool_results_in(body)
    assert (call_id, name, args, api) == ("c1", "sales_chart", {"month": "March"}, "gemini")
    assert "parts" in sees and "in_the_same_message" in sees


def test_gemini_error_key_tells_the_model():
    lost = tool([(raw("No orders found."), {"response": {"result": "No orders found."}}),
                 (raw("No orders found.", error=True), {"response": {"result": "No orders found."}})], "gemini")
    assert what(lost) == ["error flag"]
    told = tool([(raw("No orders found."), {"response": {"result": "No orders found."}}),
                 (raw("No orders found.", error=True), {"response": {"error": "No orders found."}})], "gemini")
    assert told.ok and what(told) == []


def test_an_image_written_inside_json_is_not_an_image_the_model_can_look_at():
    """Google's SDK sends the whole MCP result as JSON: the image is there, but only as characters."""
    chart = raw("Sales chart.", attachments=[{"type": "image", "mimeType": "image/png", "size": 92}])
    as_json = {"response": {"result": {"content": [{"type": "text", "text": "Sales chart."},
                                                   {"type": "image", "data": "iVBORw0KGgo=", "mime_type": "image/png"}]}}}
    result = tool([(chart, as_json)], "gemini", "tool sales_chart")
    assert result.ok and [d.what for d in result.dropped] == ["attachment"] and result.dropped[0].minor
    as_media = {"response": {"output": "Sales chart."},
                "parts": [{"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}]}
    assert tool([(chart, as_media)], "gemini", "tool sales_chart").dropped == []


def test_the_same_json_image_counts_in_the_format_that_reads_it_there():
    chart = raw("Sales chart.", attachments=[{"type": "image", "mimeType": "image/png", "size": 92}])
    block = {"content": [{"type": "text", "text": "Sales chart."},
                         {"type": "image", "source": {"type": "base64", "data": "iVBORw0KGgo=", "media_type": "image/png"}}]}
    assert tool([(chart, block)], "anthropic", "tool sales_chart").dropped == []


def test_bedrock_converse_request_and_its_error_status():
    body = {"messages": [
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "find_orders",
                                                       "input": {"customer": "grace"}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "status": "error",
                                                     "content": [{"text": "No orders found."}]}}]}]}
    (call_id, name, args, sees, api), = tool_results_in(body)
    assert (call_id, name, args, api) == ("t1", "find_orders", {"customer": "grace"}, "bedrock")
    assert sees == {"content": [{"text": "No orders found."}], "status": "error"}
    ok = {"content": [{"text": "No orders found."}]}
    assert tool([(raw("No orders found."), ok), (raw("No orders found.", error=True), sees)], "bedrock").ok
    assert what(tool([(raw("No orders found."), ok), (raw("No orders found.", error=True), ok)], "bedrock")) == ["error flag"]


def test_bedrock_image_block_counts_as_an_image():
    chart = raw("Sales chart.", attachments=[{"type": "image", "mimeType": "image/png", "size": 92}])
    sees = {"content": [{"text": "Sales chart."}, {"image": {"format": "png", "source": {"bytes": "iVBORw0KGgo="}}}]}
    assert tool([(chart, sees)], "bedrock", "tool sales_chart").dropped == []
    assert what(tool([(chart, {"content": [{"text": "Sales chart."}]})], "bedrock", "tool sales_chart")) == ["attachment"]


def test_the_bytes_of_images_are_not_kept():
    big = base64.b64encode(os.urandom(3000)).decode()
    cleaned = _clean({"content": [{"type": "image", "source": {"data": big}},
                                  {"type": "image_url", "image_url": "data:image/png;base64," + big},
                                  {"type": "text", "text": "a long text " * 60, "cache_control": {"type": "ephemeral"}}]})
    assert cleaned["content"][0]["source"]["data"] == f"[{len(big)} characters of data]"
    assert cleaned["content"][1]["image_url"].endswith("characters of data]")
    assert cleaned["content"][2] == {"type": "text", "text": "a long text " * 60}


def test_botocore_is_watched(monkeypatch):
    class URLLib3Session:
        def send(self, request):
            return "sent"
    module = type(sys)("botocore.httpsession")
    module.URLLib3Session = URLLib3Session
    auto._patch_botocore(module)
    _returned("find_orders", {"customer": "ada"}, raw("Found 2 orders."), [])
    request = type("R", (), {"body": json.dumps({"messages": [
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t9", "name": "find_orders", "input": {"customer": "ada"}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "t9", "content": [{"text": "Found 2 orders."}]}}]}]}).encode()})()
    assert URLLib3Session().send(request) == "sent"
    assert recorded()["find_orders"].api == "bedrock"


# --------------------------------- results sent without the name of their tool ----

def thread_request(*results):
    """What a client sends when the server keeps the conversation: the results, not the calls they answer."""
    return {"thread": {"type": "continue"}, "messages": [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": ident, "content": text} for ident, text in results]}]}


def test_unnamed_results_are_paired_in_the_order_the_tools_were_called():
    _returned("server_time", {}, raw("2026-03-09T10:31:00Z"), [])
    _returned("find_orders", {"customer": "ada"}, raw("Found 2 orders for ada.", structured={"total": 2}), [])
    _sent(thread_request(("a", "2026-03-09T10:31:00Z"), ("b", "Found 2 orders for ada.")))
    tools = recorded()
    assert set(tools) == {"server_time", "find_orders"} and tools["server_time"].ok
    assert what(tools["find_orders"]) == ["structured data"]


def test_unnamed_results_in_another_order_are_recognised_by_their_text():
    _returned("get_invoice", {"id": 7}, raw("Invoice for ACME Ltd, overdue."), [])
    _returned("find_orders", {"customer": "ada"}, raw("Found 2 orders for ada."), [])
    _sent(thread_request(("a", "Found 2 orders for ada."), ("b", "Invoice for ACME Ltd, overdue.")))
    tools = recorded()
    assert tools["find_orders"].ok and tools["get_invoice"].ok          # each with its own text: nothing lost


def test_unnamed_results_that_cannot_be_told_apart_are_not_guessed():
    _returned("find_orders", {"customer": "ada"}, raw("Found 2 orders for ada."), [])
    _returned("get_invoice", {"id": 7}, raw("Invoice for ACME Ltd, overdue."), [])
    _returned("server_time", {}, raw("2026-03-09T10:31:00Z"), [])
    _sent(thread_request(("a", "something else entirely"), ("b", "Found 2 orders for ada.")))
    tools = recorded()
    assert set(tools) == {"find_orders"} and tools["find_orders"].ok
    assert auto._unknown


def test_openai_responses_with_the_history_kept_by_the_server():
    _returned("find_orders", {"customer": "grace"}, raw("No orders found.", error=True), [])
    _sent({"previous_response_id": "resp_1", "input": [
        {"type": "function_call_output", "call_id": "call_9", "output": "No orders found."}]})
    assert what(recorded()["find_orders"]) == ["error flag"]


# ------------------------------------------------------- the small MCP server ----

def rpc(server, method, params=None, ident=1):
    return server.handle({"jsonrpc": "2.0", "id": ident, "method": method, "params": params or {}})


def small_server():
    server = Server("test", "1.0", "hello")
    server.tool("echo", "Says it back.", {"type": "object", "properties": {"text": {"type": "string"}}},
                lambda arguments: "you said " + arguments.get("text", ""))
    server.tool("boom", "Fails.", None, lambda arguments: 1 / 0)
    server.tool("full", "A whole result.", None, lambda arguments: text_result("x", structured={"n": 1}),
                output_schema={"type": "object"})
    return server


def test_mcp_server_handshake_tools_and_errors():
    server = small_server()
    start = rpc(server, "initialize", {"protocolVersion": "2025-06-18", "clientInfo": {"name": "me", "version": "2"}})
    assert start["result"]["protocolVersion"] == "2025-06-18" and start["result"]["instructions"] == "hello"
    assert server.client["info"] == {"name": "me", "version": "2"}
    assert rpc(server, "initialize", {"protocolVersion": "2099-01-01"})["result"]["protocolVersion"] == "2025-11-25"
    listed = rpc(server, "tools/list")["result"]["tools"]
    assert [t["name"] for t in listed] == ["echo", "boom", "full"] and "outputSchema" in listed[2]
    assert rpc(server, "tools/call", {"name": "echo", "arguments": {"text": "hi"}})["result"] == {
        "content": [{"type": "text", "text": "you said hi"}], "isError": False}
    failed = rpc(server, "tools/call", {"name": "boom"})["result"]
    assert failed["isError"] is True and "ZeroDivisionError" in failed["content"][0]["text"]
    assert rpc(server, "tools/call", {"name": "full"})["result"]["structuredContent"] == {"n": 1}
    assert rpc(server, "tools/call", {"name": "nope"})["error"]["code"] == -32602
    assert rpc(server, "server/discover")["error"]["code"] == -32601       # newer clients then fall back
    assert rpc(server, "ping")["result"] == {}
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_mcp_server_over_stdio():
    lines = [json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}), "", "not json",
             json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
             json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "echo", "arguments": {"text": "é"}}})]
    sink = io.BytesIO()
    small_server().serve_stdio(io.BytesIO(("\n".join(lines) + "\n").encode("utf-8")), sink)
    answers = [json.loads(line) for line in sink.getvalue().decode("utf-8").splitlines()]
    assert [a.get("id") for a in answers] == [1, None, 2]
    assert answers[1]["error"]["code"] == -32700 and answers[2]["result"]["content"][0]["text"] == "you said é"


def post(url, data, headers=None):
    body = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=dict({"Content-Type": "application/json"}, **(headers or {})))
    with OPEN.open(request, timeout=20) as reply:
        return reply.status, dict(reply.headers), reply.read()


def serve(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


def test_mcp_server_over_http():
    http = small_server().http_server()
    url = serve(http) + "/mcp"
    try:
        status, _, body = post(url, {"jsonrpc": "2.0", "id": 5, "method": "tools/list"})
        assert status == 200 and len(json.loads(body)["result"]["tools"]) == 3
        assert post(url, {"jsonrpc": "2.0", "method": "notifications/initialized"})[0] == 202
        both = json.loads(post(url, [{"jsonrpc": "2.0", "id": 1, "method": "ping"},
                                     {"jsonrpc": "2.0", "id": 2, "method": "ping"}])[2])
        assert [a["id"] for a in both] == [1, 2]
    finally:
        http.shutdown()
        http.server_close()


# ------------------------------------------------------------ `canitknow mcp` ----

def careless_recordings():
    _returned("find_orders", {"customer": "ada"}, raw("Found 2 orders.", structured={"total": 2, "has_more": False}), [])
    _sent({"messages": [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "u1", "name": "find_orders", "input": {"customer": "ada"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u1", "content": "Found 2 orders."}]}]})


def test_the_report_as_an_mcp_server(tmp_path):
    from canitknow.agentserver import build
    server = build()
    names = [t["name"] for t in rpc(server, "tools/list")["result"]["tools"]]
    assert names == ["canitknow_how_to", "canitknow_report", "canitknow_fix_instructions", "canitknow_ignore"]
    assert "canitknow run" in rpc(server, "tools/call", {"name": "canitknow_how_to"})["result"]["content"][0]["text"]
    nothing = rpc(server, "tools/call", {"name": "canitknow_report"})["result"]
    assert nothing["isError"] is True and "no recorded calls" in nothing["content"][0]["text"]

    careless_recordings()
    report = rpc(server, "tools/call", {"name": "canitknow_report", "arguments": {"project_folder": str(tmp_path)}})["result"]
    text = report["content"][0]["text"]
    assert report["isError"] is False and "Structured data did not reach the model" in text
    assert report["structuredContent"]["nothing_lost"] is False
    assert json.dumps(report["structuredContent"]) in text        # the text holds all that the structured part says
    fix = rpc(server, "tools/call", {"name": "canitknow_fix_instructions"})["result"]["content"][0]["text"]
    assert fix.startswith("# Fix information lost") and "structuredContent" in fix

    saved = rpc(server, "tools/call", {"name": "canitknow_ignore", "arguments": {"field": "structuredContent"}})["result"]
    assert "structuredContent" in saved["content"][0]["text"]
    assert json.loads((tmp_path / "canitknow.json").read_text(encoding="utf-8")) == {"ignore": ["structuredContent"]}
    after = rpc(server, "tools/call", {"name": "canitknow_report"})["result"]
    assert after["structuredContent"]["nothing_lost"] is True
    missing = rpc(server, "tools/call", {"name": "canitknow_report", "arguments": {"project_folder": str(tmp_path / "no")}})
    assert missing["result"]["isError"] is True


def test_mcp_command_explains_itself_in_a_terminal(capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", type("Tty", (), {"isatty": lambda self: True})())
    assert main(["mcp"]) == 0
    assert "claude mcp add canitknow" in capsys.readouterr().out


# --------------------------------------------------------- `canitknow proxy` ----

class Upstream(BaseHTTPRequestHandler):
    """A stand-in for a model provider and for an MCP server at a URL. It remembers what it was sent."""
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.do_POST()

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        Upstream.seen.append((self.command, self.path, {k.lower(): v for k, v in self.headers.items()}, body))
        if self.path.startswith("/mcp"):
            message = json.loads(body)
            answer = {"jsonrpc": "2.0", "id": message.get("id"), "result": {
                "content": [{"type": "text", "text": "Found 2 orders for ada."}], "isError": False,
                "structuredContent": {"total": 2}}}
            if "event-stream" in self.headers.get("accept", "") and message.get("method") == "tools/call":
                data = (": hello\n\n" + "event: message\ndata: " + json.dumps(answer) + "\n\n").encode()
                kind = "text/event-stream"
            else:
                data, kind = json.dumps(answer).encode(), "application/json"
        elif self.path.startswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for n in range(3):
                self.wfile.write(f"data: part {n}\n\n".encode())
                self.wfile.flush()
            self.close_connection = True
            return
        else:
            data, kind = json.dumps({"ok": True, "path": self.path}).encode(), "application/json"
        self.send_response(418 if self.path.startswith("/teapot") else 200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Upstream", "yes")
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def proxied():
    from canitknow.proxy import make_proxy
    Upstream.seen = []
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    there = serve(upstream)
    proxy = make_proxy(0, routes={"anthropic": there, "openai": there, "gemini": there}, to=there,
                       mcp={"shop": there + "/mcp"}, quiet=True)
    yield serve(proxy), there
    for server in (proxy, upstream):
        server.shutdown()
        server.server_close()


MODEL_REQUEST = {"model": "claude-test", "messages": [
    {"role": "assistant", "content": [{"type": "tool_use", "id": "u1", "name": "find_orders", "input": {"customer": "ada"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u1", "content": "Found 2 orders for ada."}]}]}


def test_proxy_passes_requests_on_unchanged(proxied):
    here, _ = proxied
    status, headers, body = post(here + "/anthropic/v1/messages?beta=true", {"model": "m", "messages": []},
                                 {"x-api-key": "secret-key", "anthropic-version": "2023-06-01"})
    method, path, sent_headers, sent_body = Upstream.seen[-1]
    assert (status, json.loads(body)) == (200, {"ok": True, "path": "/v1/messages?beta=true"})
    assert headers["X-Upstream"] == "yes"
    assert (method, path, json.loads(sent_body)) == ("POST", "/v1/messages?beta=true", {"model": "m", "messages": []})
    assert sent_headers["x-api-key"] == "secret-key" and sent_headers["anthropic-version"] == "2023-06-01"
    assert json.loads(post(here + "/openai/v1/chat/completions", {})[2])["path"] == "/v1/chat/completions"
    assert json.loads(post(here + "/gemini/v1beta/models/g:generateContent", {})[2])["path"] == "/v1beta/models/g:generateContent"
    assert json.loads(post(here + "/v1/other", {})[2])["path"] == "/v1/other"            # no prefix: --to
    with pytest.raises(urllib.error.HTTPError) as error:                                 # an error of the provider is kept
        post(here + "/anthropic/teapot", {})
    assert error.value.code == 418


def test_proxy_passes_a_stream_on(proxied):
    here, _ = proxied
    with OPEN.open(here + "/anthropic/stream", timeout=20) as reply:
        assert reply.read() == b"data: part 0\n\ndata: part 1\n\ndata: part 2\n\n"


def test_proxy_guesses_the_provider_of_a_request_without_prefix():
    from canitknow.proxy import _guess
    assert _guess("/v1/messages", {"x-api-key": "k", "anthropic-version": "2023-06-01"}) == "anthropic"
    assert _guess("/v1/chat/completions", {"authorization": "Bearer k"}) == "openai"
    assert _guess("/v1/responses", {}) == "openai"
    assert _guess("/v1beta/models/gemini-pro:generateContent", {"x-goog-api-key": "k"}) == "gemini"


def test_proxy_pairs_what_wrap_reports_with_what_the_model_is_sent(proxied):
    here, _ = proxied
    result = {"content": [{"type": "text", "text": "Found 2 orders for ada."}], "isError": False,
              "structuredContent": {"total": 2, "has_more": True}}
    assert post(here + "/__canitknow__/returned", {"name": "find_orders", "arguments": {"customer": "ada"}, "result": result})[0] == 200
    post(here + "/anthropic/v1/messages", MODEL_REQUEST)
    assert json.loads(OPEN.open(here + "/__canitknow__/status").read()) == {"tool_results": 1, "compared": 1}
    found = recorded()["find_orders"]
    assert what(found) == ["structured data"] and found.via == ["canitknow wrap"]
    with pytest.raises(urllib.error.HTTPError):
        post(here + "/__canitknow__/returned", {"nonsense": True})


@pytest.mark.parametrize("accept", ["application/json", "application/json, text/event-stream"])
def test_proxy_reads_the_results_of_an_mcp_server_at_a_url(proxied, accept):
    here, _ = proxied
    call = {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "find_orders", "arguments": {"customer": "ada"}}}
    status, headers, body = post(here + "/mcp/shop", call, {"Accept": accept, "Mcp-Session-Id": "s1"})
    text = body.decode()
    answer = json.loads(text.split("data: ", 1)[1]) if "data: " in text else json.loads(text)
    assert status == 200 and answer["result"]["structuredContent"] == {"total": 2}
    assert Upstream.seen[-1][1] == "/mcp" and Upstream.seen[-1][2]["mcp-session-id"] == "s1"
    post(here + "/anthropic/v1/messages", MODEL_REQUEST)
    found = recorded()["find_orders"]
    assert what(found) == ["structured data"] and found.via == ["canitknow proxy"]
    with pytest.raises(urllib.error.HTTPError) as error:
        post(here + "/mcp/unknown", call)
    assert error.value.code == 404


def test_proxy_and_wrap_options_are_checked(capsys):
    assert main(["proxy", "--mcp", "shop"]) == 2
    assert "NAME=URL" in capsys.readouterr().err
    assert main(["proxy", "--to", "example.com"]) == 2
    assert main(["wrap"]) == 2
    assert "canitknow wrap --" in capsys.readouterr().err
    assert main(["wrap", "--", "no-such-program-here"]) == 2


def test_wrap_passes_everything_through_and_tells_the_proxy(proxied, tmp_path):
    """The MCP server here is `canitknow probe` itself: no other package is needed."""
    here, _ = proxied
    port = here.rsplit(":", 1)[1]
    lines = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "clientInfo": {"name": "t"}}},
             {"jsonrpc": "2.0", "method": "notifications/initialized"},
             {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "probe_structured", "arguments": {}}}]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", CANITKNOW_PROBES=str(tmp_path / "probes"))
    done = subprocess.run([sys.executable, "-m", "canitknow", "wrap", "--port", port, "--",
                           sys.executable, "-m", "canitknow", "probe"],
                          input="".join(json.dumps(line) + "\n" for line in lines).encode(), capture_output=True,
                          env=env, timeout=60)
    answers = [json.loads(line) for line in done.stdout.decode().splitlines()]
    assert done.returncode == 0 and [a["id"] for a in answers] == [1, 2]
    word = answers[1]["result"]["structuredContent"]["code_word"]
    post(here + "/anthropic/v1/messages", {"messages": [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "u2", "name": "probe_structured", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u2", "content": answers[1]["result"]["content"][0]["text"]}]}]})
    found = recorded()["probe_structured"]
    assert what(found) == ["structured data"] and word in json.dumps(found.dropped[0].tool_said)


def test_wrap_without_a_proxy_still_works(tmp_path):
    line = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "probe_text", "arguments": {}}})
    done = subprocess.run([sys.executable, "-m", "canitknow", "wrap", "--port", "1", "--",
                           sys.executable, "-m", "canitknow", "probe"], input=(line + "\n").encode(),
                          capture_output=True, timeout=60, env=dict(os.environ, CANITKNOW_PROBES=str(tmp_path / "p")))
    assert "The code word is" in done.stdout.decode() and "nothing is recorded" in done.stderr.decode()


# --------------------------------------------------------- `canitknow probe` ----

def call(server, name, arguments=None):
    return rpc(server, "tools/call", {"name": name, "arguments": arguments or {}})["result"]


def test_probe_words_are_all_different_and_sit_where_they_should(tmp_path):
    from canitknow.probe import CHANNELS, WORD, build
    server, probe = build(seed=7, folder=tmp_path)
    words = probe.words
    assert len(set(words.values())) == len(CHANNELS) and all(WORD.fullmatch(w) for w in words.values())
    assert words != build(seed=8, folder=tmp_path)[1].words
    structured = call(server, "probe_structured")
    assert structured["structuredContent"] == {"code_word": words["structured"]}
    assert words["text_beside_structured"] in structured["content"][0]["text"]
    assert words["structured"] not in structured["content"][0]["text"]
    status = call(server, "probe_status")
    assert status["isError"] is True and "error" not in status["content"][0]["text"].lower()
    blocks = call(server, "probe_blocks")
    assert words["block_2"] in blocks["content"][1]["text"] and blocks["_meta"] == {"canitknow/code_word": words["meta"]}
    assert words["resource"] in call(server, "probe_resource")["content"][1]["resource"]["text"]
    assert call(server, "probe_link")["content"][1]["type"] == "resource_link"
    definitions = {t["name"]: t for t in rpc(server, "tools/list")["result"]["tools"]}
    assert "outputSchema" in definitions["probe_structured_schema"] and "outputSchema" not in definitions["probe_structured"]
    assert "ABCD-123" in call(server, "probe_start")["content"][0]["text"]


def test_probe_long_texts_hold_a_word_after_each_mark(tmp_path):
    from canitknow.probe import HUGE_MARKS, LONG_MARKS, build
    server, probe = build(seed=1, folder=tmp_path)
    for name, prefix, marks, size in (("probe_long", "long", LONG_MARKS, 25000), ("probe_huge", "huge", HUGE_MARKS, 200000)):
        text = call(server, name)["content"][0]["text"]
        assert size <= len(text) < size + 400
        for mark in marks:
            assert mark <= text.index(probe.words[f"{prefix}_{mark}"]) < mark + 200
        assert text.endswith(probe.words[prefix + "_end"] + "]")


def test_probe_image_is_a_real_png_of_the_word(tmp_path):
    from canitknow.probe import build, word_image
    server, probe = build(seed=1, folder=tmp_path)
    block = call(server, "probe_image")["content"][1]
    data = base64.b64decode(block["data"])
    assert block["mimeType"] == "image/png" and data == word_image(probe.words["image"])
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    width, height, depth, colour = struct.unpack(">IIBB", data[16:26])
    size = struct.unpack(">I", data[33:37])[0]
    pixels = zlib.decompress(data[41:41 + size])
    assert (depth, colour) == (8, 0) and len(pixels) == height * (width + 1)
    assert 0 < pixels.count(b"\x00"[0:1]) and probe.words["image"] not in call(server, "probe_image")["content"][0]["text"]
    assert word_image("KRUV-476") != word_image("KRUV-479")


def test_probe_verdict_from_what_the_model_sends_back(tmp_path):
    from canitknow.probe import build, rows, saved
    server, probe = build(seed=3, folder=tmp_path / "probes")
    rpc(server, "initialize", {"protocolVersion": "2025-06-18", "clientInfo": {"name": "Some App", "version": "9"}})
    for name in ("probe_text", "probe_structured", "probe_status", "probe_blocks", "probe_long"):
        call(server, name)
    words = probe.words
    back = [words["text"], words["structured"].lower(), f"the word is {words['block_1']}", words["error_text"],
            words["long_1000"], words["long_2000"], "ZZZZ-999"]
    text = call(server, "probe_submit", {"code_words": back, "failed_tools": ["probe_status"],
                                         "cut_tools": ["probe_long"], "model": "test-model"})["content"][0]["text"]
    verdict = dict(rows(probe.last))
    assert verdict["Plain text"] == "yes"
    assert verdict["Structured data (tool without an output schema)"] == "yes"
    assert verdict["The text, when the result also has structured data"] == "NO"
    assert verdict["Structured data (tool with an output schema)"] == "-"           # not called
    assert verdict["The model was told that the result was an error"] == "yes"
    assert (verdict["First text block"], verdict["Second text block"]) == ("yes", "NO")
    assert verdict["Long text (about 25,000 characters)"] == "cut between 2,000 and 5,000 characters"
    assert "Some App 9, model test-model" in text and "ZZZZ-999" in text and "probe_long" in text
    kept, = saved(tmp_path / "probes")
    assert kept["client"] == {"name": "Some App", "version": "9"} and kept["channels"]["text"] == "yes"


def test_probe_long_text_answers():
    from canitknow.probe import LONG_MARKS, _limit
    keys = [f"long_{n}" for n in LONG_MARKS] + ["long_end"]
    answer = lambda **got: _limit(dict({k: "no" for k in keys}, **got), "long", LONG_MARKS, "25,000 characters")
    assert _limit({}, "long", LONG_MARKS, "x") == "-"
    assert _limit({k: "yes" for k in keys}, "long", LONG_MARKS, "x") == "whole"
    assert answer() == "cut before 1,000 characters"
    assert answer(long_1000="yes", long_end="yes") == "cut between 1,000 and 2,000 characters, but the end arrived"
    assert answer(**{k: "yes" for k in keys[:-1]}) == "cut between 20,000 and the end (25,000 characters)"


def test_probe_results_side_by_side(tmp_path, capsys):
    from canitknow.probe import build, results_text, saved
    assert "No probe result yet" in results_text([])
    for app, words in (("App One", ["text", "structured"]), ("App Two", ["text"])):
        server, probe = build(folder=tmp_path / "probes")
        rpc(server, "initialize", {"protocolVersion": "2025-06-18", "clientInfo": {"name": app, "version": "1"}})
        call(server, "probe_text")
        call(server, "probe_structured")
        call(server, "probe_submit", {"code_words": [probe.words[w] for w in words], "failed_tools": [], "cut_tools": []})
    table = results_text(saved(tmp_path / "probes"))
    line = next(l for l in table.splitlines() if l.strip().startswith("Structured data (tool without"))
    assert "App One 1" in table and "App Two 1" in table and {"yes", "NO"} <= set(line.split())
    assert main(["probe", "--results"]) == 0
    assert "App One 1" in capsys.readouterr().out


def test_probe_command_explains_itself_in_a_terminal(capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", type("Tty", (), {"isatty": lambda self: True})())
    assert main(["probe"]) == 0
    out = capsys.readouterr().out
    assert "probe_start" in out and "canitknow probe --http" in out


def test_probe_over_stdio_as_an_app_would_start_it(tmp_path):
    lines = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "t"}}},
             {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]
    done = subprocess.run([sys.executable, "-m", "canitknow", "probe"], capture_output=True, timeout=60,
                          input="".join(json.dumps(line) + "\n" for line in lines).encode(),
                          env=dict(os.environ, CANITKNOW_PROBES=str(tmp_path / "p")))
    first, second = [json.loads(line) for line in done.stdout.decode().splitlines()]
    assert first["result"]["serverInfo"]["name"] == "canitknow-probe" and len(second["result"]["tools"]) == 12


# ------------------------------------------------ against the real libraries ----

def has(*names):
    return all(importlib.util.find_spec(name) is not None for name in names)


def run_agent(tmp_path, script, *args):
    env = dict(os.environ, CANITKNOW_DIR=str(tmp_path / ".canitknow"), PYTHONIOENCODING="utf-8")
    done = subprocess.run([sys.executable, "-m", "canitknow", "run", os.path.join(AGENTS, script), *args],
                          capture_output=True, text=True, encoding="utf-8", cwd=str(tmp_path), env=env, timeout=120)
    assert "agent finished" in done.stdout, done.stderr
    return done.stderr, {r.name[5:]: find_hidden(r) for r in load_recordings(str(tmp_path / ".canitknow"))}


FORMATS = [("responses", "openai-responses", ("mcp", "openai")), ("gemini", "gemini", ("mcp", "google.genai")),
           ("bedrock", "bedrock", ("mcp", "boto3"))]


@pytest.mark.parametrize("api, name, needs", FORMATS)
def test_a_careless_agent_in_the_other_formats(tmp_path, api, name, needs):
    if not has(*needs):
        pytest.skip(f"needs the packages {', '.join(needs)}")
    report, tools = run_agent(tmp_path, "plain_agent.py", "careless", api)
    assert sum(t.calls for t in tools.values()) == 10 and "4 of 5 tools lost information" in report
    assert "error flag" in what(tools["find_orders"]) and "structured data" in what(tools["get_invoice"])
    assert tools["read_log"].cut[0].at == 500 and what(tools["sales_chart"]) == ["attachment"]
    assert {t.api for t in tools.values()} == {name}


@pytest.mark.parametrize("api, name, needs", FORMATS)
def test_a_careful_agent_loses_nothing_in_the_other_formats(tmp_path, api, name, needs):
    if not has(*needs):
        pytest.skip(f"needs the packages {', '.join(needs)}")
    report, tools = run_agent(tmp_path, "plain_agent.py", "careful", api)
    assert "Nothing was lost on the way to the model" in report
    assert all(t.ok and not t.dropped for t in tools.values()) and sum(t.calls for t in tools.values()) == 10


def test_the_anthropic_sdk_tool_runner_keeps_the_history_on_the_server(tmp_path):
    if not has("mcp", "anthropic"):
        pytest.skip("needs the packages mcp and anthropic")
    try:
        import anthropic.lib.tools.mcp  # noqa: F401
    except ImportError:
        pytest.skip("this version of the anthropic package has no MCP helpers")
    report, tools = run_agent(tmp_path, "anthropic_sdk_agent.py")
    assert sum(t.calls for t in tools.values()) == 10             # paired, though no request names a tool
    assert what(tools["find_orders"]) == ["structured data"] and what(tools["get_invoice"]) == ["structured data"]
    assert all(tools[name].ok for name in ("read_log", "sales_chart", "server_time"))


def test_the_google_sdk_sends_the_image_as_characters(tmp_path):
    if not has("mcp", "google.genai"):
        pytest.skip("needs the packages mcp and google-genai")
    report, tools = run_agent(tmp_path, "google_genai_agent.py")
    assert sum(t.calls for t in tools.values()) == 10 and all(t.ok for t in tools.values())
    assert [d.what for d in tools["sales_chart"].dropped] == ["attachment"] and tools["sales_chart"].dropped[0].minor
    assert "Nothing important was lost" in report


def test_an_app_reached_over_http_is_not_told_a_path_of_this_machine(tmp_path):
    from canitknow import probe as probe_module
    for remote in (False, True):
        server, probe = probe_module.build(3, tmp_path)
        probe.remote = remote
        probe.text({})
        said = probe.submit({"code_words": [probe.words["text"]], "model": "m"})["content"][0]["text"]
        assert (str(tmp_path) in said) is (not remote)
        assert "canitknow probe --results" in said
