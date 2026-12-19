"""`canitknow proxy` and `canitknow wrap`: the same check for an agent written in any language.

`canitknow run` looks inside one Python process. An agent in JavaScript, Go or
anything else is watched from outside instead, at the same two places:

  1. what each tool returned     canitknow wrap -- <the command that starts your MCP server>
                                 (or, for an MCP server at a URL:  canitknow proxy --mcp NAME=URL)
  2. what the model was sent     point the model URL of your agent at `canitknow proxy`

The proxy passes every request on unchanged, reads the tool results in it, and pairs
them with what the tools returned. It listens on this machine only. API keys pass
through in memory and are never written anywhere.
"""
from __future__ import annotations

import gzip
import http.client
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit

from .core import CaseError

__all__ = ["make_proxy", "wrap", "PORT", "UPSTREAMS"]

PORT = 4141
UPSTREAMS = {"anthropic": "https://api.anthropic.com", "openai": "https://api.openai.com",
             "gemini": "https://generativelanguage.googleapis.com"}
INSIDE = "/__canitknow__/"
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "host", "content-length", "proxy-connection"}


def _guess(path: str, headers: Mapping) -> str:
    """Which provider a request with no prefix is for, from what its SDK sends."""
    names = {k.lower() for k in headers.keys()}
    if "generateContent" in path or "/v1beta" in path or "x-goog-api-key" in names:
        return "gemini"
    if "anthropic-version" in names or path.split("?")[0].endswith("/messages"):
        return "anthropic"
    return "openai"


def _tool_calls(message: Any, pending: dict) -> None:
    """Remember the `tools/call` requests of a JSON-RPC message: {id: (name, arguments)}."""
    for one in message if isinstance(message, list) else [message]:
        if isinstance(one, Mapping) and one.get("method") == "tools/call" and one.get("id") is not None:
            params = one.get("params") if isinstance(one.get("params"), Mapping) else {}
            pending[json.dumps(one["id"])] = (str(params.get("name") or ""), params.get("arguments") or {})


def _tool_answers(message: Any, pending: dict) -> list:
    """The results that answer remembered calls: [(name, arguments, result)]."""
    found = []
    for one in message if isinstance(message, list) else [message]:
        if isinstance(one, Mapping) and "method" not in one and isinstance(one.get("result"), Mapping):
            call = pending.pop(json.dumps(one.get("id")), None)
            if call is not None:
                found.append((call[0], call[1], one["result"]))
    return found


def make_proxy(port: int = PORT, routes: Optional[Mapping] = None, to: str = "",
               mcp: Optional[Mapping] = None, host: str = "127.0.0.1", quiet: bool = False) -> ThreadingHTTPServer:
    """The proxy as an HTTP server, not yet started. Call `.serve_forever()` on it."""
    from . import auto
    auto.install()
    auto._state["said_goodbye"] = True          # the command shows the report itself
    upstreams = dict(UPSTREAMS)
    upstreams.update({str(k): str(v).rstrip("/") for k, v in (routes or {}).items()})
    servers = {str(k): str(v) for k, v in (mcp or {}).items()}
    pending: dict = {}                          # MCP calls sent through /mcp/NAME, waiting for their result
    lock = threading.Lock()

    def said(text: str) -> None:
        if not quiet:
            print("canitknow: " + text, file=sys.stderr, flush=True)

    def returned(name: str, arguments: Any, result: Any, via: str) -> None:
        raw = auto._tool_result(result)
        if raw is not None:
            auto._returned(name, arguments, raw, [via])

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass

        # -------------------------------------------------------- reading ----

        def _body(self) -> bytes:
            if "chunked" in str(self.headers.get("transfer-encoding", "")).lower():
                data = b""
                while True:
                    size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                    if size == 0:
                        while self.rfile.readline().strip():
                            pass
                        return data
                    data += self.rfile.read(size)
                    self.rfile.readline()
            return self.rfile.read(int(self.headers.get("content-length") or 0))

        def _plain(self, body: bytes) -> bytes:
            if "gzip" in str(self.headers.get("content-encoding", "")).lower():
                try:
                    return gzip.decompress(body)
                except (OSError, EOFError):
                    return b""
            return body

        def _answer(self, status: int, data: Any, kind: str = "application/json") -> None:
            body = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        # --------------------------------------------------------- routing ----

        def _handle(self) -> None:
            path = self.path
            body = self._body() if self.command in ("POST", "PUT", "PATCH", "DELETE") else b""
            if path.startswith(INSIDE):
                return self._inside(path[len(INSIDE):].split("?")[0], body)
            first, _, rest = path.lstrip("/").partition("/")
            first = first.split("?")[0]
            if first == "mcp" and servers:
                name, _, tail = rest.partition("/")
                name, query = (name.split("?") + [""])[:2]
                if name in servers:
                    target = servers[name].rstrip("/") + ("/" + tail if tail else "") + ("?" + query if query else "")
                    return self._forward(target, body, mcp_name=name)
                return self._answer(404, {"error": f"no MCP server named {name!r}. Known: {', '.join(servers)}"})
            if first in upstreams:
                target = upstreams[first] + "/" + rest
            elif to:
                target = to.rstrip("/") + path
            elif path in ("/", ""):
                return self._answer(200, b"canitknow proxy is running. See: canitknow proxy --help\n", "text/plain")
            else:
                target = upstreams[_guess(path, self.headers)] + path
            if self.command == "POST" and body:
                before = auto._state["paired"]
                auto._sent(self._plain(body))
                done = auto._state["paired"]
                if done != before:
                    said(f"compared {done} tool result{'s' if done != 1 else ''} with what the model was sent")
            self._forward(target, body)

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_HEAD = _handle

        def _inside(self, what: str, body: bytes) -> None:
            if what == "returned" and self.command == "POST":
                try:
                    item = json.loads(body)
                    returned(str(item["name"]), item.get("arguments") or {}, item["result"], "canitknow wrap")
                except (ValueError, KeyError, TypeError):
                    return self._answer(400, {"error": 'expected {"name": ..., "arguments": ..., "result": ...}'})
                return self._answer(200, {"ok": True})
            if what == "status":
                return self._answer(200, {"tool_results": auto._state["returned"], "compared": auto._state["paired"]})
            self._answer(404, {"error": "unknown"})

        # ------------------------------------------------------ passing on ----

        def _forward(self, target: str, body: bytes, mcp_name: str = "") -> None:
            parts = urlsplit(target)
            headers = [(k, v) for k, v in self.headers.items() if k.lower() not in HOP]
            if mcp_name:                        # the answer is read here, so it must not be compressed
                headers = [(k, v) for k, v in headers if k.lower() != "accept-encoding"]
                if body:
                    try:
                        with lock:
                            _tool_calls(json.loads(self._plain(body)), pending)
                    except ValueError:
                        pass
            connection_type = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
            upstream = connection_type(parts.netloc, timeout=900)
            try:
                upstream.putrequest(self.command, (parts.path or "/") + ("?" + parts.query if parts.query else ""),
                                    skip_host=True, skip_accept_encoding=True)
                upstream.putheader("Host", parts.netloc)
                for key, value in headers:
                    upstream.putheader(key, value)
                if body or self.command in ("POST", "PUT", "PATCH"):
                    upstream.putheader("Content-Length", str(len(body)))
                upstream.endheaders(body or None)
                reply = upstream.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                upstream.close()
                return self._answer(502, {"error": f"canitknow proxy could not reach {parts.scheme}://{parts.netloc}: {exc}"})
            try:
                self.send_response(reply.status, reply.reason)
                for key, value in reply.getheaders():
                    if key.lower() not in HOP:
                        self.send_header(key, value)
                length = reply.getheader("content-length")
                if length is not None:
                    self.send_header("Content-Length", length)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                if self.command == "HEAD":
                    return
                kind = str(reply.getheader("content-type") or "")
                if mcp_name and "event-stream" in kind:
                    self._relay_events(reply, mcp_name)
                elif mcp_name and "json" in kind:
                    data = reply.read()
                    try:
                        with lock:
                            answers = _tool_answers(json.loads(data), pending)
                        for name, arguments, result in answers:
                            returned(name, arguments, result, "canitknow proxy")
                    except ValueError:
                        pass
                    self.wfile.write(data)
                else:
                    while True:
                        chunk = reply.read1(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (OSError, http.client.HTTPException):
                pass                            # the client or the provider went away: nothing to add
            finally:
                upstream.close()

        def _relay_events(self, reply: Any, mcp_name: str) -> None:
            """A stream of events: each event is read whole, looked at, then passed on."""
            event: list = []
            while True:
                line = reply.readline()
                if line:
                    event.append(line)
                if not line or not line.strip():
                    data = b"".join(part[5:].strip() + b"\n" for part in event if part.startswith(b"data:")).strip()
                    if data:
                        try:
                            with lock:
                                answers = _tool_answers(json.loads(data), pending)
                            for name, arguments, result in answers:
                                returned(name, arguments, result, "canitknow proxy")
                        except ValueError:
                            pass
                    if event:
                        self.wfile.write(b"".join(event))
                        self.wfile.flush()
                    event = []
                if not line:
                    return

    try:
        server = ThreadingHTTPServer((host, port), Handler)
    except OSError as exc:
        raise CaseError(f"cannot listen on port {port} ({exc.strerror or exc}). "
                        "Is another `canitknow proxy` running? Choose another one with --port.") from exc
    server.daemon_threads = True
    return server


def how_to(port: int, mcp: Optional[Mapping] = None) -> str:
    here = f"http://127.0.0.1:{port}"
    lines = [f"canitknow proxy is listening on {here}   (Ctrl+C stops it and shows the report)", "",
             "  1. Send the requests to the model through it. Set one of these where your agent starts:",
             f"       Claude    ANTHROPIC_BASE_URL={here}/anthropic",
             f"       OpenAI    OPENAI_BASE_URL={here}/openai/v1",
             f"       Gemini    GOOGLE_GEMINI_BASE_URL={here}/gemini",
             "     (or the `baseURL` option of the SDK you use)", "",
             "  2. Let it see what your tools return. In the settings where your MCP server is started,",
             "     put `canitknow wrap --` in front of its command:",
             "       canitknow wrap -- npx -y @your/mcp-server"]
    if mcp:
        lines += ["     MCP servers at a URL: connect your agent to these instead."]
        lines += [f"       {here}/mcp/{name}   (passes on to {url})" for name, url in mcp.items()]
    else:
        lines += ["     An MCP server at a URL: start the proxy with  --mcp NAME=URL  and connect your agent to",
                  f"       {here}/mcp/NAME"]
    lines += ["", "  3. Run your agent so that its tools are called.", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------- wrap ----

def wrap(command: list, port: int = PORT) -> int:
    """Start an MCP server (stdio) and pass everything through, telling the proxy what each tool returned."""
    if not command:
        raise CaseError("wrap what? Example: canitknow wrap -- npx -y @your/mcp-server")
    program = shutil.which(command[0]) or command[0]
    try:
        child = subprocess.Popen([program] + command[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    except OSError as exc:
        raise CaseError(f"cannot start {command[0]!r}: {exc.strerror or exc}") from exc
    pending: dict = {}
    lock = threading.Lock()
    warned = [False]
    url = f"http://127.0.0.1:{port}{INSIDE}returned"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # this machine: no system proxy

    def tell(name: str, arguments: Any, result: Any) -> None:
        data = json.dumps({"name": name, "arguments": arguments, "result": result}).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        try:
            opener.open(request, timeout=3).read()
        except OSError:
            if not warned[0]:
                warned[0] = True
                print(f"canitknow wrap: no `canitknow proxy` answers on port {port}, so nothing is recorded. "
                      "The MCP server works as usual.", file=sys.stderr, flush=True)

    def to_server() -> None:
        source = sys.stdin.buffer
        try:
            for line in source:
                try:
                    with lock:
                        _tool_calls(json.loads(line), pending)
                except ValueError:
                    pass
                child.stdin.write(line)
                child.stdin.flush()
        except (OSError, ValueError):
            pass
        finally:
            try:
                child.stdin.close()
            except OSError:
                pass

    threading.Thread(target=to_server, daemon=True).start()
    out = sys.stdout.buffer
    try:
        for line in child.stdout:
            try:
                with lock:
                    answers = _tool_answers(json.loads(line), pending)
                for name, arguments, result in answers:     # the proxy knows before the agent does
                    tell(name, arguments, result)
            except ValueError:
                pass
            out.write(line)
            out.flush()
    except (OSError, KeyboardInterrupt):
        pass
    finally:
        if child.poll() is None:
            try:
                child.stdin.close()
            except OSError:
                pass
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
    return child.returncode or 0
