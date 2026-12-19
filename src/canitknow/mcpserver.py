"""A very small MCP server, with no dependency: tools only, over stdio or HTTP.

It is what `canitknow mcp` and `canitknow probe` are built on. It speaks the MCP
handshake (`initialize`) of the protocol revisions 2024-11-05 to 2025-11-25, which
newer clients fall back to.

    server = Server("my-server", "1.0")
    server.tool("hello", "Says hello.", {"type": "object", "properties": {}}, lambda arguments: "hello")
    server.serve_stdio()
"""
from __future__ import annotations

import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Mapping, Optional

__all__ = ["Server", "text_result"]

VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")


def text_result(text: str, error: bool = False, structured: Any = None) -> dict:
    """A tool result with one text."""
    result: dict = {"content": [{"type": "text", "text": text}], "isError": error}
    if structured is not None:
        result["structuredContent"] = structured
    return result


class Server:
    def __init__(self, name: str, version: str, instructions: str = "") -> None:
        self.name, self.version, self.instructions = name, version, instructions
        self.tools: dict = {}               # name -> (definition, function)
        self.client: dict = {}              # what the client said about itself in `initialize`
        self.on_client: Optional[Callable[[dict], None]] = None
        self._lock = threading.Lock()

    def tool(self, name: str, description: str, schema: Optional[Mapping], fn: Callable[[dict], Any],
             output_schema: Optional[Mapping] = None) -> None:
        """Add a tool. `fn` gets the arguments as a dict and returns a text or a full tool result (a dict)."""
        definition: dict = {"name": name, "description": description,
                            "inputSchema": dict(schema or {"type": "object", "properties": {}})}
        if output_schema is not None:
            definition["outputSchema"] = dict(output_schema)
        self.tools[name] = (definition, fn)

    # ------------------------------------------------------------ messages ----

    def handle(self, message: Any) -> Optional[dict]:
        """Answer one JSON-RPC message. Returns None when no answer is due (a notification)."""
        if not isinstance(message, Mapping) or "method" not in message:
            return None                     # an answer to a request we never made, or not a message
        method, ident = str(message["method"]), message.get("id")
        params = message.get("params") if isinstance(message.get("params"), Mapping) else {}
        if ident is None:
            return None
        try:
            result = self._result(method, params)
        except _RpcError as exc:
            return {"jsonrpc": "2.0", "id": ident, "error": {"code": exc.code, "message": str(exc)}}
        except Exception as exc:            # a tool that raised: said to the model, as MCP asks
            result = text_result(f"The tool failed: {type(exc).__name__}: {exc}", error=True)
        return {"jsonrpc": "2.0", "id": ident, "result": result}

    def _result(self, method: str, params: Mapping) -> dict:
        if method == "initialize":
            asked = str(params.get("protocolVersion") or "")
            with self._lock:
                self.client = {"info": params.get("clientInfo") or {}, "protocol": asked,
                               "capabilities": params.get("capabilities") or {}}
            if self.on_client:
                self.on_client(self.client)
            result: dict = {"protocolVersion": asked if asked in VERSIONS else VERSIONS[-1],
                            "capabilities": {"tools": {"listChanged": False}},
                            "serverInfo": {"name": self.name, "version": self.version}}
            if self.instructions:
                result["instructions"] = self.instructions
            return result
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [definition for definition, _ in self.tools.values()]}
        if method == "tools/call":
            name = str(params.get("name") or "")
            if name not in self.tools:
                raise _RpcError(-32602, f"Unknown tool: {name}")
            arguments = params.get("arguments") if isinstance(params.get("arguments"), Mapping) else {}
            answer = self.tools[name][1](dict(arguments))
            return answer if isinstance(answer, dict) else text_result(str(answer))
        raise _RpcError(-32601, f"Method not found: {method}")

    # ----------------------------------------------------------- transports ----

    def serve_stdio(self, stdin: Any = None, stdout: Any = None) -> None:
        """One JSON message per line, in and out, until the input ends."""
        source = stdin or getattr(sys.stdin, "buffer", sys.stdin)
        sink = stdout or getattr(sys.stdout, "buffer", sys.stdout)
        for line in source:
            if isinstance(line, bytes):
                line = line.decode("utf-8", "replace")
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                answers: list = [{"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}]
            else:
                answers = [self.handle(m) for m in (message if isinstance(message, list) else [message])]
            for answer in answers:
                if answer is not None:
                    data = json.dumps(answer, ensure_ascii=False) + "\n"
                    sink.write(data if isinstance(sink, io.TextIOBase) else data.encode("utf-8"))
                    sink.flush()

    def http_server(self, host: str = "127.0.0.1", port: int = 0, path: str = "/mcp") -> ThreadingHTTPServer:
        """An HTTP server for the "Streamable HTTP" transport: every POST gets its answer as JSON."""
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, status: int, body: bytes = b"", kind: str = "application/json") -> None:
                self.send_response(status)
                if body:
                    self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("content-length") or 0))
                if self.path.split("?")[0].rstrip("/") != path.rstrip("/"):
                    return self._send(404)
                try:
                    message = json.loads(raw or b"null")
                except ValueError:
                    return self._send(400, b'{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"Parse error"}}')
                many = isinstance(message, list)
                answers = [a for a in (outer.handle(m) for m in (message if many else [message])) if a is not None]
                if not answers:
                    return self._send(202)
                self._send(200, json.dumps(answers if many else answers[0], ensure_ascii=False).encode("utf-8"))

            def do_GET(self) -> None:           # no stream of server messages is offered
                self._send(405)

            def do_DELETE(self) -> None:
                self._send(405)

        return ThreadingHTTPServer((host, port), Handler)


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
