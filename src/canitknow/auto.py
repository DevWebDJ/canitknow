"""Nothing to change in your code: watch every tool result on its way to the model.

    canitknow run my_agent.py
    canitknow report

When something else starts your app (a web server, pytest), one line does the same:

    import canitknow.auto

Two places are watched, in this process only:

  1. what each tool returned: the results of MCP tool calls (the `mcp` package),
     and of plain functions marked with @watch_tool;
  2. what the model was sent: the body of each request to a model, in the
     Anthropic, OpenAI, Gemini or Bedrock Converse format, sent with httpx, httpx2,
     requests, aiohttp or botocore (boto3).

Each tool result is paired with the same result as the model received it, and the
pair is saved in the folder `.canitknow/`. Nothing leaves your machine and nothing
is changed: results and requests pass through untouched. No model is called.
"""
from __future__ import annotations

import atexit
import functools
import hashlib
import importlib.abc
import importlib.util
import inspect
import json
import re
import sys
import threading
from collections import Counter, deque
from typing import Any, Callable, Mapping, Optional

from .core import _jsonable, _key
from .dropped import PREFIX
from .traffic import LIMIT, _append, _folder, _is_off

__all__ = ["install", "watch_tool", "summary", "clear"]

BIGGEST_BODY = 64 * 1024 * 1024         # larger requests are not read
_lock = threading.RLock()
_waiting: deque = deque(maxlen=2000)    # tool results not yet seen in a request to the model
_recorded: set = set()                  # tool calls already saved
_state = {"installed": False, "returned": 0, "paired": 0, "said_goodbye": False, "started": 0}
_unknown: Counter = Counter()           # results sent to the model for tools we did not watch
_STDLIB = getattr(sys, "stdlib_module_names", frozenset())
_PLUMBING = {"canitknow", "mcp", "anyio", "asyncio", "trio", "sniffio", "httpx", "httpx2", "httpcore", "httpcore2",
             "h11", "h2", "requests", "urllib3", "aiohttp", "botocore", "boto3", "s3transfer", "tenacity", "pydantic", "pydantic_core", "typing_extensions",
             "runpy", "__main__", "pytest", "_pytest", "pluggy"}


# ------------------------------------------------------------ the tool side ----

def _travelled(start: int = 2) -> list:
    """The packages the current call is travelling through, nearest first (your code is left out)."""
    names: list = []
    try:
        frame: Any = sys._getframe(start)
    except ValueError:
        return names
    steps = 0
    while frame is not None and steps < 400 and len(names) < 6:
        top = str(frame.f_globals.get("__name__", "")).split(".")[0]
        if top and not top.startswith("_") and top not in _PLUMBING and top not in _STDLIB and top not in names:
            if "site-packages" in frame.f_code.co_filename.replace("\\", "/"):
                names.append(top)
        frame, steps = frame.f_back, steps + 1
    return names


def _tool_result(result: Any) -> Optional[dict]:
    """An MCP result in a small fixed shape: {"isError", "text", "structuredContent"?, "attachments"?}."""
    data = result
    if not isinstance(data, Mapping):
        try:
            data = result.model_dump(by_alias=True, exclude_none=True, mode="json")
        except Exception:
            return None
    if not isinstance(data, Mapping) or ("content" not in data and "structuredContent" not in data):
        return None
    texts, attachments = [], []
    for block in data.get("content") or []:
        if not isinstance(block, Mapping):
            continue
        kind = str(block.get("type") or "")
        if kind == "text":
            texts.append(str(block.get("text") or ""))
            continue
        item: dict = {"type": kind}
        inner = block.get("resource") if isinstance(block.get("resource"), Mapping) else block
        for key in ("mimeType", "uri", "name", "text"):
            if inner.get(key) is not None:
                item[key] = str(inner[key])
        size = inner.get("data") or inner.get("blob")
        if isinstance(size, str):
            item["size"] = len(size)                 # the bytes themselves are not kept
        attachments.append(item)
    out: dict = {"isError": bool(data.get("isError")), "text": "\n".join(texts)}
    if data.get("structuredContent") not in (None, {}):
        out["structuredContent"] = _jsonable(data["structuredContent"])
    if attachments:
        out["attachments"] = attachments
    return out


def _started() -> int:
    """A tool is being called: its place in the order of calls."""
    with _lock:
        _state["started"] += 1
        return _state["started"]


def _returned(name: str, arguments: Any, raw: Any, via: list, order: int = 0) -> None:
    """A tool has returned: remember the result until the request that carries it is seen."""
    if _is_off():
        return
    with _lock:
        _state["returned"] += 1
        _waiting.append({"name": str(name), "args": _key(_jsonable(arguments or {})), "raw": raw, "via": via,
                         "order": order or _started()})


def _patch_mcp(module: Any) -> None:
    cls = getattr(module, "ClientSession", None)
    original = getattr(cls, "call_tool", None)
    if original is None or getattr(original, "__canitknow__", False):
        return

    @functools.wraps(original)
    async def call_tool(self: Any, name: Any, arguments: Any = None, *args: Any, **kwargs: Any) -> Any:
        order = _started()
        result = await original(self, name, arguments, *args, **kwargs)
        try:
            raw = _tool_result(result)
            if raw is not None:
                _returned(name, arguments, raw, _travelled(), order)
        except Exception:               # watching must never break the app
            pass
        return result

    call_tool.__canitknow__ = True      # type: ignore[attr-defined]
    cls.call_tool = call_tool


def watch_tool(fn: Any = None, *, name: Optional[str] = None) -> Any:
    """For tools that are plain Python functions: compare what one returns with what the model is sent.

        @watch_tool
        def search_orders(customer_id): ...

    MCP tools need nothing: they are watched as soon as `canitknow run` or `import canitknow.auto` is used.
    """
    if fn is None or isinstance(fn, str):
        label = fn if isinstance(fn, str) else name
        return lambda real: watch_tool(real, name=label)
    install()
    label = name or getattr(fn, "__name__", "tool")
    try:
        signature: Optional[inspect.Signature] = inspect.signature(fn)
    except (TypeError, ValueError):
        signature = None

    def arguments(args: tuple, kwargs: dict) -> Any:
        try:
            named = dict(signature.bind(*args, **kwargs).arguments) if signature else dict(kwargs)
        except TypeError:
            named = dict(kwargs)
        for own in ("self", "cls"):
            named.pop(own, None)
        return named

    def done(args: tuple, kwargs: dict, result: Any, order: int) -> None:
        try:
            _returned(label, arguments(args, kwargs), _jsonable(result), _travelled(), order)
        except Exception:
            pass

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def watched(*args: Any, **kwargs: Any) -> Any:
            order = _started()
            result = await fn(*args, **kwargs)
            done(args, kwargs, result, order)
            return result
    else:
        @functools.wraps(fn)
        def watched(*args: Any, **kwargs: Any) -> Any:
            order = _started()
            result = fn(*args, **kwargs)
            done(args, kwargs, result, order)
            return result
    return watched


# ----------------------------------------------------------- the model side ----

def _arguments(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value) if value.strip() else {}
        except ValueError:
            return value
    return value if value is not None else {}


_MEDIA = re.compile(r"data:[\w.+-]+/[\w.+-]+;base64,|[A-Za-z0-9+/_-]{256}")


def _clean(value: Any) -> Any:
    """A request body without what must not be kept: cache markers, and the bytes of images and files."""
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, Mapping):
        return {k: _clean(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, str) and len(value) > 256 and " " not in value[:256] and _MEDIA.match(value):
        return f"[{len(value)} characters of data]"
    return value


def _gemini_results(contents: list) -> list:
    """Gemini: a tool result is a `functionResponse` part. It has no call id on older models, so it is paired
    with the `functionCall` of the same name that came before it."""
    try:
        talk = hashlib.sha1(json.dumps(contents[0], sort_keys=True, default=str).encode()).hexdigest()[:10]
    except Exception:
        talk = "talk"
    asked: list = []                    # (id, name, arguments) of calls that have no answer yet
    found = []
    for content in contents:
        parts = content.get("parts") if isinstance(content, Mapping) else None
        parts = [p for p in parts if isinstance(p, Mapping)] if isinstance(parts, list) else []
        beside = [{k: _clean(p[k])} for p in parts
                  for k in ("inlineData", "inline_data", "fileData", "file_data") if isinstance(p.get(k), Mapping)]
        for part in parts:
            call = part.get("functionCall") or part.get("function_call")
            if isinstance(call, Mapping):
                asked.append((call.get("id"), str(call.get("name") or ""), call.get("args") or {}))
            answer = part.get("functionResponse") or part.get("function_response")
            if not isinstance(answer, Mapping):
                continue
            name, ident = str(answer.get("name") or ""), answer.get("id")
            match = next((a for a in asked if ident and a[0] == ident), None) or \
                next((a for a in asked if a[1] == name), None)
            if match is not None:
                asked.remove(match)
            sees: dict = {"response": _clean(answer.get("response"))}
            if answer.get("parts"):
                sees["parts"] = _clean(answer["parts"])
            if beside:
                sees["in_the_same_message"] = beside
            call_id = str(ident) if ident else f"gemini {talk} {len(found)}"
            found.append((call_id, name, match[2] if match else None, sees, "gemini"))
    return found


def tool_results_in(body: Any) -> list:
    """The tool results inside the body of a request to a model.

    Returns [(call id, tool name, arguments, what the model is sent, format)].
    Understands the Anthropic Messages format, the two OpenAI formats (Chat
    Completions and Responses, which most other providers also accept), the
    Gemini format and the Bedrock Converse format.
    """
    if not isinstance(body, Mapping):
        return []
    calls: dict = {}                    # call id -> (tool name, arguments)
    found = []
    clean = _clean

    messages = body.get("messages")
    for position, message in enumerate(messages if isinstance(messages, list) else []):
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        for call in message.get("tool_calls") or []:                        # OpenAI Chat Completions
            if isinstance(call, Mapping):
                function = call.get("function") if isinstance(call.get("function"), Mapping) else {}
                calls[str(call.get("id") or f"at {position}")] = (str(function.get("name") or ""),
                                                                  _arguments(function.get("arguments")))
        if message.get("role") == "tool":
            call_id = str(message.get("tool_call_id") or f"at {position}")
            name, arguments = calls.get(call_id, (str(message.get("tool_name") or message.get("name") or ""), None))
            found.append((call_id, name, arguments, {"content": clean(content)}, "openai-chat"))
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, Mapping):
                continue
            if block.get("type") == "tool_use":                             # Anthropic Messages
                calls[str(block.get("id"))] = (str(block.get("name") or ""), block.get("input") or {})
            elif block.get("type") == "tool_result":
                call_id = str(block.get("tool_use_id"))
                name, arguments = calls.get(call_id, ("", None))
                sees = {"content": clean(block.get("content", ""))}
                if "is_error" in block:
                    sees["is_error"] = block["is_error"]
                found.append((call_id, name, arguments, sees, "anthropic"))
            elif isinstance(block.get("toolUse"), Mapping):                 # Bedrock Converse
                use = block["toolUse"]
                calls[str(use.get("toolUseId"))] = (str(use.get("name") or ""), use.get("input") or {})
            elif isinstance(block.get("toolResult"), Mapping):
                answer = block["toolResult"]
                call_id = str(answer.get("toolUseId"))
                name, arguments = calls.get(call_id, ("", None))
                sees = {"content": clean(answer.get("content", ""))}
                if "status" in answer:
                    sees["status"] = answer["status"]
                found.append((call_id, name, arguments, sees, "bedrock"))

    items = body.get("input")
    for position, item in enumerate(items if isinstance(items, list) else []):   # OpenAI Responses
        if not isinstance(item, Mapping):
            continue
        if item.get("type") == "function_call":
            calls[str(item.get("call_id") or f"at {position}")] = (str(item.get("name") or ""),
                                                                   _arguments(item.get("arguments")))
        elif item.get("type") == "function_call_output":
            call_id = str(item.get("call_id") or f"at {position}")
            name, arguments = calls.get(call_id, ("", None))
            found.append((call_id, name, arguments, {"output": clean(item.get("output"))}, "openai-responses"))

    contents = body.get("contents")
    if isinstance(contents, list):                                           # Gemini
        found += _gemini_results(contents)
    return found


def _plain_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def _same_tool(sent: str, returned: str) -> bool:
    """Frameworks rename tools: `read_file` can be sent as `filesystem__read_file` or `mcp_fs_read_file`."""
    a, b = _plain_name(sent), _plain_name(returned)
    return bool(a) and bool(b) and (a == b or a.endswith(b) or b.endswith(a))


def _take(name: str, arguments: Any) -> Optional[dict]:
    """The waiting tool result that belongs to this call, oldest first."""
    args = _key(_jsonable(arguments)) if arguments is not None else None
    exact = [w for w in _waiting if _plain_name(w["name"]) == _plain_name(name)] if name else []
    named = exact or ([w for w in _waiting if _same_tool(name, w["name"])] if name else [])
    pick = next((w for w in named if w["args"] == args), None) or (named[0] if named else None)
    if pick is None and args not in (None, _key({})):
        same_args = [w for w in _waiting if w["args"] == args]
        pick = same_args[0] if len(same_args) == 1 else None
    if pick is not None:
        _waiting.remove(pick)
    return pick


def _piece(raw: Any) -> str:
    """A piece of a tool result that is long enough to be recognised in what the model is sent."""
    text = raw.get("text") if isinstance(raw, Mapping) else (raw if isinstance(raw, str) else "")
    text = " ".join(str(text or "").split())[:60]
    return text if len(text) >= 12 else ""


def _flat(sees: Any) -> str:
    texts: list = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, Mapping):
            for v in value.values():
                walk(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v)

    walk(sees)
    return " ".join(" ".join(texts).split())


def _take_unnamed(seen: list) -> list:
    """Results sent without the name of their tool: the conversation is kept by the server (Anthropic message
    threads, OpenAI `previous_response_id`), so the request holds the results and not the calls they answer.

    They are paired with the waiting results in the order the tools were called, unless a text says the order is
    different. Then only the results that can be recognised by their text are paired. Never guessed.
    """
    waiting = sorted(_waiting, key=lambda w: w.get("order", 0))
    flat = [_flat(sees) for sees in seen]
    picks: list = [None] * len(seen)
    if len(seen) == len(waiting):
        in_order = True
        for i, w in enumerate(waiting):
            piece = _piece(w["raw"])
            if piece and piece not in flat[i] and any(piece in other for other in flat):
                in_order = False
        if in_order:
            picks = list(waiting)
    if not any(picks):
        for i, text in enumerate(flat):
            fits = [w for w in waiting if _piece(w["raw"]) and _piece(w["raw"]) in text]
            if len(fits) == 1 and sum(1 for other in flat if _piece(fits[0]["raw"]) in other) == 1:
                picks[i] = fits[0]
    for pick in picks:
        if pick is not None:
            _waiting.remove(pick)
    return picks


_WORDS = (b"tool", b"function_call", b"functionResponse", b"function_response")


def _sent(body: Any) -> None:
    """A request is on its way to a model: pair the tool results in it with what the tools returned."""
    if _is_off():
        return
    try:
        if isinstance(body, (bytes, bytearray)):
            if len(body) > BIGGEST_BODY or not any(word in body for word in _WORDS):
                return
            body = json.loads(body)
        elif isinstance(body, str):
            if len(body) > BIGGEST_BODY or not any(word.decode() in body for word in _WORDS):
                return
            body = json.loads(body)
        results = tool_results_in(body)
        if not results:
            return
        via = _travelled()
        with _lock:
            results = [r for r in results if r[0] not in _recorded]
            unnamed = [r for r in results if not r[1] and r[2] is None]
            by_order = dict(zip((r[0] for r in unnamed), _take_unnamed([r[3] for r in unnamed]))) if unnamed else {}
            for call_id, name, arguments, sees, api in results:
                if call_id in _recorded:
                    continue
                _recorded.add(call_id)
                match = by_order[call_id] if call_id in by_order else _take(name, arguments)
                if match is None:
                    _unknown[name or "a tool"] += 1
                    continue
                _state["paired"] += 1
                route = [v for v in match["via"] + via if v]
                route = [v for i, v in enumerate(route) if v not in route[:i]]
                _append(PREFIX + match["name"], match["raw"], _jsonable(sees), LIMIT, "",
                        extra={"kind": "tool", "api": api, "via": route}, quiet=True)
    except Exception:                   # watching must never break the app
        pass


def _body_of(request: Any) -> Any:
    try:
        if str(getattr(request, "method", "POST")).upper() != "POST":
            return None
        kind = str(request.headers.get("content-type", ""))
        if kind and "json" not in kind:
            return None
        body = getattr(request, "content", None)
        return body if body is not None else getattr(request, "body", None)
    except Exception:                   # a body that is still being streamed cannot be read here
        return None


def _patch_httpx(module: Any) -> None:
    for name in ("Client", "AsyncClient"):
        cls = getattr(module, name, None)
        original = getattr(cls, "send", None)
        if original is None or getattr(original, "__canitknow__", False):
            continue
        if inspect.iscoroutinefunction(original):
            async def send(self: Any, request: Any, *args: Any, __original: Any = original, **kwargs: Any) -> Any:
                _sent(_body_of(request))
                return await __original(self, request, *args, **kwargs)
        else:
            def send(self: Any, request: Any, *args: Any, __original: Any = original, **kwargs: Any) -> Any:
                _sent(_body_of(request))
                return __original(self, request, *args, **kwargs)
        functools.update_wrapper(send, original)
        send.__canitknow__ = True       # type: ignore[attr-defined]
        cls.send = send


def _patch_requests(module: Any) -> None:
    cls = getattr(module, "Session", None)
    original = getattr(cls, "send", None)
    if original is None or getattr(original, "__canitknow__", False):
        return

    @functools.wraps(original)
    def send(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
        _sent(_body_of(request))
        return original(self, request, *args, **kwargs)

    send.__canitknow__ = True           # type: ignore[attr-defined]
    cls.send = send


def _patch_aiohttp(module: Any) -> None:
    cls = getattr(module, "ClientSession", None)
    original = getattr(cls, "_request", None)
    if original is None or getattr(original, "__canitknow__", False):
        return

    @functools.wraps(original)
    async def _request(self: Any, method: Any, url: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            if str(method).upper() == "POST":
                body = kwargs.get("json") if kwargs.get("json") is not None else kwargs.get("data")
                if isinstance(body, (Mapping, bytes, bytearray, str)):
                    _sent(body)
        except Exception:
            pass
        return await original(self, method, url, *args, **kwargs)

    _request.__canitknow__ = True       # type: ignore[attr-defined]
    cls._request = _request


def _patch_botocore(module: Any) -> None:
    """boto3 sends its requests with botocore, which uses none of the libraries above."""
    cls = getattr(module, "URLLib3Session", None)
    original = getattr(cls, "send", None)
    if original is None or getattr(original, "__canitknow__", False):
        return

    @functools.wraps(original)
    def send(self: Any, request: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            body = getattr(request, "body", None)
            if isinstance(body, (bytes, bytearray, str)):
                _sent(body)
        except Exception:
            pass
        return original(self, request, *args, **kwargs)

    send.__canitknow__ = True           # type: ignore[attr-defined]
    cls.send = send


# -------------------------------------------------------------- switching on ----

_TARGETS: dict = {"mcp.client.session": _patch_mcp, "httpx": _patch_httpx, "httpx2": _patch_httpx,
                  "requests": _patch_requests, "aiohttp": _patch_aiohttp, "botocore.httpsession": _patch_botocore}


class _WhenImported(importlib.abc.MetaPathFinder):
    """Patches a library at the moment the app imports it, so the order of imports does not matter."""

    def __init__(self) -> None:
        self.todo = dict(_TARGETS)

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        patch = self.todo.pop(name, None)
        if patch is None:
            return None
        try:
            spec = importlib.util.find_spec(name)
        except Exception:
            return None
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return None
        run = spec.loader.exec_module

        def exec_module(module: Any) -> None:
            run(module)
            try:
                patch(module)
            except Exception:
                pass

        try:
            spec.loader.exec_module = exec_module       # type: ignore[method-assign]
        except Exception:
            return None
        return spec


def install() -> None:
    """Start watching. Safe to call more than once. `import canitknow.auto` calls it for you."""
    with _lock:
        if _state["installed"]:
            return
        _state["installed"] = True
    finder = _WhenImported()
    for name, patch in _TARGETS.items():
        module = sys.modules.get(name)
        if module is not None:
            finder.todo.pop(name, None)
            try:
                patch(module)
            except Exception:
                pass
    sys.meta_path.insert(0, finder)
    atexit.register(_goodbye)


def clear() -> int:
    """Delete the tool recordings of earlier runs. Returns how many files were deleted."""
    folder = _folder()
    files = sorted(folder.glob("tool_*.jsonl")) if folder.is_dir() else []
    for path in files:
        try:
            path.unlink()
        except OSError:
            pass
    return len(files)


def summary() -> str:
    """One line about what was watched in this process."""
    paired, returned, unknown = _state["paired"], _state["returned"], sum(_unknown.values())
    if paired:
        line = (f"compared {paired} tool result{'s' if paired != 1 else ''} with what the model received. "
                "See what was lost: canitknow report")
    elif returned:
        line = (f"saw {returned} tool result{'s' if returned != 1 else ''}, but no request to a model that carried "
                "them. Requests are read in the Anthropic, OpenAI, Gemini and Bedrock Converse formats, sent with "
                "httpx, requests, aiohttp or boto3.")
    elif unknown:
        line = "no MCP tool was called."
    else:
        return "no tool was called during this run, so there is nothing to compare."
    if unknown:
        names = ", ".join(sorted(_unknown)[:5])
        line += (f" {unknown} result{'s' if unknown != 1 else ''} came from tools that are not MCP tools ({names}): "
                 "put @watch_tool on those functions to compare them too.")
    return line


def _goodbye() -> None:
    if _state["said_goodbye"] or _is_off() or not (_state["returned"] or _unknown):
        return
    _state["said_goodbye"] = True
    print("canitknow: " + summary(), file=sys.stderr)


def _reset() -> None:
    """For tests: forget what was seen so far."""
    with _lock:
        _waiting.clear()
        _recorded.clear()
        _unknown.clear()
        _state.update(returned=0, paired=0, said_goodbye=False, started=0)


if not _is_off():
    install()
