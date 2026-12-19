"""`canitknow mcp`: the report as an MCP server, so a coding agent can read it and fix what it finds.

Add it to Claude Code, Codex, Gemini CLI, Cursor or any other MCP client:

    command: canitknow        arguments: mcp

The agent then has four tools: how to run the check, the report, the report written
as instructions, and a way to remember fields that do not matter.
"""
from __future__ import annotations

import json
import os
import threading
from typing import Any

from . import __version__
from .core import CaseError
from .mcpserver import Server, text_result

HOW_TO = """\
CanItKnow? compares what an agent's tools returned with what the model was really sent.
It finds error flags, structured data, images and text that got lost in between.

To check an agent in this project:

1. Run it in a terminal so that its tools are called.
   - Python:        canitknow run path/to/agent.py   (instead of: python path/to/agent.py)
   - any language:  start `canitknow proxy`, then start the agent with its model URL pointed
                    at the proxy and its MCP servers wrapped (the proxy prints the exact lines).
2. Call the tool `canitknow_report` to read what was lost.
3. Call `canitknow_fix_instructions` and follow them.
4. Run the agent again and call `canitknow_report`: it must say that nothing was lost.

A finding that cannot change the right answer for the user is not a bug: use `canitknow_ignore`.
If you are not sure, ask the user.
"""

FOLDER = {"type": "object", "properties": {"project_folder": {
    "type": "string", "description": "The folder the agent was run from. Leave out to use the folder this "
                                     "server was started in."}}}
_lock = threading.Lock()


def _in_folder(arguments: dict) -> None:
    folder = str(arguments.get("project_folder") or "").strip()
    if folder:
        if not os.path.isdir(folder):
            raise CaseError(f"there is no folder {folder!r}")
        os.chdir(folder)


def _results(arguments: dict) -> list:
    from .cli import _config
    from .traffic import find_hidden, load_recordings
    _in_folder(arguments)
    recordings = [r for r in load_recordings() if r.calls]
    if not recordings:
        raise CaseError(f"no recorded calls in {os.path.join(os.getcwd(), '.canitknow')}. Run the agent first: "
                        "call canitknow_how_to to see how.")
    ignore = _config().get("ignore", [])
    return [find_hidden(r, ignore=ignore) for r in recordings]


def _safely(fn: Any) -> Any:
    def call(arguments: dict) -> Any:
        with _lock:
            try:
                return fn(arguments)
            except CaseError as exc:
                return text_result(f"canitknow: {exc}", error=True)
    return call


def _report(arguments: dict) -> dict:
    from .cli import _text_of
    results = _results(arguments)
    lost = [r.name for r in results if not r.ok]
    summary = {"nothing_lost": not lost, "checked": len(results), "with_losses": lost,
               "calls": sum(r.calls for r in results)}
    # Everything is in the text. The structured part repeats the verdict for clients that read it.
    return text_result(_text_of(results) + "\n\nSummary: " + json.dumps(summary), structured=summary)


def _fix(arguments: dict) -> dict:
    from .cli import _for_agent
    return text_result(_for_agent(_results(arguments)))


def _ignore(arguments: dict) -> dict:
    from .cli import CONFIG, _config
    _in_folder(arguments)
    field = str(arguments.get("field") or "").strip()
    data = _config()
    kept = list(data.get("ignore", []))
    if not field:
        return text_result(f"Left out of the report: {', '.join(kept) or 'nothing yet'}")
    if field not in kept:
        kept.append(field)
    data["ignore"] = kept
    with open(CONFIG, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return text_result(f"Saved in {os.path.abspath(CONFIG)}. The report now leaves out: {', '.join(kept)}")


def build() -> Server:
    server = Server("canitknow", __version__,
                    "Checks what an agent's tools returned that the model never received. "
                    "Start with the tool canitknow_how_to.")
    server.tool("canitknow_how_to", "How to check an agent with CanItKnow?, step by step. Call this first.",
                None, lambda arguments: HOW_TO)
    server.tool("canitknow_report",
                "What the tools of the agent returned and the model never received (error flags, structured data, "
                "images, text cut short), from the last run under `canitknow run` or `canitknow proxy`.",
                FOLDER, _safely(_report),
                output_schema={"type": "object", "properties": {
                    "nothing_lost": {"type": "boolean"}, "checked": {"type": "integer"},
                    "with_losses": {"type": "array", "items": {"type": "string"}}, "calls": {"type": "integer"}}})
    server.tool("canitknow_fix_instructions",
                "The same findings written as instructions: where the loss happens, what to change, how to check.",
                FOLDER, _safely(_fix))
    server.tool("canitknow_ignore",
                "Remember that a field does not matter (an ID, a duration), so the report leaves it out. "
                "With no field: list what is left out.",
                {"type": "object", "properties": dict(FOLDER["properties"], field={
                    "type": "string", "description": "For example structuredContent.took_ms"})},
                _safely(_ignore))
    return server
