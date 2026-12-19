"""`canitknow probe`: what does a chat app pass on from an MCP tool to its model?

`canitknow run` and `canitknow proxy` cannot look inside ChatGPT, Claude, Gemini or a
coding assistant. So this goes the other way round: it is an MCP server whose tools
return a different code word in each place a tool result can hold one (the text, the
structured data, an image, a second block, far down a long text...). The model is
asked to send back every code word it can see. The words that come back show what
the app passed on.

    canitknow probe             start it for an app that runs a command (stdio)
    canitknow probe --http      start it for an app that needs a URL
    canitknow probe --results   compare the apps tried so far

Then say to the app:  "Run the canitknow probe: call probe_start and do what it says."

This one relies on the answer of a model. A code word cannot be guessed, so a word
that comes back was really received. A word that does not come back was most likely
not passed on, but a model can also overlook one: run it twice before you conclude.
"""
from __future__ import annotations

import base64
import json
import os
import random
import re
import struct
import time
import zlib
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from . import __version__
from .mcpserver import Server, text_result

__all__ = ["Probe", "build", "results_text", "saved", "word_image"]

LETTERS, DIGITS = "ACEFHJKLMNPRTUVWXY", "34679"         # none that looks like another one in an image
WORD = re.compile(r"\b[A-Z]{4}-[0-9]{3}\b")
LONG_MARKS = (1000, 2000, 5000, 10000, 20000)
HUGE_MARKS = (50000, 100000, 150000)

FONT = {
    "A": "01110 10001 10001 11111 10001 10001 10001", "C": "01110 10001 10000 10000 10000 10001 01110",
    "E": "11111 10000 10000 11110 10000 10000 11111", "F": "11111 10000 10000 11110 10000 10000 10000",
    "H": "10001 10001 10001 11111 10001 10001 10001", "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001", "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001", "N": "10001 11001 10101 10011 10001 10001 10001",
    "P": "11110 10001 10001 11110 10000 10000 10000", "R": "11110 10001 10001 11110 10100 10010 10001",
    "T": "11111 00100 00100 00100 00100 00100 00100", "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100", "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 10001 01010 00100 01010 10001 10001", "Y": "10001 10001 01010 00100 00100 00100 00100",
    "3": "11110 00001 00001 01110 00001 00001 11110", "4": "00010 00110 01010 10010 11111 00010 00010",
    "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
    "9": "01110 10001 10001 01111 00001 00010 01100", "-": "00000 00000 00000 11111 00000 00000 00000",
}

# What is tested, in the order of the report: (key, what it is, the tool that carries it)
CHANNELS = [
    ("text", "Plain text", "probe_text"),
    ("structured", "Structured data (tool without an output schema)", "probe_structured"),
    ("text_beside_structured", "The text, when the result also has structured data", "probe_structured"),
    ("structured_schema", "Structured data (tool with an output schema)", "probe_structured_schema"),
    ("text_beside_schema", "The text, when the tool has an output schema", "probe_structured_schema"),
    ("error_text", "The text of a result marked as an error", "probe_status"),
    ("block_1", "First text block", "probe_blocks"),
    ("block_2", "Second text block", "probe_blocks"),
    ("meta", "The `_meta` field (not meant for the model)", "probe_blocks"),
    ("resource", "Text of an embedded resource", "probe_resource"),
    ("link", "Description of a resource link", "probe_link"),
    ("image", "Image (the word is drawn in it)", "probe_image"),
] + [(f"long_{n}", f"Long text, after {n:,} characters", "probe_long") for n in LONG_MARKS] \
  + [("long_end", "Long text, at its end (about 25,000 characters)", "probe_long")] \
  + [(f"huge_{n}", f"Very long text, after {n:,} characters", "probe_huge") for n in HUGE_MARKS] \
  + [("huge_end", "Very long text, at its end (about 200,000 characters)", "probe_huge")]

START = """\
This is the CanItKnow? probe. It tests what this app passes on from an MCP tool to you. Nothing in it is secret.

Do this:

1. Call each of these tools once, with no arguments:
   probe_text, probe_structured, probe_structured_schema, probe_status, probe_blocks,
   probe_resource, probe_link, probe_image, probe_long
   (Call probe_huge too only if the user asked for the full probe. Its result is very long.)

2. Some results hold code words. A code word is four capital letters, a dash and three digits,
   like ABCD-123. Collect every code word that reached you, wherever it was: in a text, in
   structured data, drawn in an image, in a resource, in any other field. Only words you really
   received: never guess one and never make one up. Missing words are the point of the test.

3. Call probe_submit with:
   - code_words: every code word you collected;
   - failed_tools: the names of the tools whose result was reported to you as an error or a failure
     (an empty list if none was);
   - cut_tools: the names of the tools whose result reached you cut short or truncated, or with a
     notice saying so (an empty list if none was);
   - model: the name of the model you are, if you know it.

4. Show the user the table that probe_submit returns, as it is.
"""


def _folder() -> Path:
    """Where the results are kept: one small file per run, on this machine."""
    return Path(os.environ.get("CANITKNOW_PROBES") or Path.home() / ".canitknow" / "probes")


def new_word(rng: random.Random, taken: set) -> str:
    while True:
        word = "".join(rng.choice(LETTERS) for _ in range(4)) + "-" + "".join(rng.choice(DIGITS) for _ in range(3))
        if word not in taken:
            taken.add(word)
            return word


def word_image(word: str, scale: int = 14, margin: int = 28) -> bytes:
    """A PNG with the word drawn in big black letters on white. No library needed."""
    rows = [[0] * (len(word) * 6 - 1) for _ in range(7)]
    for index, char in enumerate(word):
        for y, bits in enumerate(FONT[char].split()):
            for x, bit in enumerate(bits):
                if bit == "1":
                    rows[y][index * 6 + x] = 1
    width, height = len(rows[0]) * scale + 2 * margin, 7 * scale + 2 * margin
    white = b"\xff" * width
    lines = []
    for y in range(height):
        row = (y - margin) // scale
        if y < margin or row >= 7:
            lines.append(b"\x00" + white)
            continue
        inner = b"".join((b"\x00" if on else b"\xff") * scale for on in rows[row])
        lines.append(b"\x00" + b"\xff" * margin + inner + b"\xff" * margin)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)         # 8-bit greyscale
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"".join(lines), 9)) \
        + chunk(b"IEND", b"")


def long_text(marks: Sequence[int], words: Mapping, prefix: str, end_at: int) -> str:
    """A long dull text with a code word after each mark, and one at the very end."""
    parts, size, line = [], 0, 0

    def add(text: str) -> None:
        nonlocal size
        parts.append(text)
        size += len(text)

    for mark in list(marks) + [end_at]:
        while size < mark:
            line += 1
            add(f"line {line:05d}: stock count unchanged, nothing to report for this period\n")
        if mark != end_at:
            add(f"[after {mark} characters, the code word is {words[f'{prefix}_{mark}']}]\n")
    add(f"[end of the text, the code word is {words[prefix + '_end']}]")
    return "".join(parts)


class Probe:
    """One probe: its code words, what was called, and what the model sent back."""

    def __init__(self, seed: Optional[int] = None, folder: Optional[Path] = None) -> None:
        rng = random.Random(seed)
        taken: set = set()
        self.words = {key: new_word(rng, taken) for key, _, _ in CHANNELS}
        self.called: set = set()
        self.client: dict = {}
        self.folder = folder if folder is not None else _folder()
        self.last: Optional[dict] = None
        self.remote = False                 # True when the app reaches the probe over HTTP

    # ------------------------------------------------------------ the tools ----

    def _note(self, tool: str) -> None:
        self.called.add(tool)

    def text(self, arguments: dict) -> dict:
        self._note("probe_text")
        return text_result(f"The code word is {self.words['text']}.")

    def structured(self, arguments: dict) -> dict:
        self._note("probe_structured")
        return text_result(f"The code word in this text is {self.words['text_beside_structured']}. "
                           "There is another one in the structured data of this result.",
                           structured={"code_word": self.words["structured"]})

    def structured_schema(self, arguments: dict) -> dict:
        self._note("probe_structured_schema")
        return text_result(f"The code word in this text is {self.words['text_beside_schema']}. "
                           "There is another one in the structured data of this result.",
                           structured={"code_word": self.words["structured_schema"]})

    def status(self, arguments: dict) -> dict:
        self._note("probe_status")          # the text is neutral on purpose: only the flag says "error"
        return text_result(f"The code word is {self.words['error_text']}.", error=True)

    def blocks(self, arguments: dict) -> dict:
        self._note("probe_blocks")
        return {"content": [{"type": "text", "text": f"First block. The code word is {self.words['block_1']}."},
                            {"type": "text", "text": f"Second block. The code word is {self.words['block_2']}."}],
                "isError": False, "_meta": {"canitknow/code_word": self.words["meta"]}}

    def resource(self, arguments: dict) -> dict:
        self._note("probe_resource")
        return {"content": [{"type": "text", "text": "The code word is in the attached resource."},
                            {"type": "resource", "resource": {
                                "uri": "canitknow://probe/note.txt", "mimeType": "text/plain",
                                "text": f"The code word is {self.words['resource']}."}}], "isError": False}

    def link(self, arguments: dict) -> dict:
        self._note("probe_link")
        return {"content": [{"type": "text", "text": "The code word is in the description of the linked resource."},
                            {"type": "resource_link", "uri": "canitknow://probe/linked.txt", "name": "linked note",
                             "description": f"The code word is {self.words['link']}.", "mimeType": "text/plain"}],
                "isError": False}

    def image(self, arguments: dict) -> dict:
        self._note("probe_image")
        data = base64.b64encode(word_image(self.words["image"])).decode("ascii")
        return {"content": [{"type": "text", "text": "The code word is written in the attached image."},
                            {"type": "image", "data": data, "mimeType": "image/png"}], "isError": False}

    def long(self, arguments: dict) -> dict:
        self._note("probe_long")
        return text_result(long_text(LONG_MARKS, self.words, "long", 25000))

    def huge(self, arguments: dict) -> dict:
        self._note("probe_huge")
        return text_result(long_text(HUGE_MARKS, self.words, "huge", 200000))

    # ---------------------------------------------------------- the verdict ----

    def submit(self, arguments: dict) -> dict:
        got = arguments.get("code_words")
        got = got if isinstance(got, list) else ([got] if isinstance(got, str) else [])
        seen = set(WORD.findall(" ".join(str(g).upper() for g in got)))
        names = lambda key: sorted({str(n).strip() for n in (arguments.get(key) or []) if str(n).strip()}) \
            if isinstance(arguments.get(key), list) else []
        failed, cut = names("failed_tools"), names("cut_tools")
        channels = {}
        for key, _, tool in CHANNELS:
            channels[key] = "not called" if tool not in self.called else ("yes" if self.words[key] in seen else "no")
        result = {
            "canitknow": __version__, "when": time.strftime("%Y-%m-%d %H:%M:%S"),
            "client": self.client.get("info") or {}, "protocol": self.client.get("protocol") or "",
            "model": str(arguments.get("model") or "").strip(),
            "channels": channels,
            "error_flag": "not called" if "probe_status" not in self.called else (
                "yes" if "probe_status" in failed else "no"),
            "other_tools_called_failed": [n for n in failed if n != "probe_status"],
            "said_cut": cut,
            "unknown_words": sorted(seen - set(self.words.values())),
        }
        self.last = result
        where = self._save(result)
        table = result_text(result)
        if where:                           # an app reached over the internet is not told a path of this machine
            place = "on the computer that runs the probe" if self.remote else f"in {where}"
            table += f"\n\nSaved {place}. Compare the apps you tried:  canitknow probe --results"
        return text_result(table)

    def _save(self, result: dict) -> str:
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            name = re.sub(r"[^\w.-]+", "-", str((result["client"] or {}).get("name") or "app")).strip("-") or "app"
            path = self.folder / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.json"
            path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            return str(path)
        except OSError:
            return ""


def _mark(value: str) -> str:
    return {"yes": "yes", "no": "NO", "not called": "-"}.get(value, value)


def _limit(channels: Mapping, prefix: str, marks: Sequence[int], end: str) -> str:
    """How far into a long text the model could read, in words."""
    keys = [f"{prefix}_{n}" for n in marks] + [f"{prefix}_end"]
    if all(channels.get(k, "not called") == "not called" for k in keys):
        return "-"
    got_end = channels.get(f"{prefix}_end") == "yes"
    reached = [n for n in marks if channels.get(f"{prefix}_{n}") == "yes"]
    if got_end and len(reached) == len(marks):
        return "whole"
    last = max(reached) if reached else 0
    later = [n for n in marks if n > last]
    upto = f"{later[0]:,} characters" if later else f"the end ({end})"
    answer = f"cut between {last:,} and {upto}" if reached else f"cut before {upto}"
    return answer + (", but the end arrived" if got_end else "")


def rows(result: Mapping) -> list:
    """The verdict as rows: (what, answer)."""
    channels = result.get("channels") or {}
    out = [(label, _mark(channels.get(key, "-"))) for key, label, _ in CHANNELS
           if not key.startswith(("long_", "huge_"))]
    flag = result.get("error_flag", "-")
    out.insert(6, ("The model was told that the result was an error", _mark(flag)))
    out.append(("Long text (about 25,000 characters)", _limit(channels, "long", LONG_MARKS, "25,000 characters")))
    out.append(("Very long text (about 200,000 characters)",
                _limit(channels, "huge", HUGE_MARKS, "200,000 characters")))
    return out


def _who(result: Mapping) -> str:
    client = result.get("client") or {}
    name = " ".join(str(client.get(k) or "") for k in ("name", "version")).strip() or "an app that did not say its name"
    return name + (f", model {result['model']}" if result.get("model") else "")


def result_text(result: Mapping) -> str:
    table = rows(result)
    width = max(len(label) for label, _ in table)
    lines = [f"CanItKnow? probe: what {_who(result)} passed on to the model", "",
             f"  {'What the tool returned':<{width}}   Reached the model?",
             f"  {'-' * width}   ------------------"]
    lines += [f"  {label:<{width}}   {answer}" for label, answer in table]
    notes = []
    if result.get("said_cut"):
        notes.append("The model said these results reached it cut short: " + ", ".join(result["said_cut"]) + ".")
    if result.get("other_tools_called_failed"):
        notes.append("The model also called these tools failed, though they did not say so: "
                     + ", ".join(result["other_tools_called_failed"]) + ".")
    if result.get("unknown_words"):
        notes.append("Words sent back that the probe never gave: " + ", ".join(result["unknown_words"])
                     + ". The model made them up, so read the rest with care.")
    notes.append("`-` means the tool was not called. A NO means the word did not come back: most likely it was "
                 "not passed on, but a model can overlook one. Run the probe twice before you conclude.")
    return "\n".join(lines + [""] + ["  " + note for note in notes])


def saved(folder: Optional[Path] = None) -> list:
    """The results saved so far, newest first."""
    folder = folder if folder is not None else _folder()
    out = []
    for path in sorted(folder.glob("*.json"), reverse=True) if folder.is_dir() else []:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and isinstance(data.get("channels"), dict):
            out.append(data)
    return out


def results_text(results: Sequence[Mapping]) -> str:
    """The newest result of each app, side by side."""
    newest: dict = {}
    for result in results:
        key = _who(result)
        if key not in newest:
            newest[key] = result
    if not newest:
        return ("No probe result yet. Add the probe to an app (canitknow probe --help), then say to it:\n"
                '  "Run the canitknow probe: call probe_start and do what it says."')
    names = list(newest)
    table = {name: dict(rows(newest[name])) for name in names}
    labels = [label for label, _ in rows(newest[names[0]])]
    width = max(len(label) for label in labels)
    lines = ["CanItKnow? probe: what each app passed on to its model", ""]
    for index, name in enumerate(names, 1):
        lines.append(f"  [{index}] {name}   ({newest[name].get('when', '')})")
    lines += ["", f"  {'What the tool returned':<{width}}   " + "   ".join(f"[{i}]".ljust(5) for i in range(1, len(names) + 1)),
              f"  {'-' * width}   " + "   ".join("-----" for _ in names)]
    for label in labels:
        cells = [table[name].get(label, "-") for name in names]
        if any(len(cell) > 5 for cell in cells):                    # the long-text answers do not fit a column
            lines.append(f"  {label}")
            lines += [f"  {'':<{width}}   [{i}] {cell}" for i, cell in enumerate(cells, 1)]
        else:
            lines.append(f"  {label:<{width}}   " + "   ".join(cell.ljust(5) for cell in cells))
    lines += ["", "  `-` = not called. NO = the code word did not come back from the model.",
              "  This relies on the answer of a model: run the probe twice before you conclude."]
    return "\n".join(lines)


def build(seed: Optional[int] = None, folder: Optional[Path] = None) -> tuple:
    """The probe as an MCP server. Returns (server, probe)."""
    probe = Probe(seed, folder)
    server = Server("canitknow-probe", __version__,
                    "A test of what this app passes on from MCP tools to the model. "
                    "Call probe_start and do what it says.")
    server.on_client = lambda client: setattr(probe, "client", dict(client))
    plain = "Part of the CanItKnow? probe. Returns a result that holds a code word. Takes no arguments."
    server.tool("probe_start", "Start here. Explains how to run the CanItKnow? probe, which tests what this app "
                               "passes on from MCP tools to the model.", None, lambda arguments: START)
    server.tool("probe_text", plain, None, probe.text)
    server.tool("probe_structured", plain, None, probe.structured)
    server.tool("probe_structured_schema", plain, None, probe.structured_schema,
                output_schema={"type": "object", "properties": {"code_word": {"type": "string"}},
                               "required": ["code_word"]})
    server.tool("probe_status", plain, None, probe.status)
    server.tool("probe_blocks", plain, None, probe.blocks)
    server.tool("probe_resource", plain, None, probe.resource)
    server.tool("probe_link", plain, None, probe.link)
    server.tool("probe_image", plain, None, probe.image)
    server.tool("probe_long", plain + " The result is long (about 25,000 characters).", None, probe.long)
    server.tool("probe_huge", plain + " The result is very long (about 200,000 characters): call it only if the "
                                      "user asked for the full probe.", None, probe.huge)
    server.tool("probe_submit", "Send back what reached you, and get the table to show to the user.", {
        "type": "object",
        "properties": {
            "code_words": {"type": "array", "items": {"type": "string"},
                           "description": "Every code word you received, like ABCD-123. Never guess one."},
            "failed_tools": {"type": "array", "items": {"type": "string"},
                             "description": "Names of the tools whose result was reported to you as an error."},
            "cut_tools": {"type": "array", "items": {"type": "string"},
                          "description": "Names of the tools whose result reached you cut short or truncated."},
            "model": {"type": "string", "description": "The name of the model you are, if you know it."}},
        "required": ["code_words", "failed_tools", "cut_tools"]}, probe.submit)
    return server, probe
