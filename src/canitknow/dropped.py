"""What a tool sent and the model never received.

Used on the recordings made by `canitknow run` and `import canitknow.auto`. Each
recorded call is a pair: what the tool returned, and the same result as it was
written into the request to the model. Four losses can be shown from one call,
with no need for a second call to compare with:

  error flag        the tool said "this is an error", the model was not told;
  structured data   fields of `structuredContent` that are nowhere in what was sent;
  attachment        an image, a sound or a file that was not sent;
  text              a text of the tool that is not in what was sent (replaced or removed).

A text that arrives shortened is found by the same code as for @watch (see traffic.py).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .core import _covers, _key
from .traffic import MIN_TEXT, _is_empty, _show, _show_values, _texts, _written_as, arrived

__all__ = ["Dropped", "find_dropped", "tools_text", "tools_for_agent"]

PREFIX = "tool "                   # recordings of tools are named "tool <name of the tool>"
HAS_FLAG = {"anthropic", "bedrock"}   # formats with a field that says "this result is an error"
API_NAMES = {"anthropic": "Anthropic format", "openai-chat": "OpenAI Chat Completions format",
             "openai-responses": "OpenAI Responses format", "gemini": "Gemini format",
             "bedrock": "Bedrock Converse format"}
ERROR_WORDS = re.compile(r"error|fail|exception|unable|cannot|can't|could not|couldn't|denied|invalid|not found|"
                         r"no such|does not exist|doesn't exist|missing|timed? ?out|unavailable|refused|forbidden|"
                         r"unauthori[sz]|rejected", re.I)
NOT_AN_ERROR = re.compile(r"is_?error\W{0,4}(false|none|null|0)\b", re.I)   # a dump of the result that says "no error"
ATTACH_WORDS = re.compile(r"\b(image|attachment|attached|picture|screenshot|audio|binary|embedded)\b", re.I)
# Where each format carries an image or a file so that the model can look at it. The same bytes written
# anywhere else (base64 inside a text or inside a JSON value) are only characters to the model.
MEDIA = {
    "anthropic": r'"type": "(?:image|document)"',
    "openai-chat": r'"type": "(?:image_url|input_image|input_audio|file)"',
    "openai-responses": r'"type": "(?:input_image|input_file|input_audio|audio)"',
    "gemini": r'"(?:inlineData|inline_data|fileData|file_data)": \{',
    "bedrock": r'"(?:image|document|video)": \{',
}
ATTACHED = {api: re.compile(pattern) for api, pattern in MEDIA.items()}
ATTACHED[""] = re.compile("|".join(MEDIA.values()))        # format not known: any of them


def _media_arrived(api: str, sees: Any, blob: str) -> bool:
    """Is there an image or a file in what the model received, in the place where its format looks for one?"""
    if api == "gemini" and isinstance(sees, Mapping):       # not inside `response`, which is plain JSON
        blob = json.dumps({k: v for k, v in sees.items() if k != "response"}, ensure_ascii=False)
    return bool(ATTACHED.get(api, ATTACHED[""]).search(blob))


@dataclass
class Dropped:
    """Something the tool sent that is not in what the model received."""
    what: str                     # "error flag", "everything", "text", "structured data" or "attachment"
    calls: int                    # calls where it was lost
    of: int                       # calls where the tool sent it
    fields: list = field(default_factory=list)   # structured fields, or kinds of attachment, most often first
    tool_said: Any = None         # an example: what the tool returned...
    model_got: Any = None         # ...and what the model was sent for it
    like_success: int = 0         # error flag: lost calls where the model saw exactly what it sees after a success
    unsaid: int = 0               # error flag: lost calls where the text has no word such as "error" either
    flag: bool = False            # error flag: does the format have a field for it?
    minor: bool = False           # worth knowing, but the model can still tell (does not fail the report)
    of_errors: list = field(default_factory=list)   # structured data: the fields that described an error

    def to_dict(self) -> dict:
        return {"what": self.what, "calls": self.calls, "of": self.of, "fields": self.fields,
                "tool_said": self.tool_said, "model_got": self.model_got,
                "like_success": self.like_success, "unsaid": self.unsaid, "minor": self.minor,
                "of_errors": self.of_errors}

    def lines(self) -> list:
        """The finding in plain sentences: a title, then details."""
        n, of = self.calls, self.of
        calls = lambda k: f"{k} call{'s' if k != 1 else ''}"
        if self.what == "error flag":
            results = lambda k: "1 result as an error" if k == 1 else f"{k} results as errors"
            some = lambda k: "" if of == 1 else (f"In {k} of them, " if k < n or n < of else "In all of them, ")
            start = lambda k, text: (some(k) + text) if some(k) else text[0].upper() + text[1:]
            if self.minor and self.what == "error flag":
                return ["The error flag did not reach the model, but the text still says that the tool failed.",
                        f"In {n} of {of} result{'s' if of != 1 else ''} marked as errors."]
            out = ["The model was not told that the tool failed."]
            if self.flag:
                reached = ("The error flag did not reach the model." if of == 1 or n == of and of == 1 else
                           f"The error flag reached the model in {of - n} of them.")
                out += [f"The tool marked {results(of)}. {reached}"]
                if self.unsaid:
                    out += [start(self.unsaid, "the text does not say so either.")]
            else:
                out += [f"The tool marked {results(of)}. " + start(n, "nothing the model received says so.")]
            if self.like_success:
                out += [start(self.like_success, "the model saw exactly what it sees after a success.")]
            return out
        if self.what == "everything":
            return ["The model received an empty result.", f"In {n} of {calls(of)}, the tool had returned something."]
        if self.what == "text":
            return ["A text from the tool did not reach the model.",
                    f"In {n} of {calls(of)}, the model was sent a different text, or none."]
        if self.what == "structured data":
            usual = [name for name in self.fields if name not in self.of_errors] or self.fields
            names = ", ".join(usual[:6]) + (f" +{len(usual) - 6} more" if len(usual) > 6 else "")
            out = [f"Structured data did not reach the model: {names}", f"In {n} of {calls(of)} that had it."]
            if self.of_errors:
                out += ["That includes the details of an error: " + ", ".join(self.of_errors[:6]) + "."]
            return out
        kinds = ", ".join(self.fields) or "attachment"
        if self.minor:
            return [f"The model cannot look at what the tool attached ({kinds}). The text only mentions it.",
                    f"In {n} of {calls(of)} that had one."]
        return [f"The model did not receive what the tool attached ({kinds}).", f"In {n} of {calls(of)} that had one."]


def _is_tool_result(raw: Any) -> bool:
    """The shape saved for MCP results: {"isError": ..., "text": ..., "structuredContent": ..., "attachments": ...}."""
    return isinstance(raw, Mapping) and isinstance(raw.get("isError"), bool) and isinstance(raw.get("text"), str)


def _content(sees: Any) -> Any:
    return {k: v for k, v in sees.items() if k not in ("is_error", "status")} if isinstance(sees, Mapping) else sees


def _told(sees: Any) -> bool:
    """Does what the model received say, in the way its format has for it, that the tool failed?"""
    if not isinstance(sees, Mapping):
        return False
    if sees.get("is_error") is True or sees.get("status") == "error":       # Anthropic, Bedrock Converse
        return True
    response = sees.get("response")                                         # Gemini: the key "error"
    return isinstance(response, Mapping) and "error" in response and "output" not in response


def _squeeze(text: str) -> str:
    """Without spaces, quotes and backslashes: the same data printed another way compares equal."""
    return re.sub(r'[\s\\"]+', "", text)


def _leaves(value: Any, prefix: str = "") -> Iterable:
    if isinstance(value, Mapping):
        for k, v in value.items():
            yield from _leaves(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _leaves(v, prefix + "[]")
    elif value is not None and value != "":
        yield prefix, value


def _leaf_arrived(path: str, value: Any, blob: str) -> bool:
    """Is the name of the field, or its value, somewhere in what the model received?"""
    name = path.replace("[]", "").rsplit(".", 1)[-1]
    if name and re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", blob):
        return True
    if isinstance(value, bool):
        return False
    text = value if isinstance(value, str) else json.dumps(value)
    return len(text) >= (4 if isinstance(value, str) else 3) and text in blob


def find_dropped(result: Any, pairs: Sequence, skipped: Sequence[str] = ()) -> None:
    """Fill `result.dropped` from pairs of (what the tool returned, what the model was sent)."""
    flag = result.api in HAS_FLAG
    after_success = {_key(sees) for raw, sees in pairs if _is_tool_result(raw) and not raw["isError"]}
    err = {"of": 0, "calls": 0, "unsaid": 0, "like": 0, "example": None}
    gone = {"of": 0, "calls": 0, "example": None}
    text = {"of": 0, "calls": 0, "example": None}
    data = {"of": 0, "calls": 0, "example": None, "fields": Counter(), "errors": Counter()}
    files = {"of": 0, "calls": 0, "example": None, "fields": Counter()}
    named = {"of": 0, "calls": 0, "example": None, "fields": Counter()}     # only mentioned in the text

    for raw, sees in pairs:
        if not _is_tool_result(raw):
            continue
        texts = [t for _, t in _texts(sees)]
        blob = "\n".join(texts) + "\n" + json.dumps(sees, ensure_ascii=False)
        example = (raw, sees)

        if raw["isError"] and not _covers(skipped, "isError"):
            err["of"] += 1
            told = _told(sees)
            said = bool(ERROR_WORDS.search(NOT_AN_ERROR.sub("", "\n".join(texts))))
            same = _key(sees) in after_success
            if not told and (flag or same or not said):
                err["calls"] += 1
                err["unsaid"] += not said
                err["like"] += same
                if err["example"] is None or (same and not err["example"][2]):
                    err["example"] = (raw, sees, same)

        structured = raw.get("structuredContent")
        attachments = raw.get("attachments") or []
        if (raw["text"].strip() or structured or attachments):
            gone["of"] += 1
            if _is_empty(_content(sees)):
                gone["calls"] += 1
                gone["example"] = gone["example"] or example
                continue

        missing = []
        if structured and not _covers(skipped, "structuredContent"):
            leaves = [(p, v) for p, v in _leaves(structured)
                      if not _covers(skipped, "structuredContent." + p.replace("[]", ""))
                      and not (isinstance(v, str) and len(v) >= 4 and v.strip() in raw["text"])]
            if leaves:
                data["of"] += 1
                missing = sorted({p for p, v in leaves if not _leaf_arrived(p, v, blob)})
                if missing:
                    data["calls"] += 1
                    data["fields"].update(missing)
                    if raw["isError"]:
                        data["errors"].update(missing)
                    data["example"] = data["example"] or example

        if attachments and not _covers(skipped, "attachments"):
            files["of"] += 1
            named["of"] += 1
            mentioned = bool(ATTACH_WORDS.search("\n".join(texts).replace(raw["text"].strip() or "\0", "")))
            lost = []
            for item in attachments:
                if not isinstance(item, Mapping):
                    continue
                inner = str(item.get("text") or "")
                there = ((bool(inner) and inner[:60] in blob) or (bool(item.get("uri")) and str(item["uri"]) in blob)
                         or (not inner and _media_arrived(result.api, sees, blob)))
                if not there:
                    lost.append(str(item.get("type") or "attachment"))
            if lost:
                where = named if mentioned else files
                where["calls"] += 1
                where["fields"].update(set(lost))
                where["example"] = where["example"] or example

        full = raw["text"].strip()
        if full and not _covers(skipped, "text"):
            text["of"] += 1
            if len(full) >= MIN_TEXT:
                how = arrived(full, texts)[0]
            else:
                how = "whole" if any(form in blob for form in _written_as(full)) else "no"
            if how == "no" and _squeeze(full) in _squeeze(blob):
                how = "whole"                           # the same data, printed another way
            if how == "no" and structured and not missing:
                try:
                    how = "whole" if json.loads(full) == structured else how    # a copy of the structured data
                except ValueError:
                    pass
            if how == "no":
                text["calls"] += 1
                text["example"] = text["example"] or example

    out = []
    if err["calls"]:
        raw, sees, _ = err["example"]
        out.append(Dropped("error flag", err["calls"], err["of"], [], raw, sees, err["like"], err["unsaid"], flag,
                           minor=not err["unsaid"] and not err["like"]))
    for what, found in (("everything", gone), ("text", text), ("structured data", data), ("attachment", files)):
        if found["calls"]:
            raw, sees = found["example"]
            names = [name for name, _ in found.get("fields", Counter()).most_common()]
            said = raw.get("structuredContent") if what == "structured data" else (
                raw.get("attachments") if what == "attachment" else raw)
            out.append(Dropped(what, found["calls"], found["of"], names, said, sees,
                               of_errors=[name for name, _ in found.get("errors", Counter()).most_common()]))
    if named["calls"]:
        raw, sees = named["example"]
        out.append(Dropped("attachment", named["calls"], named["of"],
                           [name for name, _ in named["fields"].most_common()], raw.get("attachments"), sees, minor=True))
    result.dropped = out

    # What is said here is not said a second time as "changed while the model saw the same thing".
    covered = {"error flag": "isError", "structured data": "structuredContent", "attachment": "attachments",
               "text": "text", "everything": "text"}
    names = {covered[d.what] for d in out if not d.minor}
    result.hidden = [h for h in result.hidden
                     if not any(h.field == n or h.field.startswith(n + ".") for n in names)]


# ----------------------------------------------------------------- showing ----

def _line(text: str) -> str:
    """On one line: a line break inside a text is shown as ⏎."""
    return re.sub(r"\s*\r?\n\s*", " ⏎ ", text)


def _tool(traffic: Any) -> str:
    return traffic.name[len(PREFIX):] if traffic.name.startswith(PREFIX) else traffic.name


def _calls(n: int) -> str:
    return f"{n} call{'s' if n != 1 else ''}"


def _route(results: Sequence) -> str:
    apis = sorted({API_NAMES.get(r.api, r.api) for r in results if r.api})
    via = []
    for r in results:
        via += [v for v in r.via if v not in via]
    parts = []
    if apis:
        parts.append(" and ".join(apis))
    if via:
        parts.append("through " + ", ".join(via[:5]))
    return ", ".join(parts)


def tools_text(results: Sequence) -> str:
    """One report for all the tools that were watched."""
    results = list(results)
    total = sum(r.calls for r in results)
    bad = [r for r in results if not r.ok or r.dropped]
    good = [r for r in results if r.ok and not r.dropped]
    failing = [r for r in results if not r.ok]
    tools = f"{len(results)} tool{'s' if len(results) != 1 else ''}"
    if failing:
        lines = [f"CanItKnow?  ✗ {len(failing)} of {tools} lost information on the way to the model"]
    else:
        notes = sum(1 for r in results for d in r.dropped if d.minor)
        lines = [f"CanItKnow?  ✓ Nothing {'important ' if notes else ''}was lost on the way to the model   ({tools}"
                 + (f", {notes} note{'s' if notes != 1 else ''})" if notes else ")")]
    route = _route(results)
    lines += ["", f"  Watched {total} tool result{'s' if total != 1 else ''}, from the tool to the request "
                  f"sent to the model."]
    if route:
        lines += [f"  ({route[0].upper() + route[1:]}.)"]

    for r in bad:
        lines += ["", f"  {_tool(r)}   ({_calls(r.calls)})"]
        for d in r.dropped:
            title, *details = d.lines()
            lines += [f"      {'·' if d.minor else '✗'} {title}"] + [f"          {text}" for text in details]
            if d.what in ("error flag", "text", "everything") and not d.minor:
                lines += [f"              the tool said    {_show(d.tool_said, 110)}",
                          f"              the model got    {_show(d.model_got, 110)}"]
        for c in r.cut:
            at = f" at {c.at} characters" if c.at else ""
            lines += [f"      ✗ The result was cut short{at}, with nothing to say so.",
                      f"          In {c.calls} of {_calls(c.of)}.",
                      f"              the model saw    …{_line(c.kept)}",
                      f"              it never saw     {_line(c.removed)}…"]
            if c.mattered:
                lines += [f"          In {c.mattered}, what was left looked exactly like a different result."]
        for h in r.hidden[:4]:
            shown = _show_values(h.seen_with[:3])
            values = ", ".join(f"{text} in {_calls(c)}" for text, (_, c) in zip(shown, h.seen_with))
            lines += [f"      ✗ {h.field} changed while the model saw exactly the same thing.",
                      f"          It was {values}.",
                      f"              the model got    {_show(h.sees, 110)}"]
    if good:
        names = ", ".join(_tool(r) for r in good[:8]) + (f" +{len(good) - 8} more" if len(good) > 8 else "")
        lines += ["", f"  ✓ Nothing lost: {names}   ({_calls(sum(r.calls for r in good))})"]
    if failing:
        first = failing[0]
        serious = [d for d in first.dropped if not d.minor]
        field_name = {"error flag": "isError", "structured data": "structuredContent", "attachment": "attachments",
                      "text": "text", "everything": "text"}.get(serious[0].what) if serious else (
            "text" if first.cut else first.hidden[0].field)
        lines += ["", "  What now",
                  "      The loss happens in the code that turns a tool result into a message for the",
                  "      model. That is usually your agent framework, or its settings. Fix it there,",
                  "      then run again. `canitknow run` starts from fresh recordings each time.",
                  "",
                  f"      Does not matter?         canitknow ignore {field_name}",
                  "      Using a coding agent?    canitknow report --for-agent",
                  "      Want to share this?      canitknow report --html"]
    lines += ["", "  Based on the tool calls made during the run. Other calls can show more."]
    return "\n".join(lines)


def tools_for_agent(results: Sequence) -> str:
    """The findings as instructions you can paste into a coding agent."""
    results = list(results)
    bad = [r for r in results if not r.ok]
    total = sum(r.calls for r in results)
    route = _route(results)
    out = ["# Fix information lost between our tools and the model", "",
           f"CanItKnow watched {total} tool results in our agent, from the moment the tool returned them to the "
           "request that was sent to the model, and compared the two."
           + (f" The model is called in the {route}." if route else ""), "", "## Findings", ""]
    if not bad:
        return "\n".join(out + ["Nothing was lost. No change is needed."])
    n = 0
    kinds = set()
    for r in bad:
        for d in r.dropped:
            if d.minor:
                continue
            n += 1
            kinds.add(d.what)
            title, *details = d.lines()
            out += [f"{n}. **Tool `{_tool(r)}`: {title}** {' '.join(details)}"]
            if d.what in ("error flag", "text", "everything"):
                out += [f"   - The tool returned: `{_show(d.tool_said, 300)}`",
                        f"   - The model was sent: `{_show(d.model_got, 300)}`"]
        for c in r.cut:
            n += 1
            kinds.add("cut")
            at = f" at {c.at} characters" if c.at else ""
            out += [f"{n}. **Tool `{_tool(r)}`: the result is cut short{at} with no marker** in {c.calls} of "
                    f"{c.of} calls. Example of text the model never saw: `{_line(c.removed)}`."]
        for h in r.hidden:
            n += 1
            kinds.add("hidden")
            values = ", ".join(f"`{_show(v)}` ({c} calls)" for v, c in h.seen_with[:5])
            out += [f"{n}. **Tool `{_tool(r)}`: `{h.field}` is hidden.** It was {values} while the model was sent "
                    f"exactly the same thing: `{_show(h.sees, 200)}`."]
    out += ["", "## What to do", "",
            "1. Find the code that turns a tool result into the message sent to the model. It is in our own code, "
            "or in the agent framework we use (look for an option before patching anything)."]
    step = 1
    advice = {
        "error flag": "When the tool result has `isError: true`, tell the model. In the Anthropic format, set "
                      "`\"is_error\": true` on the `tool_result` block. In the Bedrock Converse format, set "
                      "`\"status\": \"error\"`. In the Gemini format, put the result under the key `error` of the "
                      "response. In the OpenAI formats there is no such field: start the text with a clear word "
                      "such as `ERROR:`.",
        "everything": "Never send an empty result. If the tool returned nothing, say so in words.",
        "text": "Send the text the tool returned. If it must be replaced, keep what the model needs to decide.",
        "structured data": "Include the `structuredContent` of the result in what the model receives, for example as "
                           "JSON text after the normal text. If a field is not needed, leave it out on purpose.",
        "attachment": "Pass images and files on in the format the model accepts, or say in the text that an "
                      "attachment exists and was not passed on.",
        "cut": "Raise the limit, or end the text with a marker that says how much was left out, for example "
               "`[cut: 380 more characters]`. Keep the end of the text if that is where errors are printed.",
        "hidden": "Make the value visible in what the model receives.",
    }
    for kind in ("error flag", "everything", "text", "structured data", "attachment", "cut", "hidden"):
        if kind in kinds:
            step += 1
            out += [f"{step}. {advice[kind]}"]
    out += [f"{step + 1}. If one of the findings cannot change the right answer for the user, do not fix it: "
            "run `canitknow ignore FIELD` (for example `canitknow ignore structuredContent.took_ms`). "
            "If you are not sure, ask me.",
            "", "## How to check", "",
            "1. Run the agent again under `canitknow run` (the same command as before), so the tools are called.",
            "2. Run `canitknow report`. It must exit with code 0 and say that nothing was lost."]
    return "\n".join(out)


def demo_tools() -> list:
    """Made-up tool traffic for `canitknow run --demo`: a careless agent in front of a shop back office."""
    from .traffic import Recording
    log = "\n".join(f"10:{n:02d} INFO payments: batch {n} processed, 40 payments, all accepted" for n in range(30))
    log += "\n10:30 FATAL payments: card processor rejected batch 30, 40 payments NOT taken"
    result = lambda text, error=False, **more: dict({"isError": error, "text": text}, **more)
    sent = lambda raw: {"content": raw["text"][:500]}
    orders = [result("Found 2 orders for ada.", structuredContent={"total": 2, "has_more": False}),
              result("No orders found.", structuredContent={"total": 0, "has_more": False}),
              result("No orders found.", True, structuredContent={"error": {"code": "DB_TIMEOUT", "retryable": True}}),
              result("Found 20 orders for acme.", structuredContent={"total": 57, "has_more": True})]
    invoices = [result("Invoice for ACME Ltd.", structuredContent={"amount_due": 1250.0, "status": "overdue"}),
                result("Invoice for ACME Ltd.", structuredContent={"amount_due": 310.0, "status": "paid"})]
    charts = [result("Sales chart for March.", attachments=[{"type": "image", "mimeType": "image/png", "size": 48120}])]
    times = [result("2026-03-09T10:31:00Z"), result("2026-03-09T10:32:10Z")]
    made = [("find_orders", orders), ("get_invoice", invoices), ("read_log", [result(log), result(log)]),
            ("sales_chart", charts), ("server_time", times)]
    return [Recording(PREFIX + name, "", [(raw, sent(raw)) for raw in raws], kind="tool", api="anthropic")
            for name, raws in made]
