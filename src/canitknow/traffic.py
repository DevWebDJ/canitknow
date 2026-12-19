"""No examples to write: watch your real traffic.

    from canitknow import watch

    @watch
    def to_agent_input(result):
        return {"text": result["text"]}

Run your app as usual. Every call is saved to the folder `.canitknow/` on this
machine. Then:

    canitknow report

lists the fields that changed while the agent saw exactly the same thing.

Recording never raises, never changes what your function returns, stops after
5,000 calls per function, and is switched off by the environment variable
CANITKNOW=off. When you edit the function, the old calls are dropped and
recording starts fresh, so a report never mixes two versions of your code. The recordings hold real data from your app: the folder is
excluded from git automatically, and `redact=[...]` hides fields you name.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import re
import sys
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from .core import WHOLE, CaseError, _covers, _field_list, _id_like, _jsonable, _key, flatten

__all__ = ["watch", "record", "find_hidden", "load_recordings", "assert_nothing_hidden",
           "Hidden", "Cut", "Traffic", "Recording"]

FOLDER = ".canitknow"
LIMIT = 5000
MIN_TEXT = 20          # shorter texts are not checked for being cut
TOLD = re.compile(r"truncat|omitted|partial|clipped|remaining|has_more|more_|is_cut|was_cut", re.I)
SAID = re.compile(r"truncat|omitted|clipped|shorten|elided|skipped|remaining|too long|\bcut\b|\bmore\b|\.\.\.|…", re.I)
MARKER = 200           # how far after a cut a note such as "[cut: 380 more characters]" is looked for
OFF_WORDS = {"0", "off", "false", "no"}
_lock = threading.Lock()
_files: dict[str, dict] = {}        # path -> {"count": calls already in the file}


# -------------------------------------------------------------- recording ----

def _is_off() -> bool:
    return os.environ.get("CANITKNOW", "").strip().lower() in OFF_WORDS


def _folder() -> Path:
    return Path(os.environ.get("CANITKNOW_DIR") or FOLDER)


def _redacted(value: Any, names: Sequence[str], prefix: str = "") -> Any:
    """Replace the named fields by a short fingerprint: private, but equal values stay equal."""
    if not names or not isinstance(value, Mapping):
        return value
    out = {}
    for k, v in value.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        if path in names:
            out[k] = "<redacted " + hashlib.sha256(_key(v).encode("utf-8")).hexdigest()[:8] + ">"
        else:
            out[k] = _redacted(v, names, path)
    return out


def record(name: str, situation: Any, sees: Any, *, redact: Sequence[str] = (),
           limit: int = LIMIT, function: str = "") -> None:
    """Save one call by hand: what your system knew, and what the agent saw.

    Use it when a decorator does not fit. It never raises.
    """
    if _is_off():
        return
    try:
        _append(str(name), _redacted(_jsonable(situation), list(redact)), _jsonable(sees), limit, function)
    except Exception:       # recording must never break the app it watches
        pass


def _append(name: str, situation: Any, sees: Any, limit: int, function: str, version: str = "",
            extra: Optional[Mapping] = None, quiet: bool = False) -> None:
    folder = _folder()
    path = folder / ((re.sub(r"[^\w.-]+", "_", name).strip("_") or "calls") + ".jsonl")
    with _lock:
        state = _files.get(str(path))
        if state is None:
            folder.mkdir(parents=True, exist_ok=True)
            ignore_file = folder / ".gitignore"
            if not ignore_file.exists():
                ignore_file.write_text("# real data from your app: keep it out of git\n*\n", encoding="utf-8")
            count, restarted = 0, False
            if path.exists():
                with path.open(encoding="utf-8") as existing:
                    first = existing.readline()
                    count = sum(1 for _ in existing)
                try:
                    saved = json.loads(first).get("version", "")
                except (ValueError, AttributeError):
                    saved = ""
                if version and saved != version:        # the function was edited: old calls would mislead
                    path.unlink()
                    count, restarted = 0, True
            if not path.exists():
                header = {"canitknow": 1, "name": name, "function": function, "version": version}
                header.update(extra or {})
                path.write_text(json.dumps(header, ensure_ascii=False) + "\n", encoding="utf-8")
            if restarted:
                print(f"canitknow: {name} has changed since the last recording, so the old calls "
                      "were dropped.", file=sys.stderr)
            state = _files[str(path)] = {"count": count}
            if count < limit and not quiet:
                print(f"canitknow: recording calls to {name} in {folder}{os.sep} "
                      "(set CANITKNOW=off to stop). See them with: canitknow report", file=sys.stderr)
        if state["count"] >= limit:
            return
        with path.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"in": situation, "out": sees}, ensure_ascii=False) + "\n")
        state["count"] += 1


def watch(fn: Any = None, *, name: Optional[str] = None, redact: Sequence[str] = (),
          limit: int = LIMIT) -> Any:
    """Decorator: remember what goes into your function and what the agent sees.

        @watch
        def to_agent_input(result): ...

        @watch(name="tool results", redact=["customer.email"])
        def to_agent_input(result): ...

    Works on plain and async functions. Your function runs exactly as before.
    """
    if fn is None or isinstance(fn, str):
        label = fn if isinstance(fn, str) else name
        return lambda real: watch(real, name=label, redact=redact, limit=limit)
    if not callable(fn):
        raise CaseError("watch goes on a function: put @watch on the line above its `def`.")
    hidden = _field_list(redact, "redact")
    label = name or getattr(fn, "__name__", "calls")
    spec = f"{getattr(fn, '__module__', '')}:{getattr(fn, '__qualname__', label)}"
    if "<locals>" in spec or "<lambda>" in spec:
        spec = ""                       # cannot be imported by name later
    try:
        version = hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()[:12]
    except (OSError, TypeError):
        version = ""                    # no source to look at: recordings are never dropped
    try:
        signature: Optional[inspect.Signature] = inspect.signature(fn)
    except (TypeError, ValueError):
        signature = None

    def situation_of(args: tuple, kwargs: dict) -> Any:
        """A snapshot of the input, taken before the function can change it."""
        try:
            named = dict(signature.bind(*args, **kwargs).arguments) if signature else None
        except TypeError:
            named = None
        if named is None:
            named = {f"arg{i}": a for i, a in enumerate(args, 1)}
            named.update(kwargs)
        for own in ("self", "cls"):
            named.pop(own, None)
        value = next(iter(named.values())) if len(named) == 1 else named
        return _redacted(_jsonable(value), hidden)

    def before(args: tuple, kwargs: dict) -> Any:
        if _is_off():
            return _is_off
        try:
            return situation_of(args, kwargs)
        except Exception:
            return _is_off

    def after(situation: Any, result: Any) -> None:
        if situation is _is_off:
            return
        try:
            _append(label, situation, _jsonable(result), limit, spec, version)
        except Exception:
            pass

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def watched(*args: Any, **kwargs: Any) -> Any:
            situation = before(args, kwargs)
            result = await fn(*args, **kwargs)
            after(situation, result)
            return result
    else:
        @functools.wraps(fn)
        def watched(*args: Any, **kwargs: Any) -> Any:
            situation = before(args, kwargs)
            result = fn(*args, **kwargs)
            after(situation, result)
            return result
    watched.__canitknow_watched__ = True        # type: ignore[attr-defined]
    return watched


# ---------------------------------------------------------------- reading ----

@dataclass
class Recording:
    name: str
    function: str                 # "module:function", or "" when unknown
    calls: list                   # [(situation, sees)]
    path: str = ""
    kind: str = ""                # "tool" when recorded by `canitknow run` / canitknow.auto
    api: str = ""                 # for tools: the format the model was sent ("anthropic", "openai", ...)
    via: list = field(default_factory=list)    # for tools: the packages the result travelled through


def load_recordings(*paths: str) -> list[Recording]:
    """Read recordings. With no path: every recording in the `.canitknow` folder."""
    files = [Path(p) for p in paths]
    if not files:
        folder = _folder()
        files = sorted(folder.glob("*.jsonl")) if folder.is_dir() else []
    out = []
    for path in files:
        if path.is_dir():
            out.extend(load_recordings(*[str(p) for p in sorted(path.glob("*.jsonl"))]))
            continue
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except OSError as exc:
            raise CaseError(f"cannot read {path}: {exc.strerror or exc}") from exc
        except UnicodeDecodeError:
            raise CaseError(f"{path}: this is not a CanItKnow recording") from None
        recording = Recording(path.stem, "", [], str(path))
        for line in lines:
            try:
                item = json.loads(line)
            except ValueError:
                continue                # a half-written last line: skip it
            if not isinstance(item, dict):
                continue
            if "canitknow" in item:
                recording.name = str(item.get("name") or recording.name)
                recording.function = str(item.get("function") or "")
                recording.kind = str(item.get("kind") or "")
                recording.api = str(item.get("api") or "")
                via = item.get("via")
                recording.via = [str(v) for v in via] if isinstance(via, list) else []
            elif "in" in item and "out" in item:
                recording.calls.append((item["in"], item["out"]))
        out.append(recording)
    return out


# -------------------------------------------------------------- analysing ----

@dataclass
class Hidden:
    """A field that changed while the agent saw exactly the same thing."""
    field: str
    values: int                   # how many different values it took overall
    calls: int                    # calls where the agent could not see which value it had
    sees: Any                     # an example: what the agent saw...
    seen_with: list               # ...and [(value, number of calls)] behind that one input
    noise: bool = False           # looks like an ID, a timestamp or a counter
    same_as: list = field(default_factory=list)   # other fields that changed in exactly the same calls


@dataclass
class Cut:
    """A text that reached the agent shortened, with nothing to say it was shortened."""
    field: str                    # the field of your data that was cut
    calls: int                    # calls where it was cut
    of: int                       # calls where the agent got this text at all
    at: Optional[int]             # the length it was cut at, when the cuts share one
    kept: str                     # an example: the end of what the agent saw...
    removed: str                  # ...and the start of what it never saw
    mattered: int = 0             # cut calls where what was left looked like a different result
    same_as: list = field(default_factory=list)   # other fields holding the same text


@dataclass
class Traffic:
    name: str
    function: str
    calls: int
    outputs: int                  # how many different inputs the agent saw
    hidden: list = field(default_factory=list)       # worth a look, most telling first
    noise: list = field(default_factory=list)        # hidden too, but probably unimportant
    visible: list = field(default_factory=list)      # fields the agent can always tell apart
    cut: list = field(default_factory=list)          # texts shortened without telling the agent
    empty: int = 0                                   # calls where the agent received nothing at all
    kept: Optional[float] = None                     # how much of the data reaches the agent, by size (0.0 to 1.0)
    dropped: list = field(default_factory=list)      # for tools: what the tool sent and the model never received
    kind: str = ""                                   # "tool" when recorded by `canitknow run` / canitknow.auto
    api: str = ""                                    # for tools: the format the model was sent
    via: list = field(default_factory=list)          # for tools: the packages the result travelled through
    _examples: dict = field(default_factory=dict, repr=False)

    @property
    def ok(self) -> bool:
        """True when nothing worth a look was hidden or cut."""
        return not self.hidden and not self.cut and not any(not d.minor for d in self.dropped)

    def to_cases(self, field_name: str, limit: int = 6) -> list[dict]:
        """Real calls where `field_name` was hidden, as cases for check() and assert_can_know()."""
        if field_name not in self._examples:
            known = [h.field for h in self.hidden + self.noise]
            raise CaseError(f"{field_name!r} was not hidden in this traffic. Hidden fields: {known}")
        return [{"name": f"{field_name} = {_show(value)}", "situation": situation,
                 "decision": f"{field_name} is {_show(value)}"}
                for value, situation in self._examples[field_name][:limit]]

    def to_dict(self) -> dict:
        def one(h: Hidden) -> dict:
            return {"field": h.field, "same_as": h.same_as, "values": h.values, "calls": h.calls,
                    "sees": h.sees, "seen_with": [{"value": v, "calls": n} for v, n in h.seen_with]}
        return {"name": self.name, "function": self.function, "calls": self.calls,
                "outputs": self.outputs, "ok": self.ok, "hidden": [one(h) for h in self.hidden],
                "noise": [one(h) for h in self.noise], "visible": self.visible,
                "cut": [{"field": c.field, "same_as": c.same_as, "calls": c.calls, "of": c.of, "at": c.at, "kept": c.kept,
                         "removed": c.removed, "mattered": c.mattered} for c in self.cut],
                "empty": self.empty, "kept": None if self.kept is None else round(self.kept, 4),
                "kind": self.kind, "api": self.api, "via": self.via,
                "dropped": [d.to_dict() for d in self.dropped]}

    def for_agent(self) -> str:
        """The findings as instructions you can paste into a coding agent."""
        if self.kind == "tool":
            from .dropped import tools_for_agent
            return tools_for_agent([self])
        where = f"`{self.function}`" if self.function else f"the function recorded as `{self.name}`"
        out = [f"# Fix information hidden from the AI agent in {self.name}", "",
               f"{where} builds what our AI agent sees. CanItKnow recorded {self.calls} real calls to it "
               "and compared what the function received with what it returned.", "", "## Findings", ""]
        n = 0
        for h in self.hidden:
            n += 1
            values = ", ".join(f"`{_show(v)}` ({c} calls)" for v, c in h.seen_with[:5])
            out += [f"{n}. **`{h.field}` is hidden.** The function returned `{_show(h.sees, 200)}` "
                    f"while `{h.field}` was {values}. The agent cannot tell these apart."]
        for c in self.cut:
            n += 1
            at = f" at {c.at} characters" if c.at else ""
            out += [f"{n}. **`{c.field}` is cut short{at} with no marker** in {c.calls} of {c.of} calls. "
                    f"Example of text the agent never saw: `{c.removed}`. The agent cannot know the result was partial."]
        if not n:
            out += ["Nothing important was hidden. No change is needed."]
            return "\n".join(out)
        out += ["", "## What to do", "",
                f"1. Open {where}.",
                "2. For each finding, decide: can the right answer for the user depend on it? An error flag, "
                "a \"more results exist\" flag, a status or an amount almost always can. If you are not sure, ask me.",
                "3. If it can: change the function so that the value is visible in what it returns. For a cut text, "
                "end the text with a marker that says how much was left out, or keep the part that carries errors.",
                "4. If it cannot (an ID, a duration): run `canitknow ignore FIELD`.",
                "5. Keep the `@watch` line. Do not edit the `.canitknow` folder.",
                "", "## How to check", "",
                "1. Run the app or its tests again so the function is called with real data. "
                "Recording restarts by itself when the function has changed.",
                "2. Run `canitknow report`. It must exit with code 0 and say that nothing important was hidden."]
        if self.hidden and self.function:
            first = self.hidden[0].field
            out += [f"3. To keep it fixed: `canitknow report --save-test {first}`, then add "
                    f"`canitknow check canitknow_{''.join(ch if ch.isalnum() else '_' for ch in first)}.json "
                    f"--sees {self.function}` to the tests."]
        return "\n".join(out)

    def __str__(self) -> str:
        from .render import can_print, simplify
        out = self._text()
        return out if can_print() else simplify(out)

    def _text(self) -> str:
        if self.kind == "tool":
            from .dropped import tools_text
            return tools_text([self])
        what = f"{self.calls} call{'s' if self.calls != 1 else ''} to {self.name}"
        if self.calls < 2:
            return (f"CanItKnow?  Watched {what}. That is not enough to compare.\n\n"
                    "  Run your app a little longer, then ask again.")
        saw = f"The agent saw {self.outputs} different input{'s' if self.outputs != 1 else ''}."
        size = ""
        if self.kept is not None and self.kept < 0.995:
            size = f"Your function passes on {max(1, round(100 * self.kept))}% of the data, by size."
        lines = []
        if self.ok:
            lines += [f"CanItKnow?  ✓ Nothing important was hidden   ({what})", "",
                      "  Whenever your data changed, what the agent saw changed too."]
            if size:
                lines += ["  " + size]
        elif not self.hidden:
            n = len(self.cut)
            lines += [f"CanItKnow?  ✗ {n} text{'s were' if n != 1 else ' was'} cut short without telling the agent",
                      "", f"  Watched {what}. {saw}"] + (["  " + size] if size else [])
        else:
            n = len(self.hidden)
            lines += [f"CanItKnow?  ✗ {n} field{'s' if n != 1 else ''} changed while the agent saw "
                      f"exactly the same thing", "", f"  Watched {what}. {saw}"] + (["  " + size] if size else [])
            for i, h in enumerate(self.hidden[:5], 1):
                width = max(len(h.field) + 4, 13)
                shown = _show_values(h.seen_with[:4])
                parts = [f"{text} in {c} call{'s' if c != 1 else ''}" for text, (_, c) in zip(shown, h.seen_with)]
                more = f"… {len(h.seen_with) - 4} more values" if len(h.seen_with) > 4 else ""
                title = h.field + (f"   (same for: {', '.join(h.same_as)})" if h.same_as else "")
                lines += ["", f"  {i}. {title}",
                          f"        {'The agent saw'.ljust(width)}  {_show(h.sees, 160)}"]
                if sum(map(len, parts)) <= 70:
                    lines += [f"        {(h.field + ' was').ljust(width)}  {', '.join(parts + ([more] if more else []))}"]
                else:
                    lines += [f"        {(h.field + ' was').ljust(width)}  {parts[0]}"]
                    lines += [f"        {''.ljust(width)}  {part}" for part in parts[1:] + ([more] if more else [])]
            if len(self.hidden) > 5:
                lines += ["", "  … and " + ", ".join(h.field for h in self.hidden[5:])]
        if self.cut:
            lines += ["", "  Cut short without telling the agent"]
            for c in self.cut[:3]:
                where = f" at {c.at} characters" if c.at else ""
                also = f"   (same text in: {', '.join(c.same_as)})" if c.same_as else ""
                lines += [f"      {c.field} was cut{where} in {c.calls} of {c.of} calls.{also}",
                          f"          the agent saw    …{c.kept}",
                          f"          it never saw     {c.removed}…"]
                if c.mattered:
                    lines += [f"      In {c.mattered} of those calls, what was left looked exactly like a different result."]
            lines += ["      The agent cannot know these results were partial. Say so in what it sees,",
                      '      for example by ending with "[cut: 380 more characters]".']
        if self.empty:
            lines += ["", f"  Note: the agent received an empty input in {self.empty} "
                          f"call{'s' if self.empty != 1 else ''}. An empty input can mean many things."]
        if self.noise:
            lines += ["", "  Also hidden, but probably unimportant (they look like IDs, times or counters):",
                      "      " + ", ".join(h.field for h in self.noise[:12])
                      + (f" +{len(self.noise) - 12} more" if len(self.noise) > 12 else "")]
        if not self.ok:
            first = (self.hidden[0] if self.hidden else self.cut[0]).field
            lines += ["", "  What now",
                      "      Does the right answer depend on one of these?",
                      "      Then the agent could only guess. Let the agent see it, and run your app again.",
                      "      (When your function changes, recording starts fresh by itself.)",
                      "",
                      f"      Does not matter?         canitknow ignore {first}"]
            if self.hidden:
                lines += [f"      Keep it fixed?           canitknow report --save-test {first}"]
            lines += ["      Using a coding agent?    canitknow report --for-agent",
                      "      Want to share this?      canitknow report --html"]
        lines += ["", "  Based on the calls recorded so far. More traffic can show more."]
        return "\n".join(lines)


def _show(value: Any, limit: int = 60) -> str:
    out = json.dumps(value, ensure_ascii=False)
    return out if len(out) <= limit else out[:limit - 1] + "…"


def _looks_like_a_label(value: Any) -> bool:
    """Short and without spaces: the shape of an ID, a counter or a timestamp, not of content."""
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return True
    return isinstance(value, str) and len(value) <= 40 and not any(c.isspace() for c in value)


def _show_values(seen_with: list, limit: int = 60) -> list:
    """Each value as text. Long values that start the same are shown from where they differ."""
    texts = [json.dumps(v, ensure_ascii=False) for v, _ in seen_with]
    if len(texts) < 2 or max(map(len, texts)) <= limit:
        return [t if len(t) <= limit else t[:limit - 1] + "…" for t in texts]
    same = 0
    while all(len(t) > same for t in texts) and len({t[same] for t in texts}) == 1:
        same += 1
    start = max(0, same - 12)
    return [("…" if start else "") + t[start:start + limit] + ("…" if len(t) > start + limit else "")
            for t in texts]


def find_hidden(calls: Iterable[Any], *, ignore: Sequence[str] = (), name: str = "your function",
                function: str = "") -> Traffic:
    """Which fields changed while the agent saw exactly the same thing?

    calls   Pairs of (situation, sees): what your system knew and what the agent saw.
            A Recording from load_recordings() works too.
    ignore  Fields to leave out. A name also leaves out everything inside it.
    """
    kind, api, via = "", "", []
    if isinstance(calls, Recording):
        kind, api, via = calls.kind, calls.api, calls.via
        name, function, calls = calls.name, calls.function, calls.calls
    skipped = _field_list(ignore, "ignore")
    pairs = []
    for item in calls:
        if isinstance(item, Mapping) and "in" in item and "out" in item:
            item = (item["in"], item["out"])
        try:
            situation, sees = item
        except (TypeError, ValueError):
            raise CaseError("find_hidden needs pairs: (what your system knew, what the agent saw)") from None
        pairs.append((situation, sees))

    rows, groups = [], {}
    for i, (situation, sees) in enumerate(pairs):
        flat = flatten(_jsonable(situation)) if isinstance(situation, Mapping) else {WHOLE: _jsonable(situation)}
        rows.append({(p or WHOLE): v for p, v in flat.items() if not _covers(skipped, p or WHOLE)})
        groups.setdefault(_key(sees), []).append(i)

    result = Traffic(name, function, len(pairs), len(groups), kind=kind, api=api, via=list(via))
    patterns: dict = {}
    for path in sorted({p for row in rows for p in row}):
        keys = [_key(row[path]) if path in row else "<missing>" for row in rows]
        overall = Counter(keys)
        if len(overall) < 2:
            continue                                    # never changed: nothing to learn
        affected, worst = 0, None
        for members in groups.values():
            inside = Counter(keys[i] for i in members)
            if len(inside) > 1:
                affected += len(members)
                if worst is None or (len(members), -len(inside)) > (len(worst[0]), -len(worst[1])):
                    worst = (members, inside)
        if worst is None:
            result.visible.append(path)
            continue
        members, inside = worst
        first = {}
        for i in members:
            first.setdefault(keys[i], i)
        seen_with = [(rows[first[k]].get(path), n) for k, n in inside.most_common()]
        present = [row[path] for row in rows if path in row]
        noise = _id_like(path) or (len(overall) > 10 and len(overall) / max(len(present), 1) > 0.5
                                   and all(_looks_like_a_label(v) for v in present))
        hidden = Hidden(path, len(overall), affected, pairs[members[0]][1], seen_with, noise)
        result._examples[path] = [(rows[first[k]].get(path), pairs[first[k]][0]) for k, _ in inside.most_common()]
        first_seen: dict = {}                           # which calls shared a value, as a fingerprint
        pattern = (noise, tuple(first_seen.setdefault(k, i) for i, k in enumerate(keys)))
        twin = patterns.get(pattern)
        if twin is not None and not noise:
            twin.same_as.append(path)                   # the same information under another name
            continue
        patterns[pattern] = hidden
        (result.noise if noise else result.hidden).append(hidden)
    _find_cuts(result, pairs, groups, skipped)
    result.empty = sum(1 for _, sees in pairs if _is_empty(sees))
    sizes = [(len(_key(situation)), len(_key(sees))) for situation, sees in pairs]
    if sum(a for a, _ in sizes):
        result.kept = min(1.0, sum(b for _, b in sizes) / sum(a for a, _ in sizes))
    if kind == "tool":
        from .dropped import find_dropped
        find_dropped(result, pairs, skipped)
    # Most telling first: a yes/no flag that got lost says more than a field with 40 values.
    result.hidden.sort(key=lambda h: (h.values, -h.calls, h.field))
    result.noise.sort(key=lambda h: (-h.calls, h.field))
    return result


def _texts(value: Any, prefix: str = "") -> Iterable:
    """Every piece of text inside a value, with the path that leads to it."""
    if isinstance(value, str):
        yield prefix or WHOLE, value
    elif isinstance(value, Mapping):
        for k, v in value.items():
            yield from _texts(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from _texts(v, f"{prefix}[{i}]")


def _is_empty(value: Any) -> bool:
    if value is None or value == "" or value == [] or value == {}:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (Mapping, list, tuple)):
        parts = value.values() if isinstance(value, Mapping) else value
        return all(_is_empty(v) for v in parts)
    return False


def _says_partial(sees: Any) -> bool:
    """Does what the agent sees carry a flag such as `truncated: true` or `omitted_chars: 380`?"""
    if isinstance(sees, Mapping):
        return any((isinstance(k, str) and TOLD.search(k) and v not in (False, None, 0, "", [], {}))
                   or _says_partial(v) for k, v in sees.items())
    if isinstance(sees, (list, tuple)):
        return any(_says_partial(v) for v in sees)
    return False


def _longest_start(full: str, text: str) -> tuple:
    """(position, length) of the longest beginning of `full` that is found inside `text`."""
    low, high, at = 0, len(full), 0
    while low < high:
        middle = (low + high + 1) // 2
        position = text.find(full[:middle])
        if position >= 0:
            low, at = middle, position
        else:
            high = middle - 1
    return at, low


def _written_as(full: str) -> list:
    """The text as is, and as it looks when it was put inside JSON (quotes and line breaks escaped)."""
    out = [full]
    for ascii_only in (False, True):
        escaped = json.dumps(full, ensure_ascii=ascii_only)[1:-1]
        if escaped not in out:
            out.append(escaped)
    return out


def arrived(full: str, seen: Sequence[str]) -> tuple:
    """Did the text `full` reach the agent, given the texts it saw?

    Returns (how, kept, removed) where how is
      "whole"  all of it is there;
      "cut"    only a beginning is there, and nothing says that the rest is missing;
      "told"   only a beginning is there, followed by a note such as "... [truncated]";
      "no"     it is not there, or it was rewritten: nothing can be said about a cut.
    """
    full = full.strip()
    forms = _written_as(full)
    if any(form in text for form in forms for text in seen):
        return "whole", full, ""
    best = None
    for form in forms:
        for text in seen:
            at, length = _longest_start(form, text)
            if length >= MIN_TEXT and (best is None or length > best[2]):
                best = (form, text, length, at)
    if best is None:
        return "no", "", ""
    form, text, length, at = best
    kept, removed, after = form[:length], form[length:], text[at + length:]
    if not removed.strip():
        return "whole", full, ""
    ending = form[-MIN_TEXT:]
    if len(after) > MARKER and not after.rstrip().endswith(ending.rstrip()):
        return "no", "", ""                 # a different text that only starts the same way
    note = after[:-len(ending)] if after.rstrip().endswith(ending.rstrip()) and len(after) > len(ending) else after
    if SAID.search(note[:MARKER]):
        return "told", kept, removed
    return "cut", kept, removed


def _find_cuts(result: "Traffic", pairs: list, groups: dict, skipped: Sequence[str]) -> None:
    """Texts the agent received as a beginning only, with no note saying so."""
    group_of = {i: key for key, members in groups.items() for i in members}
    found: dict = {}
    for i, (situation, sees) in enumerate(pairs):
        seen = [t for _, t in _texts(_jsonable(sees)) if len(t) >= MIN_TEXT]
        if not seen or _says_partial(sees):
            continue
        for path, full in _texts(_jsonable(situation)):
            if len(full) < MIN_TEXT or any(path == n or path.startswith((n + ".", n + "[")) for n in skipped):
                continue
            entry = found.setdefault(path, {"of": 0, "calls": [], "lengths": Counter(), "fulls": {}})
            entry["fulls"].setdefault(group_of[i], set()).add(full)
            how, kept, removed = arrived(full, seen)
            if how == "no":
                continue
            entry["of"] += 1
            if how == "cut":
                entry["calls"].append((i, kept, removed))
                entry["lengths"][len(kept)] += 1
    for path, entry in found.items():
        if not entry["calls"]:
            continue
        length, times = entry["lengths"].most_common(1)[0]
        mattered = [c for c in entry["calls"] if len(entry["fulls"][group_of[c[0]]]) > 1]
        _, kept, removed = (mattered or entry["calls"])[0]
        result.cut.append(Cut(path, len(entry["calls"]), entry["of"],
                              length if times * 10 >= len(entry["calls"]) * 6 else None,
                              kept[-40:], removed[:70], len(mattered)))
    result.cut.sort(key=lambda c: (-c.mattered, -c.calls, c.field))
    first: dict = {}
    for c in list(result.cut):                  # the same text under two names is said once
        twin = first.setdefault((c.kept, c.removed), c)
        if twin is not c:
            twin.same_as.append(c.field)
            result.cut.remove(c)
    # A hidden field that is simply the text that was cut is said once, as a cut.
    inside = lambda h: any(name == h.field or name.startswith((h.field + ".", h.field + "["))
                           for c in result.cut if c.mattered for name in [c.field] + c.same_as)
    result.hidden = [h for h in result.hidden if not inside(h)]


def assert_nothing_hidden(*paths: str, ignore: Sequence[str] = ()) -> list:
    """For your tests: fail with the full report if the recorded calls hid or cut something.

    Put it in a test that runs after the code under @watch has been used:

        def test_agent_sees_everything_that_matters():
            assert_nothing_hidden(ignore=["took_ms"])
    """
    results = [find_hidden(r, ignore=ignore) for r in load_recordings(*paths) if r.calls]
    if not results:
        raise AssertionError("No recorded calls to check. Put @watch on the function that builds your agent's "
                             "input and make sure it runs before this test.")
    failed = [str(r) for r in results if not r.ok]
    if failed:
        raise AssertionError("\n" + "\n\n".join(failed))
    return results


def demo_calls(count: int = 400) -> tuple[Callable, list]:
    """Made-up traffic for `canitknow report --demo`: a search tool behind a text-only adapter."""
    import random
    rng = random.Random(7)

    def to_agent_input(result: Mapping) -> dict:
        return {"text": result["text"]}

    calls = []
    for n in range(count):
        roll = rng.random()
        if roll < 0.10:
            result = {"text": "not found", "is_error": True, "total": 0, "more_pages": False}
        elif roll < 0.40:
            result = {"text": "not found", "is_error": False, "total": 0, "more_pages": False}
        else:
            total = rng.choice([3, 8, 12, 20, 57, 140])
            result = {"text": f"showing {min(total, 20)} customers", "is_error": False,
                      "total": total, "more_pages": total > 20}
        result.update(request_id=f"req_{n:05d}", took_ms=rng.randint(40, 900))
        calls.append((result, to_agent_input(result)))
    return to_agent_input, calls
