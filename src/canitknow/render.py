"""Turn a Report into words a tired developer can read in ten seconds."""
from __future__ import annotations

import json
import sys
from typing import Any, Optional

from .core import PRECAPTURED, SOURCE, WHOLE, Report, _jsonable

BOLD, RED, GREEN, DIM, YELLOW, RESET = "\033[1m", "\033[31m", "\033[32m", "\033[2m", "\033[33m", "\033[0m"
MAX_GROUPS = 3


def can_print(symbols: str = "✗✓→…") -> bool:
    """Can the current output show these symbols? (A Windows pipe often cannot.)"""
    encoding = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        symbols.encode(encoding)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def simplify(text_: str) -> str:
    """The same text with plain ASCII in place of the symbols."""
    for fancy, plain_ in (("✗ ", ""), ("✓ ", ""), ("→", "->"), ("…", "..."), ("⏎", "/"), ("· ", "- ")):
        text_ = text_.replace(fancy, plain_)
    return text_


def show(value: Any, limit: int = 240) -> str:
    """A value as compact JSON, shortened if it is long."""
    out = json.dumps(_jsonable(value), ensure_ascii=False)
    return out if len(out) <= limit else out[:limit - 1] + "…"


def plain(value: Any) -> str:
    """A decision or name as plain words."""
    return value if isinstance(value, str) else show(value, 80)


def pct(part: int, whole: int) -> str:
    return f"{round(100 * part / whole)}%" if whole else "100%"


def text(report: Report, color: bool = False, fancy: Optional[bool] = None) -> str:
    """The report as plain text. `fancy` uses ✗ ✓ → symbols; by default only if they can be printed."""
    out = _text(report, color)
    return out if (can_print() if fancy is None else fancy) else simplify(out)


def _text(report: Report, color: bool) -> str:
    c = (lambda code, s: f"{code}{s}{RESET}") if color else (lambda code, s: s)
    r, lines = report, []
    add = lines.append
    score = f"{r.best_possible} of {r.total} ({pct(r.best_possible, r.total)})"

    if r.can_know:
        add(f"{c(BOLD, 'CanItKnow?')}  {c(BOLD + GREEN, '✓ YES')}   Best possible score: {score}")
        add("")
        if r.added:
            add(f"If the agent also sees {', '.join(r.added)}, every case that needs")
            add("a different decision looks different to it.")
        else:
            add("Every case that needs a different decision looks different to the agent.")
        add(c(DIM, f"Checked on your {r.total} cases only. It says nothing about cases you did not list."))
    else:
        add(f"{c(BOLD, 'CanItKnow?')}  {c(BOLD + RED, '✗ NO')}   Best possible score: {score}")
        add("")
        add("Even a perfect model has to guess here.")
        for n, mix in enumerate(r.mixups[:MAX_GROUPS], 1):
            add("")
            title = "What the agent sees" if len(r.mixups) == 1 else f"Mix-up {n}: what the agent sees"
            add(c(BOLD, f"  {title}") + f"  (identical for these {len(mix.cases)} cases)")
            add(f"      {show(mix.sees)}")
            add("")
            add(c(BOLD, "  But the right decision is different"))
            width = max(len(name) for name in mix.cases)
            for name, decision in zip(mix.cases, mix.decisions):
                add(f"      {name.ljust(width)}   →  {plain(decision)}")
        if len(r.mixups) > MAX_GROUPS:
            add("")
            add(c(DIM, f"  … and {len(r.mixups) - MAX_GROUPS} more mix-ups (see report.to_json())"))

        if len(r.steps) > 1:
            add("")
            add(c(BOLD, "  Where the information got lost"))
            width = max(len(_step_label(s.name)) for s in r.steps)
            for i, s in enumerate(r.steps):
                note = f"   dropped: {_short_list(s.dropped)}" if s.dropped else ""
                if i == 0 and s.best_possible < r.total:
                    note = "   the difference was never recorded"
                add(f"      {_step_label(s.name).ljust(width)}   {s.best_possible} of {r.total} possible{note}")

        add("")
        add(c(BOLD, "  How to fix it"))
        if r.fix:
            add(f"      Let the agent see:  {c(BOLD, ', '.join(r.fix.fields))}")
            add(f"      Best possible score becomes {r.fix.best_possible_after} of {r.total} "
                f"({pct(r.fix.best_possible_after, r.total)})")
            if not r.fix.exact:
                add(c(DIM, "      (many fields to choose from: this set works but may not be the smallest)"))
        if r.blocked:
            if r.fix:
                add("")
            if r.blocked == [WHOLE]:
                add("      Your situations are not dicts, so there is no field name to suggest.")
                add("      The situations do differ: pass that difference through to the agent.")
            else:
                add("      These fields would tell the cases apart, but your `fields` list leaves them out:")
                add(f"          {_short_list(r.blocked, 8)}")
        if r.unknowable:
            if r.fix or r.blocked:
                add("")
            add("      Nothing in your data can tell these apart:")
            for a, b in r.unknowable[:4]:
                add(f"          {a}   vs   {b}")
            if len(r.unknowable) > 4:
                add(f"          … and {len(r.unknowable) - 4} more")
            add("      The answer is not in your system. You need a new measurement,")
            add("      another data source, or a question to a human.")
        if not r.fix and not r.unknowable and not r.blocked:
            add('      Give each case a "situation" (everything your system knows) and')
            add("      CanItKnow will tell you which fields to pass through.")

    for w in r.warnings:
        add("")
        add(c(YELLOW, "  Careful: ") + w)
    return "\n".join(lines)


def _step_label(name: str) -> str:
    return name if name in (SOURCE, PRECAPTURED) else f"after {name}"


def _short_list(items: list[str], limit: int = 4) -> str:
    return ", ".join(items[:limit]) + (f" +{len(items) - limit} more" if len(items) > limit else "")


def markdown(report: Report) -> str:
    """The same report as GitHub-flavoured Markdown, for pull requests and CI summaries.

    Plain ASCII on purpose, so it can be printed to any terminal or file.
    """
    r, out = report, []
    add = out.append
    score = f"**{r.best_possible} of {r.total}** ({pct(r.best_possible, r.total)})"
    if r.can_know:
        add(f"### :white_check_mark: CanItKnow? Yes - best possible score {score}")
        add("")
        add("Every case that needs a different decision looks different to the agent. "
            f"Checked on {r.total} cases only.")
    else:
        add(f"### :x: CanItKnow? No - best possible score {score}")
        add("")
        add("Even a perfect model has to guess: these cases reach the agent as the same input "
            "but need different decisions.")
        for mix in r.mixups[:MAX_GROUPS]:
            add("")
            add(f"**The agent sees** `{show(mix.sees, 300)}`")
            add("")
            add("| Case | Right decision |")
            add("|---|---|")
            for name, decision in zip(mix.cases, mix.decisions):
                add(f"| {_cell(name)} | {_cell(plain(decision))} |")
        if len(r.mixups) > MAX_GROUPS:
            add("")
            add(f"...and {len(r.mixups) - MAX_GROUPS} more mix-ups.")
        if len(r.steps) > 1:
            add("")
            add("**Where the information got lost**")
            add("")
            add("| Step | Best possible | Dropped |")
            add("|---|---|---|")
            for s in r.steps:
                dropped = ", ".join(f"`{d}`" for d in s.dropped) or "-"
                add(f"| {_cell(_step_label(s.name))} | {s.best_possible} of {r.total} | {dropped} |")
        add("")
        if r.fix:
            fields = ", ".join(f"`{f}`" for f in r.fix.fields)
            add(f"**Fix:** let the agent see {fields}. Best possible score becomes "
                f"{r.fix.best_possible_after} of {r.total} ({pct(r.fix.best_possible_after, r.total)}).")
        if r.blocked and r.blocked != [WHOLE]:
            add("**Left out by your `fields` list, but would tell the cases apart:** "
                + ", ".join(f"`{f}`" for f in r.blocked))
        elif r.blocked:
            add("**No field to suggest:** your situations are not dicts. They do differ: "
                "pass that difference through to the agent.")
        if r.unknowable:
            pairs = "; ".join(f"{a} vs {b}" for a, b in r.unknowable[:4])
            add(f"**Not in your data:** nothing you record can tell these apart: {_cell(pairs)}. "
                "You need a new measurement, another data source, or a question to a human.")
    for w in r.warnings:
        add("")
        add(f"> :warning: {w}")
    return "\n".join(out)


def _cell(value: str) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")
