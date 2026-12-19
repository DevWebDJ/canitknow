"""The traffic report as one self-contained web page, to keep or to share."""
from __future__ import annotations

import json
from html import escape
from typing import Any, Sequence

from .traffic import _show_values

REPO = "https://github.com/DevWebDJ/canitknow"

STYLE = """
:root { color-scheme: light dark; --bg:#f6f7f9; --card:#fff; --ink:#14171c; --soft:#5b6472; --line:#e1e5ea;
        --bad:#c8371f; --good:#17794a; --a:#2f6fde; --b:#e2822b; --c:#7a8494; --code:#f0f2f5; }
@media (prefers-color-scheme: dark) { :root { --bg:#0f1115; --card:#181b21; --ink:#eceef2; --soft:#9ba2b0;
        --line:#2a2f38; --bad:#ff7a5c; --good:#4fd08f; --a:#6aa1ff; --b:#f2a65a; --c:#8d96a5; --code:#11141a; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:16px/1.55 system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif; }
main { max-width:820px; margin:0 auto; padding:40px 20px 64px; }
.brand { font-weight:800; letter-spacing:-.02em; color:var(--soft); font-size:15px; }
h1 { font-size:clamp(26px,4.4vw,38px); line-height:1.15; letter-spacing:-.03em; margin:10px 0 8px; text-wrap:balance; }
h1.bad { color:var(--bad); } h1.good { color:var(--good); }
.lead { color:var(--soft); margin:0 0 28px; font-size:17px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:20px 22px; margin:14px 0; }
.card h2 { margin:0 0 12px; font-size:19px; letter-spacing:-.01em; }
.num { color:var(--soft); font-weight:600; margin-right:6px; }
.label { color:var(--soft); font-size:13px; text-transform:uppercase; letter-spacing:.06em; margin:14px 0 6px; }
code, pre { font-family:ui-monospace,SFMono-Regular,"Cascadia Code",Menlo,Consolas,monospace; font-size:14px; }
pre { background:var(--code); border-radius:9px; padding:11px 13px; margin:0; white-space:pre-wrap; overflow-wrap:anywhere; }
.bar { display:flex; height:14px; border-radius:7px; overflow:hidden; background:var(--line); margin:4px 0 10px; }
.bar i { display:block; min-width:3px; } .bar i:nth-child(1){background:var(--a)} .bar i:nth-child(2){background:var(--b)} .bar i:nth-child(n+3){background:var(--c)}
.values { display:flex; flex-wrap:wrap; gap:6px 18px; margin:0; padding:0; list-style:none; font-size:15px; }
.values li::before { content:""; display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:7px; background:var(--c); }
.values li:nth-child(1)::before{background:var(--a)} .values li:nth-child(2)::before{background:var(--b)}
.cutline { display:grid; grid-template-columns:auto 1fr; gap:6px 12px; align-items:baseline; }
.cutline span { color:var(--soft); font-size:14px; white-space:nowrap; }
.quiet { color:var(--soft); font-size:15px; }
.card h2 small { color:var(--soft); font-weight:500; font-size:14px; margin-left:8px; }
.find { border-top:1px solid var(--line); padding:14px 0 4px; } .find:first-of-type { border-top:0; padding-top:2px; }
.find h3 { margin:0 0 4px; font-size:16.5px; } .find h3::before { content:"✗ "; color:var(--bad); }
.find.minor h3::before { content:"· "; color:var(--soft); } .find p { margin:0 0 8px; color:var(--soft); font-size:15px; }
.okline { color:var(--good); font-weight:600; }
footer { color:var(--soft); font-size:14px; margin-top:34px; border-top:1px solid var(--line); padding-top:16px; }
a { color:inherit; }
"""


def _json(value: Any, limit: int = 300) -> str:
    out = json.dumps(value, ensure_ascii=False)
    return escape(out if len(out) <= limit else out[:limit - 1] + "…")


def _calls(n: int) -> str:
    return f"{n} call{'s' if n != 1 else ''}"


def _one(traffic) -> str:
    parts = []
    n = 0
    for h in traffic.hidden:
        n += 1
        total = sum(c for _, c in h.seen_with) or 1
        bar = "".join(f'<i style="width:{100 * c / total:.2f}%"></i>' for _, c in h.seen_with[:6])
        shown = _show_values(h.seen_with[:6], 80)
        values = "".join(f"<li><code>{escape(text)}</code> in {_calls(c)}</li>"
                         for text, (_, c) in zip(shown, h.seen_with))
        also = f' <span class="quiet">(same for {escape(", ".join(h.same_as))})</span>' if h.same_as else ""
        parts.append(f'<section class="card"><h2><span class="num">{n}.</span><code>{escape(h.field)}</code> '
                     f'was hidden{also}</h2><div class="label">The agent saw, every time</div>'
                     f'<pre>{_json(h.sees)}</pre><div class="label">While <code>{escape(h.field)}</code> was</div>'
                     f'<div class="bar">{bar}</div><ul class="values">{values}</ul></section>')
    for c in traffic.cut:
        n += 1
        at = f" at {c.at} characters" if c.at else ""
        extra = (f'<p class="quiet">In {_calls(c.mattered)}, what was left looked exactly like a different result.</p>'
                 if c.mattered else "")
        parts.append(f'<section class="card"><h2><span class="num">{n}.</span><code>{escape(c.field)}</code> '
                     f'was cut short{at}</h2><p class="quiet">In {c.calls} of {_calls(c.of)}, with nothing to tell '
                     f'the agent that the result was partial.</p><div class="cutline"><span>the agent saw</span>'
                     f'<pre>…{escape(c.kept)}</pre><span>it never saw</span><pre>{escape(c.removed)}…</pre></div>'
                     f'{extra}</section>')
    notes = []
    if traffic.empty:
        notes.append(f"The agent received an empty input in {_calls(traffic.empty)}.")
    if traffic.noise:
        notes.append("Also hidden, but probably unimportant (they look like IDs, times or counters): "
                     + ", ".join(f"<code>{escape(h.field)}</code>" for h in traffic.noise[:12]) + ".")
    if notes:
        parts.append('<section class="card quiet">' + "<br>".join(notes) + "</section>")

    count = len(traffic.hidden) + len(traffic.cut)
    if traffic.calls < 2:
        title, kind = "Not enough calls to compare yet", "good"
    elif count:
        title, kind = (f"{count} thing{'s' if count != 1 else ''} our AI agent could not see"), "bad"
    else:
        title, kind = "Nothing important was hidden from the agent", "good"
    lead = (f"{_calls(traffic.calls)} to <code>{escape(traffic.name)}</code> were watched. "
            f"The agent saw {traffic.outputs} different input{'s' if traffic.outputs != 1 else ''}.")
    if traffic.kept is not None and traffic.kept < 0.995:
        lead += f" The function passes on {max(1, round(100 * traffic.kept))}% of the data, by size."
    if count:
        lead += " In the cases below, different situations looked identical to it, so it could only guess."
    return f'<h1 class="{kind}">{escape(title)}</h1><p class="lead">{lead}</p>' + "".join(parts)


def _tools(results: Sequence) -> str:
    """All the tools that were watched on their way to the model, as one block."""
    from .dropped import _line, _route, _tool
    failing = [r for r in results if not r.ok]
    shown = [r for r in results if not r.ok or r.dropped]
    quiet = [r for r in results if r.ok and not r.dropped]
    total = sum(r.calls for r in results)
    tools = f"{len(results)} tool{'s' if len(results) != 1 else ''}"
    if failing:
        title, kind = f"{len(failing)} of {tools} lost information on the way to the model", "bad"
    else:
        notes = any(d.minor for r in results for d in r.dropped)
        title, kind = f"Nothing {'important ' if notes else ''}was lost on the way to the model ({tools})", "good"
    route = _route(results)
    lead = (f"{total} tool result{'s were' if total != 1 else ' was'} watched, from the moment the tool returned "
            "to the request that was sent to the model." + (f" {escape(route[0].upper() + route[1:])}." if route else ""))
    pair = lambda a, b, x, y: (f'<div class="cutline"><span>{a}</span><pre>{x}</pre>'
                               f'<span>{b}</span><pre>{y}</pre></div>')
    parts = []
    for r in shown:
        finds = []
        for d in r.dropped:
            head, *details = d.lines()
            example = ""
            if d.what in ("error flag", "text", "everything") and not d.minor:
                example = pair("the tool said", "the model got", _json(d.tool_said), _json(d.model_got))
            finds.append(f'<div class="find{" minor" if d.minor else ""}"><h3>{escape(head)}</h3>'
                         f'<p>{escape(" ".join(details))}</p>{example}</div>')
        for c in r.cut:
            at = f" at {c.at} characters" if c.at else ""
            extra = f" In {_calls(c.mattered)}, what was left looked exactly like a different result." if c.mattered else ""
            finds.append(f'<div class="find"><h3>The result was cut short{at}, with nothing to say so.</h3>'
                         f'<p>In {c.calls} of {_calls(c.of)}.{extra}</p>'
                         + pair("the model saw", "it never saw", "…" + escape(_line(c.kept)),
                                escape(_line(c.removed)) + "…") + "</div>")
        for h in r.hidden:
            values = ", ".join(f"<code>{escape(text)}</code> in {_calls(c)}"
                               for text, (_, c) in zip(_show_values(h.seen_with[:4], 80), h.seen_with))
            finds.append(f'<div class="find"><h3><code>{escape(h.field)}</code> changed while the model saw exactly '
                         f'the same thing.</h3><p>It was {values}.</p><pre>{_json(h.sees)}</pre></div>')
        parts.append(f'<section class="card"><h2><code>{escape(_tool(r))}</code><small>{_calls(r.calls)}</small></h2>'
                     + "".join(finds) + "</section>")
    if quiet:
        names = ", ".join(f"<code>{escape(_tool(r))}</code>" for r in quiet)
        parts.append(f'<section class="card"><span class="okline">✓ Nothing lost:</span> {names} '
                     f'<span class="quiet">({_calls(sum(r.calls for r in quiet))})</span></section>')
    return f'<h1 class="{kind}">{escape(title)}</h1><p class="lead">{lead}</p>' + "".join(parts)


def page(results: Sequence) -> str:
    """One HTML page for one or more Traffic reports. Everything is inside the file."""
    tools = [t for t in results if t.kind == "tool"]
    body = "<hr>".join(([_tools(tools)] if tools else []) + [_one(t) for t in results if t.kind != "tool"])
    return ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            "<title>CanItKnow? report</title><style>" + STYLE + "</style></head><body><main>"
            "<div class=\"brand\">CanItKnow? report</div>" + body +
            "<footer>Found from real calls, with no AI involved: what your code knew was compared with what the "
            "model was given. It shows what was lost, not what matters. Made with "
            f"<a href=\"{REPO}\">CanItKnow?</a></footer></main></body></html>\n")
