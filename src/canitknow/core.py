"""The engine: can the agent tell apart the situations that need different decisions?

The whole idea in four lines:

    1. Run every case through the code that prepares the agent's input.
    2. Group the cases by what the agent ends up seeing.
    3. If one group holds cases that need different decisions, nobody can get
       them all right from that input - not a person, not a perfect model.
    4. Look for the fields that got dropped, and the cheapest ones to bring back.

It is a group-by on your function's output plus a small set-cover search.
No model is called. Everything is exact equality on your examples.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

__all__ = ["Case", "CaseError", "Report", "Mixup", "Lost", "Fix", "Step",
           "check", "assert_can_know", "flatten"]

_MISSING: Any = type("Missing", (), {"__repr__": lambda self: "<missing>"})()
SOURCE = "your data"
PRECAPTURED = "what the agent sees"
WHOLE = "(the whole value)"
SEARCH_BUDGET = 2_000_000   # work the exact fix search may do before a quicker search takes over
_ID_LIKE = re.compile(
    r"(^|_)(id|ids|uuid|guid|pk|key|ref|number|num|no|timestamp|time|date)$|_at$|Id$|ID$")


class CaseError(ValueError):
    """Your cases or your function could not be used. The message says why."""


# ------------------------------------------------------------------ data ----

@dataclass(frozen=True)
class Case:
    """One situation and the decision that would be right for it."""
    name: str
    decision: Any
    situation: Any = _MISSING   # your data: everything your system knows
    sees: Any = _MISSING        # what reaches the agent, if you captured it yourself


@dataclass
class Step:
    name: str
    best_possible: int            # most cases anyone could get right after this step
    dropped: list[str] = field(default_factory=list)   # fields this step erased


@dataclass
class Mixup:
    """Cases that reach the agent as the same input but need different decisions."""
    sees: Any
    cases: list[str]
    decisions: list[Any]


@dataclass
class Lost:
    """A field that would have told two cases apart, and the step that erased it."""
    field: str
    dropped_by: str
    between: list[tuple[str, str]]
    values: tuple[Any, Any]


@dataclass
class Fix:
    """The fields to pass through. Empty (and falsy) when there is nothing to suggest."""
    fields: list[str]             # let the agent see these
    cost: float
    best_possible_after: int
    exact: bool = True            # False: found by a quicker search, may not be the cheapest

    def __bool__(self) -> bool:
        return bool(self.fields)


@dataclass
class Report:
    total: int
    best_possible: int
    mixups: list[Mixup]
    steps: list[Step]
    lost: list[Lost]
    fix: Fix                            # empty when nothing needs fixing, or nothing can
    unknowable: list[tuple[str, str]]   # pairs whose data is identical: no field can help
    blocked: list[str]                  # fields that would help but may not be suggested
    warnings: list[str]
    added: list[str] = field(default_factory=list)

    @property
    def can_know(self) -> bool:
        """True when no two cases needing different decisions look the same."""
        return not self.mixups

    ok = can_know

    @property
    def score(self) -> float:
        """Best possible share of right decisions, 0.0 to 1.0."""
        return self.best_possible / self.total if self.total else 1.0

    def to_dict(self) -> dict:
        return {
            "can_know": self.can_know,
            "best_possible": self.best_possible,
            "total": self.total,
            "score": round(self.score, 4),
            "mixups": [{"sees": _jsonable(m.sees), "cases": m.cases,
                        "decisions": [_jsonable(d) for d in m.decisions]} for m in self.mixups],
            "steps": [{"name": s.name, "best_possible": s.best_possible, "dropped": s.dropped}
                      for s in self.steps],
            "lost": [{"field": x.field, "dropped_by": x.dropped_by,
                      "between": [list(p) for p in x.between],
                      "values": [_jsonable(v) for v in x.values]} for x in self.lost],
            "fix": None if not self.fix else {
                "fields": self.fix.fields, "cost": self.fix.cost,
                "best_possible_after": self.fix.best_possible_after, "exact": self.fix.exact},
            "unknowable": [list(p) for p in self.unknowable],
            "blocked": self.blocked,
            "warnings": self.warnings,
            "added": self.added,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        from .render import markdown
        return markdown(self)

    def __str__(self) -> str:
        from .render import text
        return text(self)


# --------------------------------------------------------------- helpers ----

def _plain(value: Any) -> Any:
    """Plain JSON-like data, so that equal things compare equal whatever their Python type."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if value is _MISSING:
        return {"<missing>": True}
    if isinstance(value, Mapping):
        return {(k if isinstance(k, str) else f"<{type(k).__name__} {k!r}>"): _plain(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return {"<set>": sorted(_key(v) for v in value)}
    if isinstance(value, (bytes, bytearray)):
        return {"<bytes>": bytes(value).hex()}
    name = type(value).__name__
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f"<{name}>": _plain(dataclasses.asdict(value))}
    for method in ("model_dump", "dict"):             # pydantic models
        dump = getattr(value, method, None)
        if callable(dump):
            try:
                return {f"<{name}>": _plain(dump())}
            except TypeError:
                pass
    if hasattr(value, "__dict__"):
        return {f"<{name}>": _plain(vars(value))}
    shown = repr(value)
    if " at 0x" in shown:
        raise CaseError(f"cannot compare a value of type {name}: it has no fields to look at. "
                        "Return plain data (dict, list, str, number) from your function.")
    return {f"<{name}>": shown}


def _jsonable(value: Any) -> Any:
    if value is _MISSING:
        return None
    try:
        return _plain(value)
    except CaseError:
        return repr(value)


def _key(value: Any) -> str:
    """A string that is equal for two values exactly when the values are equal."""
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """{"a": {"b": 1}} -> {"a.b": 1}. Lists and plain values are kept whole."""
    if isinstance(value, Mapping) and (value or not prefix):
        out: dict[str, Any] = {}
        for k, v in value.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: value}


def _covers(names: Iterable[str], path: str) -> bool:
    """Is `path` one of the names, or inside one of them? ("paging" covers "paging.next")"""
    return any(path == n or path.startswith(n + ".") for n in names)


def _field_list(value: Any, what: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str) or not isinstance(value, Iterable):
        raise CaseError(f"{what} must be a list of field names, like {what}=[{str(value)!r}]")
    out = list(value)
    if not all(isinstance(x, str) for x in out):
        raise CaseError(f"{what} must be a list of field names (text), got {out!r}")
    return out


def _without(value: Any, ignore: Sequence[str], prefix: str = "") -> Any:
    if not ignore or not isinstance(value, Mapping):
        return value
    out = {}
    for k, v in value.items():
        path = f"{prefix}.{k}" if prefix else str(k)
        if path not in ignore:
            out[k] = _without(v, ignore, path)
    return out


def _best_possible(keys: Sequence[str], decisions: Sequence[str]) -> int:
    groups: dict[str, Counter] = {}
    for k, d in zip(keys, decisions):
        groups.setdefault(k, Counter())[d] += 1
    return sum(max(c.values()) for c in groups.values())


def _as_cases(cases: Iterable[Any]) -> list[Case]:
    out: list[Case] = []
    used: set = set()
    for i, item in enumerate(cases, 1):
        if isinstance(item, Case):
            case = item
        elif isinstance(item, Mapping):
            unknown = set(item) - {"name", "situation", "decision", "sees"}
            if unknown:
                raise CaseError(f"case {i}: unknown key(s) {sorted(map(str, unknown))}. "
                                'A case has "situation", "decision", and optionally "name" and "sees".')
            if "decision" not in item:
                raise CaseError(f'case {i}: missing "decision" (what would be the right thing to do?)')
            case = Case(name=item.get("name") or f"case {i}", decision=item["decision"],
                        situation=item.get("situation", _MISSING), sees=item.get("sees", _MISSING))
        else:
            raise CaseError(f"case {i}: expected a dict or a Case, got {type(item).__name__}")
        base = name = str(case.name)
        n = 1
        while name in used:
            n += 1
            name = f"{base} ({n})"
        used.add(name)
        out.append(Case(name, case.decision, case.situation, case.sees))
    if len(out) < 2:
        raise CaseError("Give at least 2 cases. One case alone cannot be confused with anything.")
    return out


def _as_steps(sees: Any) -> list[tuple[str, Callable]]:
    if sees is None:
        return []
    if callable(sees):
        items: list = [sees]
    elif isinstance(sees, tuple) and len(sees) == 2 and isinstance(sees[0], str) and callable(sees[1]):
        items = [sees]                                   # a single ("name", function) pair
    elif isinstance(sees, Mapping):
        items = list(sees.items())
    elif isinstance(sees, str):
        raise CaseError(f"expected a function, got the text {sees!r}")
    else:
        items = list(sees)
    steps: list[tuple[str, Callable]] = []
    for n, item in enumerate(items, 1):
        if callable(item):
            name = getattr(item, "__name__", "") or f"step {n}"
            if name == "<lambda>":
                name = f"step {n}"
            fn = item
        else:
            try:
                name, fn = item
            except (TypeError, ValueError):
                raise CaseError(f"step {n}: expected a function or a (name, function) pair") from None
            if not callable(fn):
                raise CaseError(f'step "{name}" is not a function')
        if getattr(fn, "__canitknow_watched__", False):
            fn = fn.__wrapped__               # a check must not add to the recordings
        steps.append((str(name), fn))
    names = [n for n, _ in steps]
    if len(set(names)) != len(names) or SOURCE in names:
        raise CaseError(f"step names must be unique (got {names})")
    return steps


def _id_like(path: str) -> bool:
    return bool(_ID_LIKE.search(path.rsplit(".", 1)[-1]))


def _cheapest(cost: dict[str, float], separators: Iterable[frozenset]) -> tuple[list[str], bool]:
    """Cheapest set of fields such that every pair is told apart by at least one of them.

    Ties go to fewer fields, then to fields that do not look like identifiers.
    """
    wanted = set(separators)
    # A pair that few fields separate is the hard one: if it is covered, every pair whose
    # separating fields include those is covered too.
    if len(wanted) <= 2000:
        wanted = {s for s in wanted if not any(o < s for o in wanted)}
    hard = sorted(wanted, key=lambda s: (len(s), sorted(s)))
    if not hard:
        return [], True

    def rank(picked: frozenset) -> tuple:
        names = sorted(picked)
        return (sum(cost[f] for f in names), len(names), sum(_id_like(f) for f in names), names)

    best: list = [None]
    budget = [SEARCH_BUDGET]

    def search(picked: frozenset, spent: float, start: int) -> None:
        if budget[0] < 0 or (best[0] is not None and spent > best[0][0]):
            return
        at = start                      # everything before `start` is already told apart
        while at < len(hard) and hard[at] & picked:
            at += 1
        budget[0] -= at - start + 1
        if at == len(hard):
            candidate = rank(picked)
            if best[0] is None or candidate < best[0]:
                best[0] = candidate
            return
        for f in sorted(hard[at], key=lambda f: (cost[f], _id_like(f), f)):
            search(picked | {f}, spent + cost[f], at + 1)

    search(frozenset(), 0.0, 0)
    if budget[0] >= 0:
        return best[0][3], True
    # Too many combinations: take the best value-for-cost field each time.
    remaining, picked = list(hard), []
    names = sorted({f for s in hard for f in s})
    while remaining:
        choice = min(names, key=lambda f: (-sum(f in s for s in remaining) / cost[f], _id_like(f), f))
        picked.append(choice)
        remaining = [s for s in remaining if choice not in s]
    greedy = rank(frozenset(picked))
    return (greedy if best[0] is None or greedy < best[0] else best[0])[3], False


# ------------------------------------------------------------------ check ----

def check(cases: Iterable[Any], sees: Any = None, *, ignore: Sequence[str] = (),
          fields: Optional[Sequence[str]] = None, costs: Optional[Mapping[str, float]] = None,
          add: Sequence[str] = ()) -> Report:
    """Can the agent know the right decision for each case?

    cases   A list of dicts: {"name": ..., "situation": {...}, "decision": ...}.
            "situation" is your data: everything your system knows. "decision"
            is the right thing to do. Cases needing different decisions must
            look different to the agent, or it can only guess.
    sees    The code that turns a situation into what the agent sees: one
            function, or a list of functions run in order (so the report can
            name the step that lost the information). Leave it out if each case
            already carries a captured "sees" value.
    ignore  Fields to pretend do not exist (identifiers, timestamps). Stops a
            unique ID from making two cases look "different" by accident.
    fields  Only suggest these situation fields as a fix (default: any field).
            Use it to keep private fields out of the suggestions.
    costs   {field: cost} for the fix search. Unlisted fields cost 1.
    add     Pretend the agent also sees these situation fields, to try a fix
            before writing it.
    """
    case_list = _as_cases(cases)
    steps = _as_steps(sees)
    ignored = _field_list(ignore, "ignore")
    allowed = None if fields is None else _field_list(fields, "fields")
    added = list(dict.fromkeys(_field_list(add, "add")))
    price = dict(costs or {})
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0 for v in price.values()):
        raise CaseError("costs must be positive numbers")

    have_situation = [c.situation is not _MISSING for c in case_list]
    if any(have_situation) and not all(have_situation):
        raise CaseError('Some cases have a "situation" and some do not. Give it to all or none.')
    has_situation = all(have_situation)

    if steps:
        if not has_situation:
            raise CaseError('Each case needs a "situation" to run your function on.')
        step_names = [SOURCE] + [name for name, _ in steps]
    else:
        if any(c.sees is _MISSING for c in case_list):
            raise CaseError('Nothing to check: pass your function as the second argument, '
                            'or give every case a "sees" value.')
        step_names = ([SOURCE] if has_situation else []) + [PRECAPTURED]

    # 1. What does each case look like after every step?
    views: list[list[Any]] = []
    for case in case_list:
        row = [case.situation] if has_situation else []
        if steps:
            value = case.situation
            for name, fn in steps:
                try:
                    value = fn(copy.deepcopy(value))
                except Exception as exc:
                    raise CaseError(f'step "{name}" failed on case "{case.name}": {exc!r}') from exc
                row.append(value)
        else:
            row.append(case.sees)
        views.append([_without(v, ignored) for v in row])

    names = [c.name for c in case_list]
    decisions = [_key(c.decision) for c in case_list]
    keys = [[_key(v) for v in row] for row in views]
    flat_cache: dict[tuple[int, int], dict[str, str]] = {}

    def flat(i: int, s: int) -> dict[str, str]:
        """Each field of case i after step s, as a comparable string."""
        if (i, s) not in flat_cache:
            flat_cache[i, s] = {p: _key(v) for p, v in flatten(views[i][s]).items()}
        return flat_cache[i, s]

    facts = [flat(i, 0) if has_situation else {} for i in range(len(case_list))]

    if added:
        known = set().union(*facts) if has_situation else set()
        missing = [f for f in added if f not in known]
        if missing:
            raise CaseError(f"add: no such field in the situations: {missing}. "
                            f"Available: {sorted(known)}")
        for i, row in enumerate(keys):
            row[-1] = _key([row[-1], [facts[i].get(f, "<missing>") for f in added]])
    final = [row[-1] for row in keys]

    # 2. Which cases get mixed up: same input, different right decision?
    groups: dict[str, list[int]] = {}
    for i, k in enumerate(final):
        groups.setdefault(k, []).append(i)
    mixups = [Mixup(sees=views[members[0]][-1], cases=[names[i] for i in members],
                    decisions=[case_list[i].decision for i in members])
              for members in groups.values() if len({decisions[i] for i in members}) > 1]
    pairs = [(i, j) for members in groups.values() for i, j in combinations(members, 2)
             if decisions[i] != decisions[j]]

    # 3. For every mixed-up pair: where were they last different, and in which fields?
    lost: dict[tuple[str, str], Lost] = {}
    dropped: dict[int, set] = {}
    last_step = len(step_names) - 1
    for i, j in pairs:
        last = next((s for s in range(last_step - 1, -1, -1) if keys[i][s] != keys[j][s]), None)
        if last is None:
            continue
        a, b = flat(i, last), flat(j, last)
        for path in sorted(p for p in set(a) | set(b) if a.get(p) != b.get(p)):
            shown = path or WHOLE
            entry = lost.get((shown, step_names[last + 1]))
            if entry is None:
                raw_a, raw_b = flatten(views[i][last]), flatten(views[j][last])
                entry = lost[shown, step_names[last + 1]] = Lost(
                    shown, step_names[last + 1], [], (raw_a.get(path, _MISSING), raw_b.get(path, _MISSING)))
                dropped.setdefault(last + 1, set()).add(shown)
            entry.between.append((names[i], names[j]))

    report_steps = [Step(name, _best_possible([row[s] for row in keys], decisions),
                         sorted(dropped.get(s, ())))
                    for s, name in enumerate(step_names)]

    # 4. Which fields would fix it, at the lowest cost?
    fix, unknowable, blocked = None, [], set()
    best_now = _best_possible(final, decisions)
    if pairs and has_situation:
        separators = []
        for i, j in pairs:
            if keys[i][0] == keys[j][0]:
                unknowable.append((names[i], names[j]))        # identical data: nothing can help
                continue
            a, b = facts[i], facts[j]
            differing = [p for p in set(a) | set(b) if a.get(p) != b.get(p)]
            usable = frozenset(p for p in differing if p and p not in added
                               and (allowed is None or _covers(allowed, p)))
            if usable:
                separators.append(usable)
            else:
                blocked.update(p or WHOLE for p in differing)
        if separators:
            candidates = {f: float(price.get(f, 1)) for fs in separators for f in fs}
            picked, exact = _cheapest(candidates, separators)
            after = _best_possible(
                [_key([final[i], [facts[i].get(f, "<missing>") for f in picked]])
                 for i in range(len(case_list))], decisions)
            fix = Fix(picked, sum(candidates[f] for f in picked), after, exact)

    fix = fix or Fix([], 0.0, best_now)
    warnings = _warnings(case_list, views, final, decisions)
    if any(_id_like(f) for f in fix.fields):
        odd = ", ".join(f"`{f}`" for f in fix.fields if _id_like(f))
        warnings.append(f"The suggested fix uses {odd}, which looks like an identifier or a timestamp. "
                        "If it only names the case and does not explain it, add it to ignore=[...] "
                        "and check again.")

    return Report(
        total=len(case_list), best_possible=report_steps[-1].best_possible, mixups=mixups,
        steps=report_steps,
        lost=sorted(lost.values(), key=lambda x: (step_names.index(x.dropped_by), x.field)),
        fix=fix, unknowable=unknowable, blocked=sorted(blocked), warnings=warnings, added=added)


def _warnings(cases, views, final, decisions) -> list[str]:
    out = []
    if len(set(decisions)) == 1:
        out.append("Every case expects the same decision, so there is nothing to confuse. "
                   "Add a case where the right decision is different.")
    flagged: set = set()
    for i, j in combinations(range(len(cases)), 2):
        if len(flagged) >= 3:
            break
        if decisions[i] == decisions[j] or final[i] == final[j]:
            continue
        a, b = views[i][-1], views[j][-1]
        if not (isinstance(a, Mapping) and isinstance(b, Mapping)):
            continue
        fa, fb = flatten(a), flatten(b)
        differing = tuple(sorted(p for p in set(fa) | set(fb)
                                 if _key(fa.get(p, _MISSING)) != _key(fb.get(p, _MISSING))))
        if not differing or differing in flagged or not all(_id_like(p) for p in differing):
            continue
        flagged.add(differing)                # one warning per set of fields is enough
        listed = ", ".join(f"`{p}`" for p in differing)
        out.append(f'"{cases[i].name}" and "{cases[j].name}" are only told apart by {listed}. '
                   "If that is just an identifier or a timestamp, the agent still cannot know. "
                   f"Check again with ignore={list(differing)!r}.")
    return out


def assert_can_know(cases: Iterable[Any], sees: Any = None, **options: Any) -> Report:
    """Like check(), but raises AssertionError with the full report. For your tests."""
    report = check(cases, sees, **options)
    if not report.can_know:
        raise AssertionError("\n" + str(report))
    return report
