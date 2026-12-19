"""No labelled cases yet? Find the fields your agent is blind to from ONE real payload.

Change one field at a time, run your function, and see whether anything the
agent sees changes. A field that never changes the output is invisible to the
agent: if a decision depends on it, the agent can only guess.

Each field is changed in several ways (longer, shorter, emptied, much bigger...),
because a function may only look at part of a value. It is still a probe, not a
proof: a field counts as "blind" when none of the changes tried had any effect.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

from .core import CaseError, _as_steps, _covers, _field_list, _key

__all__ = ["BlindSpots", "blind_spots"]


@dataclass
class BlindSpots:
    blind: list[str]                      # no change to these changed what the agent sees
    visible: list[str]                    # changing these does change what the agent sees
    errors: dict[str, str] = field(default_factory=dict)   # your function crashed on every change

    def __bool__(self) -> bool:
        return bool(self.blind)

    def to_dict(self) -> dict:
        return {"blind": self.blind, "visible": self.visible, "errors": self.errors}

    def __str__(self) -> str:
        from .render import can_print, simplify
        out = self._text()
        return out if can_print() else simplify(out)

    def _text(self) -> str:
        total = len(self.blind) + len(self.visible) + len(self.errors)
        fields = "1 field" if total == 1 else f"{total} fields"
        if not total:
            lines = ["CanItKnow?  Nothing to check: the payload has no fields."]
        elif not self.blind:
            every = "the only field" if total == 1 else f"all {fields}"
            lines = [f"CanItKnow?  ✓ The agent can see a change in {every}."]
        else:
            lines = [f"CanItKnow?  The agent is blind to {len(self.blind)} of {fields}",
                     "",
                     "  Change these and nothing the agent sees changes:"]
            lines += [f"      {name}" for name in self.blind]
            lines += ["",
                      "  If a decision depends on one of them, the agent can only guess."]
        if self.visible:
            lines += ["", "  It does see: " + ", ".join(self.visible)]
        if self.errors:
            lines += ["", "  Your function crashed whenever these changed, so they could not be checked:"]
            lines += [f"      {name}: {why}" for name, why in self.errors.items()]
        return "\n".join(lines)


def _changes(value: Any) -> list:
    """Several different values of the same kind, to catch code that reads only part of a value."""
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, (int, float)):
        return [value + 1, value - 1, 0 if value else 1, -value if value else -1,
                value * 1000 if value else 1000]
    if isinstance(value, str):
        return [value + " (changed)", "(changed) " + value, "changed" if value != "changed" else "other",
                "" if value else "x"]
    if isinstance(value, (list, tuple)):
        items = list(value)
        return [items[:-1], items[1:], [], items + ["changed"]] if items else [["changed"]]
    if value is None:
        return ["changed", 1, True]
    return [None]


def _leaves(data: Any, keys: tuple = ()) -> Iterator[tuple]:
    """Every field of a nested dict, as the tuple of real keys that leads to it."""
    if isinstance(data, Mapping) and (data or not keys):
        for k, v in data.items():
            yield from _leaves(v, keys + (k,))
    else:
        yield keys, data


def _with(data: Any, keys: tuple, value: Any) -> Any:
    out = copy.deepcopy(data)
    node = out
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    return out


def blind_spots(example: Mapping, sees: Any, *, ignore: Sequence[str] = ()) -> BlindSpots:
    """Which fields of `example` can change without the agent noticing?

    example  One real payload (a dict), as your code receives it.
    sees     The function, or list of functions, that turns it into the agent's input.
    ignore   Fields to skip. A name also skips everything inside it.
    """
    if not isinstance(example, Mapping):
        raise CaseError("blind_spots needs a dict: one real payload from your system.")
    steps = _as_steps(sees)
    if not steps:
        raise CaseError("blind_spots needs your function as the second argument.")
    skipped = _field_list(ignore, "ignore")

    def run(value: Any) -> str:
        for _, fn in steps:
            value = fn(copy.deepcopy(value))
        return _key(value)

    try:
        baseline = run(example)
    except CaseError:
        raise
    except Exception as exc:
        raise CaseError(f"your function failed on the example itself: {exc!r}") from exc

    result = BlindSpots([], [])
    for keys, value in _leaves(example):
        path = ".".join(str(k) for k in keys)
        if not keys or _covers(skipped, path):
            continue
        seen, ran, crash = False, False, ""
        for changed in _changes(value):
            try:
                after = run(_with(example, keys, changed))
            except Exception as exc:
                crash = crash or repr(exc)
                continue
            ran = True
            if after != baseline:
                seen = True
                break
        if seen:
            result.visible.append(path)
        elif ran:
            result.blind.append(path)
        else:
            result.errors[path] = crash
    return result
