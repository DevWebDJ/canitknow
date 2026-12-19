"""Case files: describe a check in plain JSON, no Python needed.

    {
      "title": "Nothing matched, or the lookup failed?",
      "cases": [
        {"name": "...", "situation": {...}, "decision": "..."},
        ...
      ],
      "pipeline": [                       optional: the steps your data goes through
        {"name": "to_agent_input", "keep": ["text"]},
        {"name": "summarize", "drop": ["balance"]}
      ],
      "fields": {"is_error": 1},          optional: fields allowed in a fix, with costs
      "ignore": ["request_id"]            optional: identifiers and timestamps
    }

Instead of "pipeline", each case may carry a captured "sees" value: that is how
you check code written in any language.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from .core import CaseError, Report, _covers, _field_list, check, flatten

__all__ = ["CaseFile", "load", "builtin", "builtin_names", "keep", "drop"]

TOP_KEYS = {"title", "question", "about", "inspired_by", "cases", "pipeline", "fields", "ignore"}


def keep(*fields: str) -> Callable[[Any], Any]:
    """A step that passes on only these fields (dotted paths reach inside objects)."""
    wanted = _field_list(fields, "keep")

    def step(value: Any) -> Any:
        return _rebuild({p: v for p, v in flatten(value).items() if _covers(wanted, p)})
    step.__name__ = "keep " + ", ".join(fields)
    return step


def drop(*fields: str) -> Callable[[Any], Any]:
    """A step that removes these fields and passes on the rest."""
    unwanted = _field_list(fields, "drop")

    def step(value: Any) -> Any:
        return _rebuild({p: v for p, v in flatten(value).items() if not _covers(unwanted, p)})
    step.__name__ = "drop " + ", ".join(fields)
    return step


def _rebuild(flat: Mapping[str, Any]) -> Any:
    if list(flat) == [""]:
        return flat[""]
    out: dict = {}
    for path, value in flat.items():
        node = out
        *parents, last = path.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[last] = value
    return out


@dataclass
class CaseFile:
    cases: list
    title: str = ""
    question: str = ""
    about: str = ""
    inspired_by: str = ""
    pipeline: list = field(default_factory=list)      # [(name, function)]
    fields: Optional[dict] = None
    ignore: list = field(default_factory=list)

    def check(self, sees: Any = None, add: tuple = ()) -> Report:
        steps = sees if sees is not None else (self.pipeline or None)
        return check(self.cases, steps, ignore=self.ignore,
                     fields=None if self.fields is None else list(self.fields),
                     costs=self.fields, add=add)


def parse(data: Any, origin: str = "case file") -> CaseFile:
    if isinstance(data, list):
        data = {"cases": data}
    if not isinstance(data, Mapping):
        raise CaseError(f"{origin}: expected a JSON object with a \"cases\" list")
    unknown = set(data) - TOP_KEYS
    if unknown:
        raise CaseError(f"{origin}: unknown key(s) {sorted(unknown)}. Allowed: {sorted(TOP_KEYS)}")
    if not isinstance(data.get("cases"), list):
        raise CaseError(f"{origin}: \"cases\" must be a list")
    pipeline = []
    for n, step in enumerate(data.get("pipeline") or [], 1):
        if not isinstance(step, Mapping) or ("keep" in step) == ("drop" in step):
            raise CaseError(f"{origin}: pipeline step {n} needs exactly one of \"keep\" or \"drop\"")
        maker, key = (keep, "keep") if "keep" in step else (drop, "drop")
        fn = maker(*_names(step[key], f'{origin}: pipeline step {n}: "{key}"'))
        pipeline.append((str(step.get("name") or fn.__name__), fn))
    fields = data.get("fields")
    if isinstance(fields, list):
        fields = {name: 1 for name in _names(fields, f'{origin}: "fields"')}
    if fields is not None and not isinstance(fields, Mapping):
        raise CaseError(f"{origin}: \"fields\" must be a list of names or a {{name: cost}} object")
    ignore = _names(data.get("ignore") or [], f'{origin}: "ignore"')
    return CaseFile(cases=list(data["cases"]), title=str(data.get("title", "")),
                    question=str(data.get("question", "")), about=str(data.get("about", "")),
                    inspired_by=str(data.get("inspired_by", "")), pipeline=pipeline,
                    fields=None if fields is None else dict(fields),
                    ignore=ignore)


def _names(value: Any, where: str) -> list:
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise CaseError(f'{where} must be a list of field names, like ["is_error"]')
    return value


def read_json(path: str) -> Any:
    """Read a JSON file, with an error message a person can act on."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise CaseError(f"cannot read {path}: {exc.strerror or exc}") from exc
    except UnicodeDecodeError:
        raise CaseError(f"{path}: this file is not saved as UTF-8. Save it as UTF-8 and try again. "
                        "(Windows PowerShell 5 writes UTF-16 with `>`: "
                        "use `| Out-File -Encoding utf8` instead.)") from None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise CaseError(f"{path}: not valid JSON ({exc.msg}, line {exc.lineno})") from exc


def load(path: str) -> CaseFile:
    """Read a case file from disk."""
    return parse(read_json(path), str(path))


def builtin_names() -> list[str]:
    files = resources.files("canitknow").joinpath("cases")
    return sorted(f.name[:-5] for f in files.iterdir() if f.name.endswith(".json"))


def builtin(name: str) -> CaseFile:
    """One of the example case files that ship with the package."""
    if name not in builtin_names():
        raise CaseError(f"no built-in example named {name!r}. Try one of: {', '.join(builtin_names())}")
    text = resources.files("canitknow").joinpath("cases", name + ".json").read_text(encoding="utf-8")
    return parse(json.loads(text), name)
