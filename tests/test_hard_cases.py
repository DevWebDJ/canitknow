"""Cases that once gave a wrong answer. Each test is a mistake the tool must not repeat."""
import dataclasses
import json
import time

import pytest

from canitknow import CaseError, blind_spots, check, keep
from canitknow.cli import main

EMPTY = {"name": "search worked, found nothing", "decision": "say that nothing matched"}
CRASH = {"name": "search crashed", "decision": "say the search failed"}


def pair(a, b):
    return [{**EMPTY, "situation": a}, {**CRASH, "situation": b}]


CASES = pair({"text": "not found", "is_error": False}, {"text": "not found", "is_error": True})


def text_only(s):
    return {"text": s["text"]}


# ---------------------------------------------------------------- the fix ----

def test_the_fix_prefers_a_real_field_over_an_id_or_a_timestamp():
    cases = pair({"id": "call_01", "created_at": "2026-01-01T10:00:00Z", "text": "not found", "is_error": False},
                 {"id": "call_02", "created_at": "2026-01-01T10:00:07Z", "text": "not found", "is_error": True})
    assert check(cases, text_only).fix.fields == ["is_error"]


def test_a_fix_that_can_only_be_an_id_comes_with_a_warning():
    report = check(pair({"request_id": "a", "text": "x"}, {"request_id": "b", "text": "x"}), text_only)
    assert report.fix.fields == ["request_id"]
    assert any("identifier" in w for w in report.warnings)


def test_report_fix_is_always_there_and_empty_when_nothing_is_needed():
    report = check(CASES, lambda s: s)
    assert report.can_know and not report.fix and report.fix.fields == []
    assert report.to_dict()["fix"] is None


def test_allow_list_covers_nested_fields():
    cases = pair({"text": "x", "meta": {"failed": False}}, {"text": "x", "meta": {"failed": True}})
    assert check(cases, text_only, fields=["meta"]).fix.fields == ["meta.failed"]


def test_a_hidden_field_is_not_reported_as_missing_from_the_system():
    report = check(CASES, text_only, fields=["text"])
    assert report.unknowable == [] and report.blocked == ["is_error"]
    assert "not in your system" not in str(report) and "not in your system" not in report.to_markdown().lower()
    assert "is_error" in str(report) and "is_error" in report.to_markdown()


@pytest.mark.parametrize("a, b, sees", [
    ("OK: not found", "ERROR: not found", lambda s: s.split(": ")[1]),
    (["ok", "not found"], ["error", "not found"], lambda s: s[1]),
])
def test_situations_that_are_not_dicts_are_not_called_unknowable(a, b, sees):
    report = check(pair(a, b), sees)
    assert not report.can_know and report.unknowable == [] and not report.fix
    assert "not in your system" not in str(report) and "are not dicts" in str(report)


# ------------------------------------------------- what counts as "the same" ----

class Message:
    def __init__(self, text):
        self.text = text


@dataclasses.dataclass
class Prompt:
    text: str


@pytest.mark.parametrize("sees", [
    lambda s: Message(s["text"]),
    lambda s: {"msg": Message(s["text"])},
    lambda s: [Prompt(s["text"])],
])
def test_objects_are_compared_by_their_content_not_their_address(sees):
    assert not check(CASES, sees).can_know
    assert check(CASES, lambda s: Message(str(s))).can_know


def test_a_value_with_nothing_to_compare_is_refused():
    with pytest.raises(CaseError, match="cannot compare"):
        check(CASES, lambda s: object())


def test_the_order_of_keys_never_matters_even_with_mixed_key_types():
    cases = [{"decision": "a", "sees": {1: "a", "b": 2}}, {"decision": "b", "sees": {"b": 2, 1: "a"}}]
    assert not check(cases).can_know


def test_an_empty_situation_does_not_invent_a_whole_value_field():
    report = check(pair({}, {"x": 1}), lambda s: "same")
    assert report.steps[1].dropped == ["x"] and report.fix.fields == ["x"]


# ------------------------------------------------------- wrong kind of input ----

@pytest.mark.parametrize("option", ["ignore", "fields", "add"])
def test_a_single_name_instead_of_a_list_is_refused_not_split_into_letters(option):
    with pytest.raises(CaseError, match="must be a list of field names"):
        check(CASES, text_only, **{option: "is_error"})


def test_keep_and_drop_refuse_anything_but_names():
    with pytest.raises(CaseError, match="must be a list of field names"):
        keep(1)


@pytest.mark.parametrize("patch", [
    {"pipeline": [{"name": "to_text", "drop": "is_error"}]},
    {"pipeline": [{"name": "to_text", "keep": [1]}]},
    {"pipeline": [{"name": "to_text", "keep": ["text"]}], "ignore": "request_id"},
    {"pipeline": [{"name": "to_text", "keep": ["text"]}], "fields": [1]},
])
def test_case_file_with_a_wrong_list_gives_a_message_and_exit_code_2(tmp_path, capsys, patch):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": CASES, **patch}), encoding="utf-8")
    assert main(["check", str(path)]) == 2
    assert "must be a list of field names" in capsys.readouterr().err


def test_names_may_be_numbers_and_duplicates_stay_unique():
    cases = [{"name": n, "decision": d, "sees": "same"} for n, d in
             [("x", 1), ("x", 2), ("x", 3), ("x (2)", 4), (7, 5)]]
    names = check(cases).mixups[0].cases
    assert len(set(names)) == 5 and "7" in names and str(check(cases))


def test_one_named_step_can_be_given_as_a_pair():
    assert [s.name for s in check(CASES, ("to_text", text_only)).steps] == ["your data", "to_text"]


# ---------------------------------------------------------------- the CLI ----

def write(tmp_path, name, data, encoding="utf-8"):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding=encoding)
    return str(path)


def test_files_saved_by_windows_tools_are_read_or_explained(tmp_path, capsys):
    data = {"cases": CASES, "pipeline": [{"name": "to_text", "keep": ["text"]}]}
    assert main(["check", write(tmp_path, "bom.json", data, "utf-8-sig")]) == 1
    capsys.readouterr()
    assert main(["check", write(tmp_path, "utf16.json", data, "utf-16")]) == 2
    assert "not saved as UTF-8" in capsys.readouterr().err
    assert main(["blind", write(tmp_path, "p16.json", {"a": 1}, "utf-16"), "--sees", "json:dumps"]) == 2
    assert "not saved as UTF-8" in capsys.readouterr().err


@pytest.mark.parametrize("spec, message", [
    ("./adapters.py:fn", "not a file path"),
    ("..adapters:fn", "not a file path"),
    ("broken_module:fn", "cannot import"),
])
def test_a_bad_sees_option_gives_a_message_not_a_traceback(tmp_path, capsys, monkeypatch, spec, message):
    (tmp_path / "broken_module.py").write_text("def oops(:\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert main(["check", write(tmp_path, "cases.json", CASES), "--sees", spec]) == 2
    assert message in capsys.readouterr().err


def test_cli_says_how_to_tell_it_what_the_agent_sees(tmp_path, capsys):
    assert main(["check", write(tmp_path, "cases.json", CASES)]) == 2
    err = capsys.readouterr().err
    assert "--sees module:function" in err and "second argument" not in err


def test_blind_needs_one_json_object(tmp_path, capsys):
    assert main(["blind", write(tmp_path, "list.json", [1, 2]), "--sees", "json:dumps"]) == 2
    assert "one JSON object" in capsys.readouterr().err


def test_markdown_can_be_printed_anywhere():
    for report in (check(CASES, text_only), check(CASES, lambda s: s),
                   check(pair({"request_id": "a", "text": "x"}, {"request_id": "b", "text": "x"}), lambda s: s)):
        report.to_markdown().encode("ascii")


# ------------------------------------------------------------ blind_spots ----

def test_blind_spots_sees_fields_that_are_only_partly_used():
    payload = {"text": "x" * 600, "items": [1, 2, 3, 4, 5], "took_ms": 212,
               "meta": {"request_id": "r1", "trace": "t"}}

    def to_agent(r):
        return {"text": r["text"][:500], "first_items": r["items"][:3], "slow": r["took_ms"] > 1000}

    result = blind_spots(payload, to_agent)
    assert result.visible == ["text", "items", "took_ms"]
    assert result.blind == ["meta.request_id", "meta.trace"]
    assert blind_spots(payload, to_agent, ignore=["meta"]).blind == []


def test_blind_spots_accepts_keys_that_are_not_text():
    result = blind_spots({1: "a", "text": "b"}, lambda s: s["text"])
    assert result.blind == ["1"] and result.visible == ["text"] and result.errors == {}


def test_blind_spots_wording_for_one_field_and_for_none():
    assert "the only field" in str(blind_spots({"a": 1}, lambda s: s))
    assert "no fields" in str(blind_spots({}, lambda s: s))
    assert "blind to 1 of 1 field\n" in str(blind_spots({"a": 1}, lambda s: 0)) + "\n"


# ------------------------------------------------------------------ speed ----

def test_many_cases_and_many_fields_stay_fast():
    cases = [{"name": f"c{i}", "decision": i % 3,
              "situation": {f"f{k}": (i >> k) & 1 for k in range(18)}} for i in range(400)]
    started = time.perf_counter()
    report = check(cases, lambda s: "same")
    assert time.perf_counter() - started < 20
    assert report.best_possible == 134 and report.fix.best_possible_after == 400
