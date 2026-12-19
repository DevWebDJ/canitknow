import io
import json
import subprocess
import sys

import pytest

from canitknow import CaseError, blind_spots, builtin, load
from canitknow.casefile import builtin_names, parse
from canitknow.cli import main

EXPECTED = {            # example -> (best possible, total, fix fields or None)
    "lookup": (1, 2, ["is_error"]),
    "invoice": (1, 3, ["balance_due", "dispute_open"]),
    "pagination": (1, 2, ["is_last_page"]),
    "triage": (1, 2, ["author_association"]),
    "factory": (1, 2, None),
}


# ----------------------------------------------------------- blind spots ----

PAYLOAD = {"text": "not found", "is_error": True, "meta": {"next_page": "abc", "took_ms": 12}, "items": []}


def to_agent_input(result):
    return {"text": result["text"], "count": len(result["items"])}


def test_blind_spots_lists_fields_the_agent_never_sees():
    result = blind_spots(PAYLOAD, to_agent_input)
    assert result.blind == ["is_error", "meta.next_page", "meta.took_ms"]
    assert result.visible == ["text", "items"]
    assert result.errors == {} and bool(result)
    out = str(result)
    assert "blind to 3 of 5 fields" in out and "is_error" in out and "It does see: text, items" in out


def test_blind_spots_with_nothing_hidden():
    result = blind_spots({"a": 1, "b": "x", "c": None, "d": False}, lambda r: r)
    assert result.blind == [] and not result
    assert "can see a change in all 4 fields" in str(result)


def test_blind_spots_follows_a_chain_of_steps_and_ignores_fields():
    result = blind_spots(PAYLOAD, [lambda r: {**r, "meta": None}, to_agent_input], ignore=["meta.took_ms"])
    assert result.blind == ["is_error", "meta.next_page"]


def test_blind_spots_reports_crashes_separately():
    def fragile(result):
        assert result["limit"] is None, "limit must stay empty"
        return {"n": len(result["text"])}

    result = blind_spots({"text": "hello", "limit": None, "flag": True}, fragile)
    assert result.blind == ["flag"] and result.visible == ["text"] and "limit" in result.errors
    assert "crashed" in str(result)


def test_blind_spots_handles_keys_with_dots():
    assert blind_spots({"v1.0": 1}, lambda r: r).visible == ["v1.0"]


def test_blind_spots_does_not_change_the_example():
    before = json.dumps(PAYLOAD)
    blind_spots(PAYLOAD, to_agent_input)
    assert json.dumps(PAYLOAD) == before


def test_blind_spots_needs_a_dict_and_a_working_function():
    with pytest.raises(CaseError, match="needs a dict"):
        blind_spots("text", to_agent_input)
    with pytest.raises(CaseError, match="failed on the example itself"):
        blind_spots({"x": 1}, to_agent_input)


# ------------------------------------------------------------ case files ----

def test_all_builtin_examples_give_the_documented_result():
    assert set(EXPECTED) <= set(builtin_names())
    for name, (best, total, fix) in EXPECTED.items():
        report = builtin(name).check()
        assert (report.best_possible, report.total) == (best, total), name
        assert (report.fix.fields if report.fix else None) == fix, name
        if fix:
            assert builtin(name).check(add=tuple(fix)).can_know, name
    assert builtin("factory").check().unknowable


def test_every_shipped_example_shows_a_real_mix_up():
    for name in builtin_names():          # also guards examples added by contributors
        report = builtin(name).check()
        assert not report.can_know, f"{name}: the example should show a mix-up"
        assert report.fix or report.unknowable, name


def test_builtin_examples_explain_themselves():
    for name in builtin_names():
        example = builtin(name)
        assert example.title and example.question and example.about, name
        assert all("name" in case for case in example.cases), name


def test_case_file_from_disk(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({
        "cases": [
            {"name": "a", "situation": {"text": "x", "flag": 0, "request_id": "r1"}, "decision": "1"},
            {"name": "b", "situation": {"text": "x", "flag": 1, "request_id": "r2"}, "decision": "2"},
        ],
        "pipeline": [{"name": "strip", "keep": ["text", "request_id"]}],
        "ignore": ["request_id"],
        "fields": {"flag": 3},
    }), encoding="utf-8")
    report = load(str(path)).check()
    assert not report.can_know and report.fix.fields == ["flag"] and report.fix.cost == 3


def test_case_file_can_be_a_bare_list_of_captured_cases():
    report = parse([{"sees": "same", "decision": "a"}, {"sees": "same", "decision": "b"}]).check()
    assert not report.can_know


@pytest.mark.parametrize("data,message", [
    ("text", "expected a JSON object"),
    ({"cases": []}, "at least 2 cases"),
    ({"case": []}, "unknown key"),
    ({"cases": {}}, "must be a list"),
    ({"cases": [], "pipeline": [{"name": "x"}]}, "exactly one of"),
    ({"cases": [], "pipeline": [{"keep": ["a"], "drop": ["b"]}]}, "exactly one of"),
    ({"cases": [], "fields": 3}, "must be a list of names"),
])
def test_case_file_errors_are_clear(data, message):
    with pytest.raises(CaseError, match=message):
        parse(data).check()


def test_missing_and_broken_files(tmp_path):
    with pytest.raises(CaseError, match="cannot read"):
        load(str(tmp_path / "nope.json"))
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(CaseError, match="not valid JSON"):
        load(str(broken))
    with pytest.raises(CaseError, match="no built-in example"):
        builtin("nope")


# ------------------------------------------------------------------- CLI ----

def run(*argv):
    out = io.StringIO()
    code = main(list(argv), out=out)
    return code, out.getvalue()


def write_cases(tmp_path, pipeline=True):
    data = {"cases": [
        {"name": "empty", "situation": {"text": "not found", "is_error": False}, "decision": "a"},
        {"name": "failed", "situation": {"text": "not found", "is_error": True}, "decision": "b"},
    ]}
    if pipeline:
        data["pipeline"] = [{"name": "to_text", "keep": ["text"]}]
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_cli_demo_tells_the_story():
    code, out = run("demo")
    assert code == 0
    for expected in ["Nothing matched, or the lookup failed?", "✗ NO", "dropped: is_error",
                     "canitknow demo lookup --add is_error", "canitknow demo --list"]:
        assert expected in out, expected


def test_cli_demo_fix_and_list():
    code, out = run("demo", "lookup", "--add", "is_error")
    assert code == 0 and "✓ YES" in out
    code, out = run("demo", "--list")
    assert code == 0 and all(name in out for name in EXPECTED)
    assert out.index("lookup") < out.index("invoice") < out.index("factory")


def test_cli_check_exit_codes_and_formats(tmp_path):
    path = write_cases(tmp_path)
    code, out = run("check", path)
    assert code == 1 and "✗ NO" in out
    code, out = run("check", path, "--add", "is_error")
    assert code == 0 and "✓ YES" in out
    code, out = run("check", path, "--format", "json")
    assert code == 1 and json.loads(out)["fix"]["fields"] == ["is_error"]
    code, out = run("check", path, "--format", "md")
    assert code == 1 and out.startswith("### :x:")


def test_cli_check_with_your_own_function(tmp_path, monkeypatch):
    (tmp_path / "myadapter.py").write_text(
        "def lossy(r):\n    return {'text': r['text']}\n\n"
        "def faithful(r):\n    return dict(r)\n\nNOT_A_FUNCTION = 1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    path = write_cases(tmp_path, pipeline=False)
    assert run("check", path, "--sees", "myadapter:lossy")[0] == 1
    assert run("check", path, "--sees", "myadapter:faithful")[0] == 0
    assert run("check", path)[0] == 2                                  # nothing to run
    assert run("check", path, "--sees", "myadapter:missing")[0] == 2
    assert run("check", path, "--sees", "myadapter")[0] == 2
    assert run("check", path, "--sees", "no_such_module:f")[0] == 2
    assert run("check", path, "--sees", "myadapter:NOT_A_FUNCTION")[0] == 2


def test_cli_ignore_exposes_identifier_only_separation(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([
        {"situation": {"id": 1, "paid": True}, "sees": {"id": 1}, "decision": "skip"},
        {"situation": {"id": 2, "paid": False}, "sees": {"id": 2}, "decision": "remind"},
    ]), encoding="utf-8")
    code, out = run("check", str(path))
    assert code == 0 and "Careful:" in out
    assert run("check", str(path), "--ignore", "id")[0] == 1


def test_cli_blind(tmp_path, monkeypatch):
    (tmp_path / "myadapter2.py").write_text("def lossy(r):\n    return {'text': r['text']}\n", encoding="utf-8")
    payload = tmp_path / "payload.json"
    payload.write_text(json.dumps({"text": "hi", "is_error": False}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    code, out = run("blind", str(payload), "--sees", "myadapter2:lossy")
    assert code == 1 and "blind to 1 of 2 fields" in out
    code, out = run("blind", str(payload), "--sees", "myadapter2:lossy", "--format", "json")
    assert json.loads(out)["blind"] == ["is_error"]
    assert run("blind", str(tmp_path / "nope.json"), "--sees", "myadapter2:lossy")[0] == 2


def test_cli_without_arguments_shows_help():
    code, out = run()
    assert code == 0 and "canitknow demo" in out


def test_cli_runs_as_a_module_and_survives_a_plain_ascii_pipe():
    env = {"PYTHONIOENCODING": "ascii", "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", ""),
           "PATH": __import__("os").environ.get("PATH", "")}
    done = subprocess.run([sys.executable, "-m", "canitknow", "demo", "invoice"],
                          capture_output=True, env=env, timeout=60)
    assert done.returncode == 0, done.stderr
    assert "Best possible score: 1 of 3" in done.stdout.decode("utf-8")
