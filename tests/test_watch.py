"""Watching real traffic: the recorder must be invisible to the app, and the report must be right."""
import asyncio
import json
import os

import pytest

import canitknow
from canitknow import CaseError, assert_can_know, check, find_hidden, load_recordings, record, traffic, watch
from canitknow.cli import main


@pytest.fixture(autouse=True)
def recordings(tmp_path, monkeypatch):
    folder = tmp_path / ".canitknow"
    monkeypatch.setenv("CANITKNOW_DIR", str(folder))
    monkeypatch.delenv("CANITKNOW", raising=False)
    monkeypatch.chdir(tmp_path)
    traffic._files.clear()
    return folder


def text_only(result):
    return {"text": result["text"]}


RESULTS = [{"text": "not found", "is_error": False}, {"text": "not found", "is_error": True},
           {"text": "3 customers", "is_error": False}]


# ----------------------------------------------------------- the recorder ----

def test_watch_changes_nothing_and_saves_every_call(recordings, capsys):
    watched = watch(text_only)
    assert [watched(r) for r in RESULTS] == [text_only(r) for r in RESULTS]
    assert watched.__name__ == "text_only"
    (recording,) = load_recordings()
    assert recording.name == "text_only" and recording.function.endswith(":text_only")
    assert recording.calls == [(r, text_only(r)) for r in RESULTS]
    assert (recordings / ".gitignore").read_text(encoding="utf-8").strip().endswith("*")
    notice = capsys.readouterr().err
    assert notice.count("recording calls to text_only") == 1 and "CANITKNOW=off" in notice


def test_the_three_ways_to_write_the_decorator():
    @watch
    def one(x):
        return x

    @watch("tool results")
    def two(x):
        return x

    @watch(name="third", redact=["secret"])
    def three(x):
        return x

    one({"a": 1}), two({"a": 1}), three({"a": 1, "secret": "s"})
    assert sorted(r.name for r in load_recordings()) == ["one", "third", "tool results"]


@pytest.mark.parametrize("word", ["off", "0", "FALSE", "no"])
def test_switching_it_off_with_the_environment(recordings, monkeypatch, word):
    monkeypatch.setenv("CANITKNOW", word)
    assert watch(text_only)(RESULTS[0]) == {"text": "not found"}
    record("by hand", {"a": 1}, "x")
    assert not recordings.exists()


def test_it_stops_at_the_limit_and_counts_calls_from_earlier_runs():
    watched = watch(text_only, limit=3)
    for _ in range(5):
        watched(RESULTS[0])
    traffic._files.clear()                       # as if the app had been restarted
    watch(text_only, limit=4)(RESULTS[1])
    watch(text_only, limit=4)(RESULTS[1])
    assert len(load_recordings()[0].calls) == 4


def test_editing_the_function_starts_a_fresh_recording(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(tmp_path))
    module = tmp_path / "edited_adapter.py"

    def run_app(body):
        module.write_text(f"from canitknow import watch\n\n@watch\ndef build(result):\n    return {body}\n",
                          encoding="utf-8")
        scope = {}
        exec(compile(module.read_text(encoding="utf-8"), str(module), "exec"), scope)
        import linecache
        linecache.checkcache(str(module))
        traffic._files.clear()                   # a new run of the app
        for r in RESULTS:
            scope["build"](r)

    run_app("{'text': result['text']}")
    run_app("{'text': result['text']}")
    assert len(load_recordings()[0].calls) == 6 and not find_hidden(load_recordings()[0]).ok
    capsys.readouterr()
    run_app("dict(result)")
    assert "has changed since the last recording" in capsys.readouterr().err
    assert len(load_recordings()[0].calls) == 3 and find_hidden(load_recordings()[0]).ok


def test_clear_deletes_the_recordings_and_nothing_else(recordings, capsys):
    watched = watch(text_only)
    watched(RESULTS[0])
    assert main(["report", "--clear"]) == 0
    assert "Deleted 1 recording in" in capsys.readouterr().out
    assert [p.name for p in recordings.iterdir()] == [".gitignore"]
    assert main(["report", "--clear"]) == 0 and main(["report"]) == 2


def test_a_recorder_that_cannot_write_never_breaks_the_app(tmp_path, monkeypatch):
    blocker = tmp_path / "a_file_not_a_folder"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("CANITKNOW_DIR", str(blocker))
    assert watch(text_only)(RESULTS[0]) == {"text": "not found"}
    record("by hand", object(), object())


def test_errors_of_the_app_still_come_through_and_are_not_recorded():
    @watch
    def fragile(result):
        return result["missing"]

    with pytest.raises(KeyError):
        fragile({"text": "x"})
    assert load_recordings() == [] or load_recordings()[0].calls == []


def test_the_input_is_saved_as_it_was_before_the_function_changed_it():
    @watch
    def greedy(result):
        result.pop("is_error")
        return result

    greedy({"text": "x", "is_error": True})
    assert load_recordings()[0].calls == [({"text": "x", "is_error": True}, {"text": "x"})]


def test_async_functions_methods_and_several_arguments():
    @watch
    async def later(result):
        return result["text"]

    class Adapter:
        @watch
        def build(self, result, style="short"):
            return f"{style}: {result['text']}"

        @watch
        def one(self, result):
            return result["text"]

    assert asyncio.run(later({"text": "hi"})) == "hi"
    assert Adapter().build({"text": "hi"}, style="long") == "long: hi"
    assert Adapter().one({"text": "hi"}) == "hi"
    calls = {r.name: r.calls for r in load_recordings()}
    assert calls["later"] == [({"text": "hi"}, "hi")]
    assert calls["build"] == [({"result": {"text": "hi"}, "style": "long"}, "long: hi")]
    assert calls["one"] == [({"text": "hi"}, "hi")]


def test_redacted_fields_are_unreadable_but_still_comparable():
    watched = watch(text_only, redact=["customer.email"])
    for email in ("a@example.com", "a@example.com", "b@example.com"):
        watched({"text": "x", "customer": {"email": email, "plan": "pro"}})
    saved = [situation["customer"]["email"] for situation, _ in load_recordings()[0].calls]
    assert "example.com" not in json.dumps(saved) and all(s.startswith("<redacted ") for s in saved)
    assert saved[0] == saved[1] != saved[2]


def test_record_by_hand_and_objects_as_input():
    class Result:
        def __init__(self, text, failed):
            self.text, self.failed = text, failed

    record("search", Result("not found", False), "not found")
    record("search", Result("not found", True), "not found")
    report = find_hidden(load_recordings()[0])
    assert [h.field for h in report.hidden] == ["<Result>.failed"]


def test_check_on_a_watched_function_does_not_add_to_the_recordings():
    watched = watch(text_only)
    cases = [{"situation": RESULTS[0], "decision": "a"}, {"situation": RESULTS[1], "decision": "b"}]
    assert not check(cases, watched).can_know
    assert load_recordings() == []


def test_watch_refuses_things_that_are_not_functions():
    with pytest.raises(CaseError, match="goes on a function"):
        watch(42)


# ------------------------------------------------------------- the report ----

def test_the_demo_traffic_gives_the_findings_the_readme_talks_about():
    _, calls = traffic.demo_calls()
    report = find_hidden(calls, name="to_agent_input")
    assert [h.field for h in report.hidden] == ["is_error", "more_pages", "total"]
    assert sorted(h.field for h in report.noise) == ["request_id", "took_ms"]
    assert report.visible == ["text"] and report.calls == 400 and not report.ok
    flag = report.hidden[0]
    assert flag.sees == {"text": "not found"} and [v for v, _ in flag.seen_with] == [False, True]
    assert sum(n for _, n in flag.seen_with) == flag.calls
    out = str(report)
    assert "3 fields changed while the agent saw exactly the same thing" in out
    assert "canitknow report --save-test is_error" in out and "request_id, took_ms" in out
    assert "canitknow ignore is_error" in out and "--for-agent" in out and "--html" in out and report.cut == []


def test_nothing_hidden_when_everything_gets_through():
    report = find_hidden([(r, dict(r)) for r in RESULTS])
    assert report.ok and report.hidden == [] and "Nothing important was hidden" in str(report)


def test_ignoring_a_field_also_ignores_what_is_inside_it():
    calls = [({"text": "x", "meta": {"failed": f, "tries": f + 1}}, "x") for f in (0, 1)]
    assert [h.field for h in find_hidden(calls).hidden] == ["meta.failed"]
    assert find_hidden(calls).hidden[0].same_as == ["meta.tries"]
    assert find_hidden(calls, ignore=["meta"]).ok


def test_one_call_is_not_enough_and_says_so():
    assert "not enough to compare" in str(find_hidden([(RESULTS[0], "x")]))
    assert find_hidden([]).ok


def test_long_content_is_a_finding_not_noise():
    notes = [f"note {n}: " + "the customer asked about the invoice " * 3 + f"and wants answer {n}" for n in range(30)]
    calls = [({"note": text, "request_id": f"r{n}"}, "a note was added") for n, text in enumerate(notes)]
    report = find_hidden(calls)
    assert [h.field for h in report.hidden] == ["note"] and [h.field for h in report.noise] == ["request_id"]


# ---------------------------------------------------------------- cut short ----

FILES = [f"file {n}: " + "same start " * 20 + f"ending number {n} " * 3 for n in range(30)]


def test_a_text_cut_without_a_marker_is_reported_in_plain_words():
    calls = [({"content": text, "request_id": f"r{n}"}, text[:100]) for n, text in enumerate(FILES)]
    report = find_hidden(calls)
    (cut,) = report.cut
    assert (cut.field, cut.calls, cut.of, cut.at, cut.mattered) == ("content", 30, 30, 100, 0)
    assert FILES[0].startswith(FILES[0][:60] + cut.kept[-40:]) or cut.kept in FILES[0]
    assert not report.ok and report.hidden == []
    out = str(report)
    assert "1 text was cut short without telling the agent" in out
    assert "content was cut at 100 characters in 30 of 30 calls." in out
    assert "canitknow ignore content" in out and "--save-test" not in out


def test_a_cut_that_hid_the_only_difference_is_said_once_as_a_cut():
    calls = [({"content": text}, text[:100]) for text in FILES]
    calls += [({"content": FILES[0] + " Error: one file is missing"}, FILES[0][:100])]
    report = find_hidden(calls)
    assert report.hidden == [] and report.cut[0].mattered == 2
    assert "what was left looked exactly like a different result" in str(report)
    same_twice = find_hidden([({"content": FILES[0]}, FILES[0][:100])] * 2)
    assert same_twice.cut[0].mattered == 0          # the same call twice is not a mix-up


@pytest.mark.parametrize("shorten", [
    lambda t: t,                                            # not cut at all
    lambda t: t[:100] + " [cut: 300 more characters]",      # cut, and the agent is told
    lambda t: t.strip() + "\n",                             # only white space differs
    lambda t: {"summary": "a file", "size": len(t)},         # replaced, not cut
])
def test_whole_marked_or_replaced_texts_are_not_called_cut(shorten):
    assert find_hidden([({"content": text}, shorten(text)) for text in FILES]).cut == []


@pytest.mark.parametrize("flag", [{"truncated": True}, {"omitted_chars": 300}, {"meta": {"is_partial": "yes"}},
                                  {"has_more": True}])
def test_a_structured_flag_counts_as_telling_the_agent(flag):
    assert find_hidden([({"content": text}, {"text": text[:100], **flag}) for text in FILES]).cut == []
    quiet = find_hidden([({"content": text}, {"text": text[:100], "truncated": False}) for text in FILES])
    assert len(quiet.cut) == 1


def test_the_report_says_how_much_of_the_data_gets_through():
    lean = find_hidden([({"text": f"result {n}", "debug": "x" * 400}, {"text": f"result {n}"}) for n in range(5)])
    assert lean.ok and 0.03 < lean.kept < 0.06
    assert "passes on 4% of the data, by size." in str(lean) and "Nothing important was hidden" in str(lean)
    assert "passes on" not in str(find_hidden([(r, dict(r)) for r in RESULTS]))
    assert "passes on" in str(find_hidden([(r, text_only(r)) for r in RESULTS]))


def test_assert_nothing_hidden_for_test_suites():
    from canitknow import assert_nothing_hidden
    with pytest.raises(AssertionError, match="No recorded calls"):
        assert_nothing_hidden()
    watched = watch(text_only)
    for r in RESULTS:
        watched(r)
    with pytest.raises(AssertionError, match="1. is_error"):
        assert_nothing_hidden()
    assert assert_nothing_hidden(ignore=["is_error"])[0].ok


def test_cut_text_is_found_inside_lists_and_can_be_ignored():
    calls = [({"content": [{"type": "text", "text": text}], "isError": False}, {"text": text[:80]}) for text in FILES]
    report = find_hidden(calls)
    assert [c.field for c in report.cut] == ["content[0].text"] and report.cut[0].at == 80
    assert find_hidden(calls, ignore=["content"]).ok
    twice = [({"content": [{"text": text}], "structuredContent": {"content": text}}, text[:80]) for text in FILES]
    (cut,) = find_hidden(twice).cut
    assert cut.field == "content[0].text" and cut.same_as == ["structuredContent.content"]
    assert "(same text in: structuredContent.content)" in str(find_hidden(twice))
    clash = twice + [({"content": [{"text": FILES[0] + " Error"}], "structuredContent": {"content": FILES[0] + " Error"}},
                      FILES[0][:80])]
    assert find_hidden(clash).hidden == [] and find_hidden(clash).cut[0].mattered == 2


def test_empty_inputs_are_counted_but_are_not_a_failure():
    calls = [({"rows": []}, ""), ({"rows": [1]}, "1 row"), ({"rows": [1, 2]}, {"text": "  "}), ({"rows": None}, None)]
    report = find_hidden(calls)
    assert report.empty == 3 and "empty input in 3 calls" in str(report)
    assert find_hidden([({"rows": [1]}, "1 row"), ({"rows": [2]}, "2 rows")]).empty == 0


# ------------------------------------------------------- sharing and fixing ----

def test_instructions_for_a_coding_agent_name_the_function_the_findings_and_the_check():
    calls = [(r, text_only(r)) for r in RESULTS * 2]
    text = find_hidden(calls, name="to_agent_input", function="shop.adapters:to_agent_input").for_agent()
    for expected in ("`shop.adapters:to_agent_input`", "**`is_error` is hidden.**", "`false` (2 calls)",
                     "canitknow ignore FIELD", "Keep the `@watch` line", "It must exit with code 0",
                     "canitknow check canitknow_is_error.json --sees shop.adapters:to_agent_input"):
        assert expected in text, expected
    quiet = find_hidden([(r, dict(r)) for r in RESULTS]).for_agent()
    assert "No change is needed" in quiet and "What to do" not in quiet


def test_the_web_page_is_one_file_and_escapes_what_it_shows():
    from canitknow.html import page
    calls = [({"text": "<script>alert(1)</script> not found", "is_error": e}, "<b>not found</b>") for e in (False, True)]
    html = page([find_hidden(calls, name="to <agent>")])
    assert html.startswith("<!doctype html>") and "1 thing our AI agent could not see" in html
    assert "<script" not in html and "<b>not found" not in html and "&lt;b&gt;not found" in html
    assert "to &lt;agent&gt;" in html and "is_error" in html
    assert "http" not in html.replace("https://github.com/DevWebDJ/canitknow", "")     # nothing is loaded from outside
    assert "Nothing important was hidden" in page([find_hidden([(r, dict(r)) for r in RESULTS])])


def test_report_html_and_for_agent_from_the_command_line(tmp_path, capsys):
    watched = watch(text_only)
    for r in RESULTS:
        watched(r)
    capsys.readouterr()
    assert main(["report", "--html"]) == 1
    assert "canitknow-report.html" in capsys.readouterr().out
    assert "is_error" in (tmp_path / "canitknow-report.html").read_text(encoding="utf-8")
    assert main(["report", "--html", "share.html"]) == 1 and (tmp_path / "share.html").exists()
    capsys.readouterr()
    assert main(["report", "--for-agent"]) == 1
    assert "# Fix information hidden from the AI agent in text_only" in capsys.readouterr().out


def test_ignored_fields_are_remembered_in_a_file_you_can_commit(tmp_path, capsys):
    watched = watch(text_only)
    for r in RESULTS:
        watched(r)
    assert main(["report"]) == 1
    assert main(["ignore"]) == 0 and "nothing yet" in capsys.readouterr().out
    assert main(["ignore", "is_error", "took_ms"]) == 0
    assert json.loads((tmp_path / "canitknow.json").read_text(encoding="utf-8")) == {"ignore": ["is_error", "took_ms"]}
    assert main(["ignore", "is_error"]) == 0                     # adding twice changes nothing
    assert json.loads((tmp_path / "canitknow.json").read_text(encoding="utf-8"))["ignore"] == ["is_error", "took_ms"]
    capsys.readouterr()
    assert main(["report"]) == 0
    assert main(["ignore"]) == 0 and "is_error, took_ms" in capsys.readouterr().out
    (tmp_path / "canitknow.json").write_text('{"ignore": "is_error"}', encoding="utf-8")
    assert main(["report"]) == 2 and "canitknow.json" in capsys.readouterr().err


def test_ids_and_counters_are_set_aside_by_name_or_by_shape():
    calls = [({"trace": f"t-{n:04d}", "elapsed": n * 7 + 3, "created_at": "2026-01-01", "ok": n % 2 == 0}, "same")
             for n in range(40)]
    calls[0][0]["created_at"] = "2026-01-02"
    report = find_hidden(calls)
    assert [h.field for h in report.hidden] == ["ok"]
    assert sorted(h.field for h in report.noise) == ["created_at", "elapsed", "trace"]


def test_real_calls_become_a_test_that_fails_until_the_field_gets_through():
    report = find_hidden([(r, text_only(r)) for r in RESULTS * 3])
    cases = report.to_cases("is_error")
    assert [c["name"] for c in cases] == ["is_error = false", "is_error = true"]
    with pytest.raises(AssertionError, match="Let the agent see:  is_error"):
        assert_can_know(cases, text_only)
    assert_can_know(cases, lambda r: {"text": r["text"], "failed": r["is_error"]})
    with pytest.raises(CaseError, match="was not hidden"):
        report.to_cases("text")


def test_find_hidden_refuses_what_it_cannot_read():
    with pytest.raises(CaseError, match="needs pairs"):
        find_hidden([1, 2])
    with pytest.raises(CaseError, match="must be a list of field names"):
        find_hidden([], ignore="x")


# ----------------------------------------------------------- command line ----

def test_report_without_recordings_explains_what_to_do(capsys):
    assert main(["report"]) == 2
    err = capsys.readouterr().err
    assert "@watch" in err and "canitknow report --demo" in err


def test_report_demo(capsys):
    assert main(["report", "--demo"]) == 0
    out = capsys.readouterr().out
    assert "is_error was   false in" in out and "put @watch on your function" in out


def test_report_reads_the_folder_and_sets_the_exit_code(capsys, recordings):
    watched = watch(text_only)
    for r in RESULTS * 2:
        watched(r)
    assert main(["report"]) == 1
    assert "1. is_error" in capsys.readouterr().out
    assert main(["report", "--ignore", "is_error"]) == 0
    assert main(["report", str(recordings / "text_only.jsonl")]) == 1


def test_report_json(capsys):
    watched = watch(text_only)
    for r in RESULTS:
        watched(r)
    capsys.readouterr()
    assert main(["report", "--format", "json"]) == 1
    (data,) = json.loads(capsys.readouterr().out)
    assert data["hidden"][0] == {"field": "is_error", "same_as": [], "values": 2, "calls": 2,
                                 "sees": {"text": "not found"},
                                 "seen_with": [{"value": False, "calls": 1}, {"value": True, "calls": 1}]}


def test_save_test_then_check_then_fix(tmp_path, capsys, monkeypatch):
    (tmp_path / "shop_adapters.py").write_text(
        "from canitknow import watch\n\n@watch\ndef to_agent_input(result):\n    return {'text': result['text']}\n",
        encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    import shop_adapters
    for r in RESULTS:
        shop_adapters.to_agent_input(r)
    capsys.readouterr()

    assert main(["report", "--save-test", "is_error"]) == 0
    out = capsys.readouterr().out
    command = "canitknow check canitknow_is_error.json --sees shop_adapters:to_agent_input"
    assert command in out and "real data" in out
    before = len(load_recordings()[0].calls)
    assert main(command.split()[1:]) == 1
    assert len(load_recordings()[0].calls) == before          # the check itself was not recorded

    monkeypatch.setattr(shop_adapters, "to_agent_input", lambda r: dict(r))
    assert main(command.split()[1:]) == 0
    assert main(["report", "--save-test", "text"]) == 2
    assert "was not hidden" in capsys.readouterr().err


def test_a_broken_last_line_is_skipped(recordings):
    watched = watch(text_only)
    for r in RESULTS:
        watched(r)
    with open(recordings / "text_only.jsonl", "a", encoding="utf-8") as handle:
        handle.write('{"in": {"text": "half wri')
    assert len(load_recordings()[0].calls) == 3


def test_everything_is_exported():
    for name in ("watch", "record", "find_hidden", "load_recordings"):
        assert name in canitknow.__all__ and callable(getattr(canitknow, name))
