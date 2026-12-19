"""`canitknow run` and `import canitknow.auto`: what a tool returned against what the model was sent."""
import asyncio
import importlib.util
import json
import os
import subprocess
import sys
import types

import pytest

from canitknow import Recording, find_hidden
from canitknow import auto
from canitknow.auto import _returned, _sent, _tool_result, tool_results_in, watch_tool
from canitknow.cli import main
from canitknow.traffic import arrived, load_recordings

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.join(HERE, "agents")
LOG = "\n".join(f"10:{n:02d} INFO batch {n} processed, all payments accepted" for n in range(30)) + \
      "\n10:30 FATAL card processor rejected batch 30"


@pytest.fixture(autouse=True)
def fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("CANITKNOW_DIR", str(tmp_path / ".canitknow"))
    monkeypatch.delenv("CANITKNOW", raising=False)
    monkeypatch.chdir(tmp_path)
    auto._reset()
    yield
    auto._reset()


def tool(pairs, api="anthropic", ignore=(), name="tool find_orders"):
    return find_hidden(Recording(name, "", list(pairs), kind="tool", api=api), ignore=ignore)


def raw(text="", error=False, structured=None, attachments=None):
    out = {"isError": error, "text": text}
    if structured is not None:
        out["structuredContent"] = structured
    if attachments:
        out["attachments"] = attachments
    return out


def what(traffic):
    return [d.what for d in traffic.dropped if not d.minor]


# ------------------------------------------------- reading a request body ----

def test_anthropic_request():
    body = {"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"},
                                          {"type": "tool_use", "id": "t1", "name": "find_orders", "input": {"c": 1}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "none",
                                      "is_error": True, "cache_control": {"type": "ephemeral"}}]}]}
    assert tool_results_in(body) == [("t1", "find_orders", {"c": 1}, {"content": "none", "is_error": True},
                                     "anthropic")]


def test_openai_chat_request():
    body = {"messages": [
        {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                                              "function": {"name": "find_orders", "arguments": '{"c": 1}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "none"}]}
    assert tool_results_in(body) == [("c1", "find_orders", {"c": 1}, {"content": "none"}, "openai-chat")]


def test_openai_responses_request():
    body = {"input": [{"role": "user", "content": "hi"},
                      {"type": "function_call", "call_id": "c1", "name": "find_orders", "arguments": "{}"},
                      {"type": "function_call_output", "call_id": "c1", "output": "none"}]}
    assert tool_results_in(body) == [("c1", "find_orders", {}, {"output": "none"}, "openai-responses")]


def test_requests_without_tool_results_are_left_alone():
    assert tool_results_in({"messages": [{"role": "user", "content": "hi"}]}) == []
    assert tool_results_in({"input": "hi"}) == []
    assert tool_results_in([1, 2]) == []
    assert tool_results_in({"messages": "broken", "input": 3}) == []


def test_a_tool_message_without_ids_still_counts():
    body = {"messages": [{"role": "tool", "tool_name": "find_orders", "content": "none"}]}
    [(call_id, name, _, sees, _)] = tool_results_in(body)
    assert (name, sees) == ("find_orders", {"content": "none"}) and call_id


# ------------------------------------------------------- the MCP result ----

def test_mcp_result_is_saved_in_a_small_shape():
    result = {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"},
                          {"type": "image", "data": "QUJD", "mimeType": "image/png"},
                          {"type": "resource", "resource": {"uri": "file:///x.txt", "text": "inside"}}],
              "structuredContent": {"total": 2}, "isError": True}
    assert _tool_result(result) == {
        "isError": True, "text": "a\nb", "structuredContent": {"total": 2},
        "attachments": [{"type": "image", "mimeType": "image/png", "size": 4},
                        {"type": "resource", "uri": "file:///x.txt", "text": "inside"}]}


def test_mcp_result_without_content_is_not_a_tool_result():
    assert _tool_result({"resultType": "input_required"}) is None
    assert _tool_result("text") is None


# --------------------------------------------------------- cut or whole ----

def test_arrived_whole_even_when_wrapped_or_escaped():
    text = 'He said "yes" on line one\nand "no" on line two, quite clearly.'
    assert arrived(text, [text])[0] == "whole"
    assert arrived(text, ["Result: " + text + " (end)"])[0] == "whole"
    assert arrived(text, [json.dumps({"output": text})])[0] == "whole"
    assert arrived(text + "\n", [text])[0] == "whole"


def test_arrived_cut():
    how, kept, removed = arrived(LOG, [LOG[:500]])
    assert how == "cut" and len(kept) == 500 and kept + removed == LOG
    assert arrived(LOG, ['{"output": "' + json.dumps(LOG[:500])[1:-1] + '"}'])[0] == "cut"


def test_arrived_cut_but_told():
    assert arrived(LOG, [LOG[:500] + "... [truncated]"])[0] == "told"
    assert arrived(LOG, [LOG[:500] + f"\n[cut: {len(LOG) - 500} more characters]"])[0] == "told"
    assert arrived(LOG, [LOG[:500] + "…"])[0] == "told"


def test_arrived_middle_removed():
    assert arrived(LOG, [LOG[:300] + LOG[-200:]])[0] == "cut"
    assert arrived(LOG, [LOG[:300] + "\n[... 900 characters omitted ...]\n" + LOG[-200:]])[0] == "told"


def test_a_different_text_that_starts_the_same_is_not_called_a_cut():
    other = LOG[:60] + " and then something else entirely, for a long while. " * 8
    assert arrived(LOG, [other])[0] == "no"
    assert arrived(LOG, ["nothing in common"])[0] == "no"


# ----------------------------------------------------------- error flag ----

def test_error_flag_lost_in_the_anthropic_format():
    t = tool([(raw("No orders found."), {"content": "No orders found."}),
              (raw("No orders found.", error=True), {"content": "No orders found."})])
    [d] = t.dropped
    assert (d.what, d.calls, d.of, d.like_success, d.unsaid, d.minor) == ("error flag", 1, 1, 1, 1, False)
    assert not t.ok and not t.hidden          # said once, not also as "isError changed"
    assert "did not reach the model" in str(t) and "after a success" in str(t)


def test_error_flag_passed_on():
    t = tool([(raw("boom", error=True), {"content": "boom", "is_error": True}),
              (raw("fine"), {"content": "fine"})])
    assert t.ok and not t.dropped


def test_error_flag_lost_but_the_text_says_so_is_a_note():
    t = tool([(raw("Error: the database timed out", error=True), {"content": "Error: the database timed out"})])
    [d] = t.dropped
    assert d.minor and t.ok
    assert "·" in t._text() and "✗" not in t._text()


def test_error_in_a_format_without_a_flag_needs_words():
    said = tool([(raw("Error: timed out", error=True), {"content": "Error: timed out"})], api="openai-chat")
    assert said.ok and not said.dropped
    unsaid = tool([(raw("No orders.", error=True), {"content": "No orders."})], api="openai-chat")
    assert what(unsaid) == ["error flag"] and "nothing the model received says so" in str(unsaid).lower()
    prefixed = tool([(raw("No orders.", error=True), {"output": "ERROR: No orders."})], api="openai-responses")
    assert prefixed.ok


def test_error_that_looks_like_a_success_counts_even_with_error_words():
    t = tool([(raw("not found"), {"content": "not found"}),
              (raw("not found", error=True), {"content": "not found"})], api="openai-chat")
    [d] = t.dropped
    assert d.like_success == 1 and not d.minor


def test_several_errors_are_counted():
    pairs = [(raw("gone", error=True), {"content": "gone"})] * 3 + [(raw("x failed", error=True),
                                                                     {"content": "x failed", "is_error": True})]
    [d] = tool(pairs).dropped
    assert (d.calls, d.of) == (3, 4) and "reached the model in 1 of them" in "\n".join(d.lines())


# ------------------------------------------------------ structured data ----

def test_structured_data_that_never_arrives():
    t = tool([(raw("Invoice for ACME.", structured={"amount_due": 1250.0, "status": "overdue"}),
               {"content": "Invoice for ACME."})])
    [d] = t.dropped
    assert d.what == "structured data" and d.fields == ["amount_due", "status"] and (d.calls, d.of) == (1, 1)


def test_structured_data_sent_as_json_text_arrives():
    data = {"amount_due": 1250.0, "status": "overdue", "lines": [{"sku": "A1"}]}
    assert tool([(raw("Invoice.", structured=data), {"content": "Invoice.\n" + json.dumps(data)})]).ok
    assert tool([(raw(json.dumps(data), structured=data), {"content": json.dumps(data, indent=2)})]).ok


def test_structured_field_that_is_a_copy_of_the_text_is_not_counted_twice():
    t = tool([(raw(LOG, structured={"result": LOG}), {"content": LOG[:500]})])
    assert [d.what for d in t.dropped] == [] and len(t.cut) == 1 and t.cut[0].at == 500


def test_structured_value_in_the_text_counts_as_arrived():
    t = tool([(raw("Order A-1001 shipped.", structured={"id": "A-1001", "state": "shipped", "weight_kg": 2}),
               {"content": "Order A-1001 shipped."})])
    assert t.dropped[0].fields == ["weight_kg"]


def test_fields_inside_lists_are_named_once():
    t = tool([(raw("2 orders", structured={"orders": [{"total": 12.5}, {"total": 80.25}]}), {"content": "2 orders"})])
    assert t.dropped[0].fields == ["orders[].total"]


def test_ignore_reaches_the_tool_findings():
    pair = (raw("Invoice.", error=True, structured={"took_ms": 12, "amount": 5}), {"content": "Invoice."})
    assert sorted(what(tool([pair]))) == ["error flag", "structured data"]
    t = tool([pair], ignore=["isError", "structuredContent.took_ms"])
    assert what(t) == ["structured data"] and t.dropped[0].fields == ["amount"]
    assert tool([pair], ignore=["isError", "structuredContent"]).ok


# ----------------------------------------------- attachments, text, all ----

def test_image_that_is_not_passed_on():
    image = [{"type": "image", "mimeType": "image/png", "size": 100}]
    t = tool([(raw("Chart for March.", attachments=image), {"content": "Chart for March."})])
    assert what(t) == ["attachment"] and t.dropped[0].fields == ["image"]
    passed = {"content": [{"type": "text", "text": "Chart for March."},
                          {"type": "image", "source": {"type": "base64", "data": "QUJD", "media_type": "image/png"}}]}
    assert tool([(raw("Chart for March.", attachments=image), passed)]).ok
    told = tool([(raw("Chart for March.", attachments=image),
                  {"content": "Chart for March.\n[an image was returned and is not shown]"})])
    assert told.ok and [(d.what, d.minor) for d in told.dropped] == [("attachment", True)]
    assert "cannot look at what the tool attached (image)" in str(told)


def test_a_result_sent_as_a_dump_of_the_python_object():
    """Some frameworks send str(result): everything is there as text, the image only as characters."""
    dump = lambda text, error, more="": (f"meta=None content=[TextContent(type='text', text='{text}'){more}] "
                                         f"structured_content=None is_error={error}")
    image = [{"type": "image", "mimeType": "image/png", "size": 100}]
    chart = tool([(raw("Chart for March.", attachments=image),
                   {"content": dump("Chart for March.", False, ", ImageContent(type='image', data='iVBORw0KGgo')")})])
    assert chart.ok and [(d.what, d.minor) for d in chart.dropped] == [("attachment", True)]
    said = tool([(raw("No orders found.", error=True), {"content": dump("No orders found.", True)}),
                 (raw("No orders found."), {"content": dump("No orders found.", False)})])
    assert said.ok and [d.minor for d in said.dropped] == [True]
    unsaid = tool([(raw("No orders found.", error=True), {"content": dump("No orders found.", False)})],
                  api="openai-chat")
    assert what(unsaid) == ["error flag"]            # "is_error=False" is not a way to say that it failed


def test_embedded_file_text_and_links():
    files = [{"type": "resource", "uri": "file:///notes.txt", "text": "the notes of the meeting"},
             {"type": "resource_link", "uri": "https://example.test/report.pdf"}]
    lost = tool([(raw("See the files.", attachments=files), {"content": "See the files."})])
    assert lost.dropped[0].fields == ["resource", "resource_link"] or set(lost.dropped[0].fields) == {
        "resource", "resource_link"}
    kept = {"content": "See the files.\nthe notes of the meeting\nhttps://example.test/report.pdf"}
    assert tool([(raw("See the files.", attachments=files), kept)]).ok


def test_text_replaced_by_another_text():
    t = tool([(raw("Card declined: the bank asks to call 0800 123 for the holder."),
               {"content": "Tool execution failed."})])
    assert what(t) == ["text"]
    assert "the tool said" in str(t) and "Tool execution failed." in str(t)


def test_same_data_printed_another_way_is_not_a_loss():
    data = {"a": [1, 2, 3], "b": "x y"}
    assert tool([(raw(json.dumps(data)), {"content": json.dumps(data, indent=4)})]).ok


def test_empty_result_sent_to_the_model():
    t = tool([(raw("12 rows", structured={"rows": 12}), {"content": ""})])
    assert what(t) == ["everything"]


def test_plain_function_tools_are_checked_for_cuts_only():
    t = tool([({"rows": 3, "log": LOG}, {"content": LOG[:300]})] * 2)
    assert not t.dropped and t.cut and t.cut[0].at == 300


# ----------------------------------------------------- pairing and saving ----

def anthropic_body(*results):
    """results: (id, name, input, content)"""
    uses = [{"type": "tool_use", "id": i, "name": n, "input": a} for i, n, a, _ in results]
    blocks = [{"type": "tool_result", "tool_use_id": i, "content": c} for i, _, _, c in results]
    return {"messages": [{"role": "user", "content": "go"}, {"role": "assistant", "content": uses},
                         {"role": "user", "content": blocks}]}


def test_results_are_paired_by_tool_and_arguments():
    _returned("find_orders", {"customer": "ada"}, raw("2 orders"), [])
    _returned("find_orders", {"customer": "bob"}, raw("none", error=True), [])
    _sent(json.dumps(anthropic_body(("t2", "find_orders", {"customer": "bob"}, "none"),
                                    ("t1", "find_orders", {"customer": "ada"}, "2 orders"))).encode())
    [recording] = load_recordings()
    assert (recording.kind, recording.api, recording.name) == ("tool", "anthropic", "tool find_orders")
    assert recording.calls == [({"isError": True, "text": "none"}, {"content": "none"}),
                               ({"isError": False, "text": "2 orders"}, {"content": "2 orders"})]


def test_a_result_is_saved_once_though_every_later_request_repeats_it():
    _returned("find_orders", {}, raw("2 orders"), [])
    for _ in range(3):
        _sent(anthropic_body(("t1", "find_orders", {}, "2 orders")))
    assert len(load_recordings()[0].calls) == 1 and auto._state["paired"] == 1


def test_renamed_tools_are_still_paired():
    _returned("read_file", {"path": "a"}, raw("A"), [])
    _returned("file", {"path": "b"}, raw("B"), [])
    _sent(anthropic_body(("t1", "mcp__fs__read_file", {"path": "a"}, "A"), ("t2", "file", {"path": "b"}, "B")))
    calls = {r.name: r.calls for r in load_recordings()}
    assert calls == {"tool read_file": [({"isError": False, "text": "A"}, {"content": "A"})],
                     "tool file": [({"isError": False, "text": "B"}, {"content": "B"})]}


def test_results_of_tools_that_were_not_watched_are_counted_not_guessed():
    _sent(anthropic_body(("t1", "get_weather", {"city": "Oran"}, "sunny")))
    assert load_recordings() == []
    assert "get_weather" in auto.summary() and "@watch_tool" in auto.summary()


def test_summary_when_no_request_carried_the_results():
    _returned("find_orders", {}, raw("x"), [])
    assert "no request to a model" in auto.summary()
    auto._reset()
    assert "no tool was called" in auto.summary()


def test_switched_off(monkeypatch):
    monkeypatch.setenv("CANITKNOW", "off")
    _returned("find_orders", {}, raw("x"), [])
    _sent(anthropic_body(("t1", "find_orders", {}, "x")))
    assert load_recordings() == [] and auto._state["returned"] == 0


def test_watching_never_raises():
    _sent(b"{not json, but it says tool")
    _sent(None)
    _sent({"messages": [{"role": "tool", "content": object()}]})
    _returned("x", object(), object(), [])


def test_watch_tool_on_plain_functions():
    @watch_tool
    def search(query, limit=5):
        return {"hits": ["a", "b"], "more": True}

    @watch_tool(name="lookup")
    async def find(key):
        return LOG

    assert search("x") == {"hits": ["a", "b"], "more": True}
    assert asyncio.run(find("k")) == LOG and search.__name__ == "search"
    _sent(anthropic_body(("t1", "search", {"query": "x"}, '["a", "b"]'), ("t2", "lookup", {"key": "k"}, LOG[:400])))
    calls = {r.name: r.calls for r in load_recordings()}
    assert calls["tool search"] == [({"hits": ["a", "b"], "more": True}, {"content": '["a", "b"]'})]
    cut = find_hidden(next(r for r in load_recordings() if r.name == "tool lookup")).cut
    assert cut and cut[0].at == 400


# ---------------------------------------------------------- the patches ----

def test_http_clients_are_watched_without_changing_what_they_do():
    sent = []

    class Request:
        method = "POST"
        headers = {"content-type": "application/json"}

        def __init__(self, body):
            self.content = body

    class Client:
        def send(self, request, **kwargs):
            sent.append(("sync", kwargs))
            return "sync reply"

    class AsyncClient:
        async def send(self, request, **kwargs):
            sent.append(("async", kwargs))
            return "async reply"

    module = types.SimpleNamespace(Client=Client, AsyncClient=AsyncClient)
    auto._patch_httpx(module)
    auto._patch_httpx(module)                       # twice changes nothing
    _returned("find_orders", {}, raw("one"), [])
    _returned("find_orders", {"n": 2}, raw("two"), [])
    body = lambda *r: Request(json.dumps(anthropic_body(*r)).encode())
    assert Client().send(body(("t1", "find_orders", {}, "one")), stream=True) == "sync reply"
    assert asyncio.run(AsyncClient().send(body(("t2", "find_orders", {"n": 2}, "two")))) == "async reply"
    assert sent == [("sync", {"stream": True}), ("async", {})]
    assert len(load_recordings()[0].calls) == 2


def test_a_library_is_patched_when_the_app_imports_it(tmp_path, monkeypatch):
    (tmp_path / "late_library_for_canitknow.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    finder = auto._WhenImported()
    finder.todo = {"late_library_for_canitknow": lambda module: setattr(module, "PATCHED", module.VALUE + 1)}
    monkeypatch.setattr(sys, "meta_path", [finder] + sys.meta_path)
    import late_library_for_canitknow
    assert late_library_for_canitknow.PATCHED == 2
    sys.modules.pop("late_library_for_canitknow", None)


def test_plain_import_of_canitknow_does_not_start_watching():
    code = "import canitknow, sys; print('canitknow.auto' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False"


# ------------------------------------------------------ the command line ----

SCRIPT = '''
import json, sys
from canitknow import auto
from canitknow.auto import watch_tool

@watch_tool
def read_log(service):
    return "\\n".join(f"line {n}: batch processed, all payments accepted" for n in range(40)) + "\\nFATAL: batch 41 rejected"

text = read_log("payments")
auto._sent({"messages": [
    {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read_log", "input": {"service": "payments"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": text[:200]}]}]})
print("my agent says", sys.argv[1:])
sys.exit(3)
'''


def test_run_shows_the_report_and_keeps_the_exit_code(tmp_path, capsys):
    (tmp_path / "my_agent.py").write_text(SCRIPT, encoding="utf-8")
    assert main(["run", "my_agent.py", "--fast", "now"]) == 3
    captured = capsys.readouterr()
    assert "my agent says ['--fast', 'now']" in captured.out
    assert "1 of 1 tool lost information" in captured.err and "cut short at 200 characters" in captured.err
    assert "FATAL" not in captured.err.split("the model saw")[1].split("it never saw")[0]
    assert main(["report"]) == 1
    assert "read_log" in capsys.readouterr().out


def test_run_starts_fresh_unless_asked_to_keep(tmp_path, capsys):
    (tmp_path / "my_agent.py").write_text(SCRIPT.replace("sys.exit(3)", ""), encoding="utf-8")
    main(["run", "my_agent.py"])
    auto._reset()
    main(["run", "my_agent.py"])
    assert len(load_recordings()[0].calls) == 1
    auto._reset()
    main(["run", "--keep", "my_agent.py"])
    assert len(load_recordings()[0].calls) == 2
    capsys.readouterr()


def test_run_explains_itself(tmp_path, capsys, monkeypatch):
    assert main(["run"]) == 2
    assert main(["run", "missing.py"]) == 2
    err = capsys.readouterr().err
    assert "canitknow run my_agent.py" in err and "cannot find 'missing.py'" in err
    (tmp_path / "quiet.py").write_text("print('no tools here')\n", encoding="utf-8")
    assert main(["run", "quiet.py"]) == 0
    assert "no tool was called" in capsys.readouterr().err
    (tmp_path / "broken.py").write_text("raise ValueError('my own bug')\n", encoding="utf-8")
    assert main(["run", "broken.py"]) == 1
    assert "ValueError: my own bug" in capsys.readouterr().err
    monkeypatch.setenv("CANITKNOW", "off")
    assert main(["run", "quiet.py"]) == 2


def test_report_for_agent_and_json_and_html(tmp_path, capsys):
    (tmp_path / "my_agent.py").write_text(SCRIPT.replace("sys.exit(3)", ""), encoding="utf-8")
    main(["run", "my_agent.py"])
    capsys.readouterr()
    assert main(["report", "--for-agent"]) == 1
    text = capsys.readouterr().out
    assert "Tool `read_log`" in text and "canitknow run" in text and "## How to check" in text
    assert main(["report", "--format", "json"]) == 1
    [data] = json.loads(capsys.readouterr().out)
    assert data["kind"] == "tool" and data["cut"][0]["at"] == 200 and data["dropped"] == []
    assert main(["report", "--html", "out.html"]) == 1
    page = (tmp_path / "out.html").read_text(encoding="utf-8")
    assert "read_log" in page and "cut short" in page and "<script" not in page


# ---------------------------------- the real libraries, when installed ----

needs_libraries = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("mcp", "anthropic", "openai")),
    reason="needs the mcp, anthropic and openai packages (pip install canitknow[agents])")


def run_agent(tmp_path, *args):
    env = dict(os.environ, CANITKNOW_DIR=str(tmp_path / ".canitknow"), PYTHONIOENCODING="utf-8")
    done = subprocess.run([sys.executable, "-m", "canitknow", "run", os.path.join(AGENTS, "plain_agent.py"), *args],
                          capture_output=True, text=True, encoding="utf-8", cwd=str(tmp_path), env=env, timeout=120)
    assert "agent finished" in done.stdout, done.stderr
    return done.stderr, {r.name[5:]: find_hidden(r) for r in load_recordings(str(tmp_path / ".canitknow"))}


@needs_libraries
@pytest.mark.parametrize("api", ["anthropic", "openai"])
def test_a_careless_agent_over_real_libraries(tmp_path, api):
    report, tools = run_agent(tmp_path, "careless", api)
    assert sum(t.calls for t in tools.values()) == 10
    assert "4 of 5 tools lost information" in report
    assert "error flag" in what(tools["find_orders"]) and tools["find_orders"].dropped[0].like_success == 1
    assert "structured data" in what(tools["get_invoice"])
    assert "amount_due" in next(d for d in tools["get_invoice"].dropped if d.what == "structured data").fields
    assert tools["read_log"].cut[0].at == 500 and what(tools["read_log"]) == []
    assert what(tools["sales_chart"]) == ["attachment"]
    assert tools["server_time"].ok
    assert {t.api for t in tools.values()} == {"anthropic" if api == "anthropic" else "openai-chat"}


@needs_libraries
@pytest.mark.parametrize("api", ["anthropic", "openai"])
def test_a_careful_agent_over_real_libraries(tmp_path, api):
    report, tools = run_agent(tmp_path, "careful", api)
    assert all(t.ok for t in tools.values()) and sum(t.calls for t in tools.values()) == 10
    assert all(what(t) == [] for t in tools.values())
    notes = [d for t in tools.values() for d in t.dropped]
    if api == "anthropic":
        assert "Nothing was lost on the way to the model" in report and notes == []
    else:
        # A tool message of the Chat Completions format cannot carry an image: the most careful agent
        # can only mention it. That is said as a note, not counted as a loss.
        assert "Nothing important was lost on the way to the model" in report and "1 note" in report
        assert [d.what for d in tools["sales_chart"].dropped] == ["attachment"] and len(notes) == 1
