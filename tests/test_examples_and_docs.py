"""The examples and the README must keep telling the truth."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

import canitknow
from canitknow.cli import main

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
README = ROOT / "README.md"

pytestmark = pytest.mark.skipif(not EXAMPLES.exists(), reason="examples are not part of this install")


def run_example(name):
    done = subprocess.run([sys.executable, str(EXAMPLES / name)], capture_output=True, timeout=60,
                          env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return done.stdout.decode("utf-8")


def test_quickstart_example():
    out = run_example("quickstart.py")
    assert "✗ NO" in out and "dropped: is_error" in out and "Let the agent see:  is_error" in out
    assert out.count("✓ YES") == 1


def test_watch_example():
    out = run_example("watch_my_app.py")
    assert "1 field changed while the agent saw exactly the same thing" in out
    assert "1. is_error" in out and "took_ms" in out.split("probably unimportant")[1]


def test_pipeline_example():
    out = run_example("pipeline.py")
    assert "after merge_tools   2 of 3 possible   dropped: dispute_open" in out
    assert "after summarize     1 of 3 possible   dropped: balance_due" in out


def test_examples_survive_a_windows_style_pipe():
    for name in ["quickstart.py", "blind_spots.py"]:
        done = subprocess.run([sys.executable, str(EXAMPLES / name)], capture_output=True, timeout=60,
                              env={**__import__("os").environ, "PYTHONIOENCODING": "cp1252"})
        assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
        assert b"CanItKnow?" in done.stdout


def test_blind_spots_example():
    out = run_example("blind_spots.py")
    assert "blind to 4 of 5 fields" in out and "paging.is_last_page" in out


def test_mcp_example_shows_the_bug_and_the_fix():
    out = run_example("mcp_error_flag.py")
    assert out.count("✗ NO") == 1 and out.count("✓ YES") == 1 and "dropped: isError" in out


def test_any_language_case_file(capsys):
    assert main(["check", str(EXAMPLES / "any_language" / "cases.json")]) == 1
    out = capsys.readouterr().out
    assert "what the agent sees   1 of 2 possible   dropped: is_error" in out
    assert "after what the agent sees" not in out


REFERENCE = ROOT / "docs" / "reference.md"


def readme_section(title, page=README):
    text = page.read_text(encoding="utf-8")
    start = text.index(title)
    nxt = re.search(r"^#{2,3} ", text[start + len(title):], re.M)
    return text[start:start + len(title) + nxt.start()] if nxt else text[start:]


def blocks(section, language):
    return re.findall(r"```" + language + r"\n(.*?)```", section, re.S)


def shown_lines(block):
    return [line.rstrip() for line in block.strip().splitlines() if line.strip() and line.strip() != "..."]


def run_python(code, capsys, scope=None):
    scope = {} if scope is None else scope
    exec(compile(code, "README", "exec"), scope)
    return canitknow.render.simplify(capsys.readouterr().out), scope


def test_readme_run_output_is_the_real_output(capsys):
    main(["run", "--demo"])
    real = capsys.readouterr().out
    section = readme_section("## Try it in 10 seconds")
    shown = blocks(section, "text")[0]
    assert len(shown_lines(shown)) > 20
    for line in shown_lines(shown):
        assert line in real, f"README shows a line the run does not print: {line!r}"
    assert "canitknow run my_agent.py" in blocks(section, "sh")[0] and "canitknow run --demo" in section


def test_readme_watch_block_is_the_real_thing(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("CANITKNOW_DIR", str(tmp_path / ".canitknow"))
    section = readme_section("### 4. Watch one function of your own")
    scope = {}
    exec(compile(blocks(section, "python")[0], "README", "exec"), scope)
    assert scope["to_agent_input"]({"text": "hi", "is_error": True}) == {"text": "hi"}
    capsys.readouterr()
    main(["report", "--demo"])
    real = capsys.readouterr().out
    for line in shown_lines(blocks(section, "text")[0]):
        assert line in real, line
    assert "52 searches crashed" in section and "true in 52 calls" in real


def test_readme_cases_block_runs_as_written(capsys):
    section = readme_section("### 5. Write a few cases")
    out, _ = run_python(blocks(section, "python")[0], capsys)
    for line in shown_lines(blocks(section, "text")[0]):
        assert canitknow.render.simplify(line) in out, line


def test_readme_names_only_commands_and_options_that_exist():
    text = README.read_text(encoding="utf-8") + REFERENCE.read_text(encoding="utf-8")
    parser = canitknow.cli.build_parser()
    argvs = {"run": ["run", "x.py"], "report": ["report"], "check": ["check", "f"],
             "blind": ["blind", "f", "--sees", "a:b"], "demo": ["demo"], "proxy": ["proxy"],
             "wrap": ["wrap", "--", "x"], "probe": ["probe"], "mcp": ["mcp"]}
    found = set(re.findall(r"canitknow (" + "|".join(argvs) + r") --([a-z][\w-]+)", text))
    assert {("proxy", "mcp"), ("probe", "http"), ("probe", "results")} <= found
    for command, option in found:
        assert hasattr(parser.parse_args(argvs[command]), option.replace("-", "_")), (command, option)


def test_readme_proxy_lines_are_the_ones_the_proxy_prints():
    from canitknow import proxy
    printed = proxy.how_to(proxy.PORT)
    section = readme_section("### 2. Any other language")
    for line in shown_lines(blocks(section, "sh")[1]):
        if not line.startswith("#"):
            assert line.split("#")[0].strip() in printed, line
    table = readme_section("## `canitknow proxy` and `canitknow wrap`", REFERENCE)
    for name, upstream in proxy.UPSTREAMS.items():
        assert f"http://127.0.0.1:{proxy.PORT}/{name}" in table and upstream.startswith("https://")


def test_reference_lists_the_tools_the_two_servers_really_have(tmp_path):
    from canitknow import agentserver, probe
    servers = ((probe.build(1, tmp_path)[0], "## `canitknow probe`"), (agentserver.build(), "## `canitknow mcp`"))
    for server, title in servers:
        named = set(re.findall(r"`((?:probe|canitknow)_\w+)`", readme_section(title, REFERENCE)))
        assert set(server.tools) - {"probe_start"} == named - {"probe_start"}
    marks = readme_section("## `canitknow probe`", REFERENCE)
    for mark in probe.LONG_MARKS + probe.HUGE_MARKS:
        assert f"{mark:,}" in marks


def test_readme_steps_run_as_written_and_print_what_the_readme_shows(capsys):
    section = readme_section("## Write a few cases, step by step", REFERENCE)
    cases, buggy, ask, fixed = blocks(section, "python")
    no, yes = blocks(section, "text")
    simplify = canitknow.render.simplify
    out, scope = run_python(cases + buggy + ask, capsys)
    for line in shown_lines(no):
        assert simplify(line) in out, line
    out, _ = run_python(fixed, capsys, scope)
    for line in shown_lines(yes):
        assert simplify(line) in out, line

    test_block = blocks(readme_section("### In your tests"), "python")[0]
    exec(compile(test_block, "README", "exec"), scope)
    scope["test_agent_can_tell_a_crash_from_an_empty_result"]()


def test_readme_watch_block_runs_as_written_and_the_report_is_the_real_one(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("CANITKNOW_DIR", str(tmp_path / ".canitknow"))
    section = readme_section("## Watch one function, step by step", REFERENCE)
    scope = {}
    exec(compile(blocks(section, "python")[0], "README", "exec"), scope)
    assert scope["to_agent_input"]({"text": "hi", "is_error": True}) == {"text": "hi"}
    assert canitknow.load_recordings()[0].calls == [({"text": "hi", "is_error": True}, {"text": "hi"})]
    capsys.readouterr()
    main(["report", "--demo"])
    real = capsys.readouterr().out
    shown = shown_lines(blocks(section, "text")[0])
    cut_shown = shown_lines(blocks(section, "text")[1])
    q3, q4 = "reports/q3.txt: revenue went up by 4.2%.", "reports/q4.txt: Error - no such file or directory"
    assert len(q3) == 40
    start = "x" * (150 - len(q3))
    cut_calls = [({"content": start + q3 + q4 + f" ({n})"}, (start + q3 + q4)[:150]) for n in range(9)]
    cut_calls += [({"content": f"short result number {n} is whole"}, f"short result number {n} is whole") for n in range(12)]
    cut_real = canitknow.find_hidden(cut_calls)._text()
    for line in cut_shown:
        assert line in cut_real, f"README shows a line the report does not print: {line!r}"
    assert "ignore" in canitknow.cli.build_parser().format_help()
    assert len(shown) > 12
    for line in shown:
        assert line in real, f"README shows a line the report does not print: {line!r}"
    assert "52 searches crashed" in section and "true in 52 calls" in real
    options = canitknow.cli.build_parser().parse_args(["report", "--demo"])
    for option in re.findall(r"canitknow report --([\w-]+)", section):
        assert hasattr(options, option.replace("-", "_")), option
    from canitknow import traffic
    assert f"{traffic.LIMIT:,} calls" in section


def test_readme_blind_spots_block_runs_as_written(capsys):
    section = readme_section("## Only one payload at hand?", REFERENCE)
    out, _ = run_python(blocks(section, "python")[0], capsys)
    for line in shown_lines(blocks(section, "text")[0]):
        assert line in out, line


def test_readme_pipeline_lines_come_from_the_pipeline_example():
    out = run_example("pipeline.py")
    for line in shown_lines(blocks(readme_section("## Find the step", REFERENCE), "text")[0]):
        assert line in out, line


def test_readme_json_file_gives_the_exit_code_the_readme_promises(tmp_path, capsys):
    path = tmp_path / "captured.json"
    path.write_text(blocks(readme_section("## Not using Python?", REFERENCE), "json")[0], encoding="utf-8")
    assert main(["check", str(path)]) == 1
    assert "dropped: is_error" in capsys.readouterr().out


def test_readme_ci_command_works_on_a_file_of_plain_cases(tmp_path, capsys, monkeypatch):
    command = re.search(r"- run: (canitknow check .*?) >>", readme_section("## In CI", REFERENCE)).group(1)
    (tmp_path / "myapp").mkdir()
    (tmp_path / "myapp" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "myapp" / "adapters.py").write_text(
        "def to_agent_input(result):\n    return {'text': result['text']}\n", encoding="utf-8")
    (tmp_path / "cases.json").write_text(
        '[{"name": "worked", "situation": {"text": "not found", "is_error": false}, "decision": "a"},'
        ' {"name": "crashed", "situation": {"text": "not found", "is_error": true}, "decision": "b"}]',
        encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    assert main(command.split()[1:]) == 1
    assert "`is_error`" in capsys.readouterr().out


REPO = "https://github.com/DevWebDJ/canitknow/"
RAW = "https://raw.githubusercontent.com/DevWebDJ/canitknow/main/"


def test_readme_only_uses_things_that_exist():
    text = README.read_text(encoding="utf-8")
    for name in re.findall(r"from canitknow import (\w+)", text):
        assert hasattr(canitknow, name), name
    for example in re.findall(r"canitknow demo (\w+)`", text):
        assert example in canitknow.casefile.builtin_names(), example
    local = re.findall(re.escape(RAW) + r'([^"\s)]+)', text)
    local += re.findall(re.escape(REPO) + r"(?:blob|tree)/main/([^)\s#]+)", text)
    assert len(local) >= 8
    for path in local:
        assert (ROOT / path).exists(), path


def test_readme_shows_on_pypi_too():
    """PyPI does not resolve relative paths, so every image and link must be a full address."""
    text = README.read_text(encoding="utf-8")
    targets = re.findall(r'(?:src|href)="([^"]+)"', text) + re.findall(r"\]\(([^)]+)\)", text)
    assert targets and all(t.startswith("https://") for t in targets), [t for t in targets if not t.startswith("https://")]


def test_reference_only_names_report_fields_that_exist():
    reference = (ROOT / "docs" / "reference.md").read_text(encoding="utf-8")
    report = canitknow.check([{"decision": 1, "sees": 1}, {"decision": 2, "sees": 1}])
    names = set(re.findall(r"`report\.(\w+)", reference))
    assert {"can_know", "mixups", "steps", "lost", "fix", "unknowable", "blocked", "warnings"} <= names
    for attribute in names:
        assert hasattr(report, attribute), attribute


def test_version_matches_changelog():
    assert f"## {canitknow.__version__}" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
