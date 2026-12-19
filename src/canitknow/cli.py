"""Command line: `canitknow demo`, `run`, `proxy`, `wrap`, `probe`, `mcp`, `report`, `check`, `blind`, `ignore`."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import textwrap
from typing import Any, Callable, Mapping, Optional, Sequence

from . import __version__
from .blind import blind_spots
from .casefile import builtin, builtin_names, load, read_json
from .core import CaseError
from .render import BOLD, DIM, RESET, can_print, simplify, text
from .traffic import _folder, demo_calls, find_hidden, load_recordings

DEMO_ORDER = ["lookup", "invoice", "pagination", "triage", "factory"]

EPILOG = """\
start here:
  canitknow demo                 see the problem in ten seconds
  canitknow run my_agent.py      run your agent and see what its tools sent that the model never got
  canitknow proxy                the same for an agent in any language (JavaScript, Go, ...)
  canitknow probe                see what a chat app (ChatGPT, Claude, Gemini) passes on to its model
  canitknow report               the same report again, or after you added @watch to a function
  canitknow report --demo        see what watching real traffic finds
  canitknow check cases.json     check cases you wrote yourself

docs: https://github.com/DevWebDJ/canitknow
"""


def _demo_names() -> list[str]:
    names = builtin_names()
    return [n for n in DEMO_ORDER if n in names] + [n for n in names if n not in DEMO_ORDER]


def _import(spec: str) -> Callable:
    """Load "package.module:function" from the current folder or the installed packages."""
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise CaseError(f"--sees {spec!r}: write it as module:function, e.g. myapp.adapters:to_agent_input")
    if module_name.startswith(".") or "/" in module_name or "\\" in module_name or module_name.endswith(".py"):
        raise CaseError(f"--sees {spec!r}: give the module name, not a file path. "
                        "For ./myapp/adapters.py write myapp.adapters:function")
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    try:
        target: Any = importlib.import_module(module_name)
    except Exception as exc:        # anything can go wrong while importing somebody's module
        raise CaseError(f"--sees {spec!r}: cannot import {module_name!r} "
                        f"({type(exc).__name__}: {exc})") from exc
    for part in attr.split("."):
        if not hasattr(target, part):
            raise CaseError(f"--sees {spec!r}: {module_name!r} has no {attr!r}")
        target = getattr(target, part)
    if not callable(target):
        raise CaseError(f"--sees {spec!r}: that is not a function")
    return target


def _use_color(stream) -> bool:
    if os.environ.get("NO_COLOR") or not hasattr(stream, "isatty") or not stream.isatty():
        return False
    if os.name == "nt":
        os.system("")   # switches on colour codes in the Windows console
    return True


def _demo(args, out, color: bool) -> int:
    c = (lambda code, s: f"{code}{s}{RESET}") if color else (lambda code, s: s)
    names = _demo_names()
    if args.list:
        print("Examples that ship with CanItKnow:\n", file=out)
        for name in names:
            print(f"  canitknow demo {name:<12} {builtin(name).title}", file=out)
        return 0
    name = args.name or names[0]
    case_file = builtin(name)
    report = case_file.check(add=tuple(args.add))

    print(file=out)
    print(c(BOLD, f"  {case_file.title}"), file=out)
    print(file=out)
    for line in textwrap.wrap(case_file.about, 74):
        print(f"  {line}", file=out)
    print(file=out)
    print(c(DIM, f"  The task: {case_file.question}"), file=out)
    print(file=out)
    print(text(report, color=color, fancy=True), file=out)
    print(file=out)
    if report.can_know:
        print(c(DIM, "  In real code: pass the field through your own function, then run the check again."),
              file=out)
    elif report.fix:
        adds = " ".join(f"--add {f}" for f in report.fix.fields)
        print(f"  Try the fix:     canitknow demo {name} {adds}", file=out)
    print(f"  More examples:   canitknow demo --list", file=out)
    return 0


def _check(args, out, color: bool) -> int:
    case_file = load(args.file)
    sees = [_import(s) for s in args.sees] or None
    if args.ignore:
        case_file.ignore = list(case_file.ignore) + list(args.ignore)
    if not sees and not case_file.pipeline and any(
            isinstance(case, Mapping) and "sees" not in case for case in case_file.cases):
        raise CaseError(f'{args.file}: nothing says what the agent sees. Add --sees module:function, '
                        'or a "pipeline" in the file, or a "sees" value on every case.')
    report = case_file.check(sees, add=tuple(args.add))
    if args.format == "json":
        print(report.to_json(), file=out)
    elif args.format == "md":
        print(report.to_markdown(), file=out)
    else:
        print(text(report, color=color, fancy=True), file=out)
    return 0 if report.can_know else 1


def _blind(args, out, color: bool) -> int:
    example = read_json(args.file)
    if not isinstance(example, Mapping):
        raise CaseError(f"{args.file}: expected one JSON object (one real payload from your system)")
    result = blind_spots(example, [_import(s) for s in args.sees], ignore=args.ignore)
    print(json.dumps(result.to_dict(), indent=2) if args.format == "json" else result._text(), file=out)
    return 1 if result.blind else 0


CONFIG = "canitknow.json"


def _config() -> dict:
    """Choices that are kept between runs, in canitknow.json next to your app."""
    try:
        with open(CONFIG, encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise CaseError(f"{CONFIG}: cannot be read ({exc})") from exc
    ignore = data.get("ignore", []) if isinstance(data, dict) else None
    if not isinstance(ignore, list) or not all(isinstance(x, str) for x in ignore):
        raise CaseError(f'{CONFIG}: expected {{"ignore": ["field", ...]}}')
    return data


def _ignore(args, out, color: bool) -> int:
    data = _config()
    kept = list(data.get("ignore", []))
    if args.fields:
        for name in args.fields:
            if name not in kept:
                kept.append(name)
        data["ignore"] = kept
        with open(CONFIG, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        print(f"Saved in {CONFIG}. `canitknow report` now leaves out: {', '.join(kept)}", file=out)
        print(f"Changed your mind? Edit {CONFIG}.", file=out)
    else:
        print(f"Left out by `canitknow report`: {', '.join(kept) or 'nothing yet'}", file=out)
    return 0


def _report(args, out, color: bool) -> int:
    args.ignore = list(args.ignore) + [f for f in _config().get("ignore", []) if f not in args.ignore]
    if args.clear:
        folder = _folder()
        files = sorted(folder.glob("*.jsonl")) if folder.is_dir() else []
        for path in files:
            path.unlink()
        print(f"Deleted {len(files)} recording{'s' if len(files) != 1 else ''} in {folder}.", file=out)
        return 0
    if args.demo:
        _, calls = demo_calls()
        results = [find_hidden(calls, ignore=args.ignore, name="to_agent_input",
                               function="myapp.adapters:to_agent_input")]
        if not (args.html or args.for_agent or args.save_test or args.format == "json"):
            print("\n  Demo: 400 made-up results of a search tool. The code keeps only the text.\n", file=out)
            print(results[0]._text(), file=out)
            print("\n  On your own app: put @watch on your function, run the app, then: canitknow report",
                  file=out)
            return 0
    else:
        recordings = load_recordings(*args.files)
        if not recordings or not any(r.calls for r in recordings):
            where = ", ".join(args.files) if args.files else f"the folder {_folder()}"
            raise CaseError(f"no recorded calls in {where}. Run your agent with `canitknow run my_agent.py`, "
                            "or put @watch on the function that builds your agent's input and run your app. "
                            "To see an example: canitknow report --demo")
        results = [find_hidden(r, ignore=args.ignore) for r in recordings if r.calls]
    if args.save_test:
        return _save_test(args.save_test, results, out)
    if args.html:
        from .html import page
        with open(args.html, "w", encoding="utf-8") as handle:
            handle.write(page(results))
        print(f"Saved the report as {args.html}. Open it in a browser.", file=out)
        print("The data in it is made up." if args.demo else
              "It shows real data from your app. Read it before you share it.", file=out)
        return 0 if all(r.ok for r in results) else 1
    if args.for_agent:
        print(_for_agent(results), file=out)
        return 0 if all(r.ok for r in results) else 1
    if args.format == "json":
        print(json.dumps([r.to_dict() for r in results], indent=2, ensure_ascii=False), file=out)
    else:
        print(_text_of(results), file=out)
    return 0 if all(r.ok for r in results) else 1


def _text_of(results) -> str:
    """Tools that were watched automatically share one report. Functions under @watch get one each."""
    tools = [r for r in results if r.kind == "tool"]
    blocks = []
    if tools:
        from .dropped import tools_text
        blocks.append(tools_text(tools))
    blocks += [r._text() for r in results if r.kind != "tool"]
    return "\n\n".join(blocks)


def _for_agent(results) -> str:
    tools = [r for r in results if r.kind == "tool"]
    blocks = []
    if tools:
        from .dropped import tools_for_agent
        blocks.append(tools_for_agent(tools))
    blocks += [r.for_agent() for r in results if r.kind != "tool"]
    return "\n\n".join(blocks)


def _run(args, out, color: bool) -> int:
    """Run a Python program with the watching switched on, then show what was lost."""
    import runpy
    from . import auto
    if args.demo:
        from .dropped import demo_tools
        print("\n  Demo: a made-up agent that keeps the text of each tool result, up to 500 characters.\n", file=out)
        print(_text_of([find_hidden(r) for r in demo_tools()]), file=out)
        print("\n  On your own agent:   canitknow run my_agent.py", file=out)
        return 0
    target = list(args.target)
    if args.module:
        target = [args.module] + target
    if not target:
        raise CaseError("run what? Example: canitknow run my_agent.py   (or: canitknow run -m my_package.agent)")
    if not args.module and not os.path.isfile(target[0]):
        raise CaseError(f"cannot find {target[0]!r}. Give a Python file, or -m and the name of a module.")
    if os.environ.get("CANITKNOW", "").strip().lower() in ("0", "off", "false", "no"):
        raise CaseError("CANITKNOW is set to off, so nothing would be watched. Unset it and run again.")
    if not args.keep:
        auto.clear()
    auto.install()
    auto._state["said_goodbye"] = True          # this command shows the report itself
    saved_argv, saved_path, code = sys.argv[:], sys.path[:], 0
    out.flush()
    try:
        if args.module:
            sys.argv = [args.module] + target[1:]
            if os.getcwd() not in sys.path:
                sys.path.insert(0, os.getcwd())
            runpy.run_module(args.module, run_name="__main__", alter_sys=True)
        else:
            sys.argv = target
            sys.path.insert(0, os.path.dirname(os.path.abspath(target[0])))
            runpy.run_path(target[0], run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        if exc.code is not None and not isinstance(exc.code, int):
            print(exc.code, file=sys.stderr)
    except KeyboardInterrupt:
        code = 130
    except BaseException:                       # show the error of the program as Python would
        import traceback
        traceback.print_exc()
        code = 1
    finally:
        sys.argv, sys.path[:] = saved_argv, saved_path
    sys.stdout.flush()
    err = sys.stderr
    if hasattr(err, "reconfigure"):
        try:
            err.reconfigure(errors="replace")       # a console that cannot show ✗ must not end in a traceback
        except (ValueError, OSError):
            pass
    recordings = [r for r in load_recordings() if r.kind == "tool" and r.calls]
    print(file=err)
    if not recordings or not auto._state["paired"]:
        print("canitknow: " + auto.summary(), file=err)
        return code
    ignore = _config().get("ignore", [])
    report = _text_of([find_hidden(r, ignore=ignore) for r in recordings])
    try:
        "✗✓…⏎·".encode(getattr(err, "encoding", None) or "utf-8")
    except (UnicodeError, LookupError):
        report = simplify(report)
    print(report, file=err)
    extra = auto.summary().partition("canitknow report")[2].strip()
    if extra:
        print("\n  Note: " + extra, file=err)
    return code


def _final_report(err) -> None:
    """The report of the tools watched so far, on the error stream."""
    from . import auto
    if hasattr(err, "reconfigure"):
        try:
            err.reconfigure(errors="replace")
        except (ValueError, OSError):
            pass
    recordings = [r for r in load_recordings() if r.kind == "tool" and r.calls]
    print(file=err)
    if not recordings or not auto._state["paired"]:
        print("canitknow: " + auto.summary(), file=err)
        return
    report = _text_of([find_hidden(r, ignore=_config().get("ignore", [])) for r in recordings])
    try:
        "✗✓…⏎·".encode(getattr(err, "encoding", None) or "utf-8")
    except (UnicodeError, LookupError):
        report = simplify(report)
    print(report, file=err)


def _pairs(values, option: str) -> dict:
    out = {}
    for value in values:
        name, sep, url = value.partition("=")
        if not sep or not name.strip() or not url.strip().startswith(("http://", "https://")):
            raise CaseError(f"{option} {value}: expected NAME=URL, for example {option} shop=https://example.com/mcp")
        out[name.strip()] = url.strip()
    return out


def _proxy(args, out, color: bool) -> int:
    from . import auto
    from .proxy import how_to, make_proxy
    if os.environ.get("CANITKNOW", "").strip().lower() in ("0", "off", "false", "no"):
        raise CaseError("CANITKNOW is set to off, so nothing would be watched. Unset it and run again.")
    if args.to and not args.to.startswith(("http://", "https://")):
        raise CaseError(f"--to {args.to}: expected a URL that starts with http:// or https://")
    servers = _pairs(args.mcp, "--mcp")
    if not args.keep:
        auto.clear()
    server = make_proxy(args.port, routes=_pairs(args.route, "--route"), to=args.to or "", mcp=servers)
    print(how_to(server.server_address[1], servers), file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    _final_report(sys.stderr)
    return 0


def _wrap(args, out, color: bool) -> int:
    from .proxy import wrap
    command = list(args.server)
    if command and command[0] == "--":
        command = command[1:]
    return wrap(command, args.port)


def _mcp(args, out, color: bool) -> int:
    from .agentserver import build
    if args.dir:
        if not os.path.isdir(args.dir):
            raise CaseError(f"--dir {args.dir}: there is no such folder")
        os.chdir(args.dir)
    if sys.stdin is not None and sys.stdin.isatty():
        print("This is an MCP server: it is started by a coding agent, not by hand.\n"
              "Add it to your agent with the command `canitknow` and the argument `mcp`. For example:\n"
              "  Claude Code:   claude mcp add canitknow -- canitknow mcp\n"
              "  Codex:         codex mcp add canitknow -- canitknow mcp\n"
              "  Gemini CLI:    gemini mcp add canitknow canitknow mcp\n"
              "Then ask it: \"Use canitknow to check our agent.\"", file=out)
        return 0
    build().serve_stdio()
    return 0


PROBE_HOW = """\
The probe is an MCP server. Add it to the app you want to test, then say to the app:

    Run the canitknow probe: call probe_start and do what it says.

Apps that start a command (Claude Code, Claude Desktop, Codex, Gemini CLI, Cursor, ...):
    command: canitknow     arguments: probe
    for example:   claude mcp add canitknow-probe -- canitknow probe

Apps that need a URL (ChatGPT, claude.ai, ...):
    canitknow probe --http          then give the app the address it prints.
    Such apps connect from the internet, so the address must be reachable from there:
    put a tunnel in front of it (for example `cloudflared tunnel --url http://127.0.0.1:4142`)
    and give the app the tunnel address followed by /mcp. Stop the tunnel when you are done.

See what each app passed on:   canitknow probe --results
"""


def _probe(args, out, color: bool) -> int:
    from .probe import build, results_text, saved
    if args.results:
        print(results_text(saved()), file=out)
        return 0
    server, probe = build()
    if args.http:
        probe.remote = True
        try:
            http = server.http_server("127.0.0.1", args.port)
        except OSError as exc:
            raise CaseError(f"cannot listen on port {args.port} ({exc.strerror or exc}). "
                            "Choose another one with --port.") from exc
        print(f"canitknow probe is listening on http://127.0.0.1:{http.server_address[1]}/mcp   (Ctrl+C to stop)\n"
              "Add that address to the app as an MCP server, then say to it:\n"
              '  "Run the canitknow probe: call probe_start and do what it says."', file=sys.stderr, flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            http.server_close()
        return 0
    if sys.stdin is not None and sys.stdin.isatty():
        print(PROBE_HOW, file=out)
        return 0
    server.serve_stdio()
    return 0


def _save_test(field_name: str, results, out) -> int:
    for result in results:
        if field_name in result._examples:
            path = "canitknow_" + "".join(c if c.isalnum() else "_" for c in field_name) + ".json"
            data = {"title": f"Can the agent tell {field_name} apart?", "cases": result.to_cases(field_name)}
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2, ensure_ascii=False)
            print(f"Saved {len(data['cases'])} real calls as cases in {path}", file=out)
            print("It holds real data from your app. Read it before you share it.", file=out)
            print(file=out)
            if result.function:
                print(f"Run it:   canitknow check {path} --sees {result.function}", file=out)
                print("It fails now. It passes once your function lets the agent see "
                      f"{field_name}.", file=out)
            else:
                print(f"Run it from Python:   canitknow.load({path!r}).check(your_function)", file=out)
            return 0
    known = sorted({h.field for r in results for h in r.hidden + r.noise})
    raise CaseError(f"--save-test {field_name}: that field was not hidden. Hidden fields: {', '.join(known) or 'none'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="canitknow",
        description="Find the AI failures that a smarter model can't fix: two situations that "
                    "need different answers but reach your agent as the same input.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"canitknow {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")

    demo = sub.add_parser("demo", help="run a built-in example")
    demo.add_argument("name", nargs="?", help="which example (default: lookup)")
    demo.add_argument("--list", action="store_true", help="list the examples")
    demo.add_argument("--add", action="append", default=[], metavar="FIELD",
                      help="pretend the agent also sees this field (repeatable)")
    demo.set_defaults(run=_demo)

    chk = sub.add_parser("check", help="check a case file",
                         description="Check a JSON case file. Exit code 0 = the agent can know, "
                                     "1 = it cannot, 2 = the file or options are wrong.")
    chk.add_argument("file", help="JSON case file")
    chk.add_argument("--sees", action="append", default=[], metavar="MODULE:FUNCTION",
                     help="your code that builds the agent's input (repeat to chain steps)")
    chk.add_argument("--add", action="append", default=[], metavar="FIELD",
                     help="pretend the agent also sees this field (repeatable)")
    chk.add_argument("--ignore", action="append", default=[], metavar="FIELD",
                     help="pretend this field does not exist, e.g. an ID (repeatable)")
    chk.add_argument("--format", choices=["text", "md", "json"], default="text",
                     help="text (default), md for a pull request summary, json for scripts")
    chk.set_defaults(run=_check)

    run = sub.add_parser("run", help="run your agent and see what its tools sent that the model never got",
                         description="Run a Python program exactly as `python` would, and watch two things while "
                                     "it runs: what each MCP tool returns, and the requests sent to the model. "
                                     "Then show what the tools returned that the model did not receive. Nothing "
                                     "in your code changes and nothing leaves this machine. The exit code is the "
                                     "one of your program.")
    run.add_argument("-m", dest="module", metavar="MODULE", help="run a module, as `python -m MODULE` does")
    run.add_argument("--demo", action="store_true", help="show the report of a made-up careless agent")
    run.add_argument("--keep", action="store_true",
                     help="add to the tool recordings of earlier runs instead of starting fresh")
    run.add_argument("target", nargs=argparse.REMAINDER, metavar="FILE [ARGS]",
                     help="the Python file to run, followed by its own arguments")
    run.set_defaults(run=_run)

    prx = sub.add_parser("proxy", help="the same check for an agent in any language",
                         description="Watch an agent written in any language. The proxy passes the requests to "
                                     "the model on unchanged and reads the tool results in them. `canitknow wrap` "
                                     "tells it what the tools returned. It listens on this machine only, and "
                                     "API keys are never written anywhere.")
    prx.add_argument("--port", type=int, default=4141, help="the port to listen on (default: 4141)")
    prx.add_argument("--mcp", action="append", default=[], metavar="NAME=URL",
                     help="an MCP server at a URL: connect your agent to http://127.0.0.1:PORT/mcp/NAME (repeatable)")
    prx.add_argument("--to", metavar="URL",
                     help="send requests that have no /anthropic, /openai or /gemini prefix to this provider "
                          "(for example an OpenAI-compatible one)")
    prx.add_argument("--route", action="append", default=[], metavar="NAME=URL",
                     help="add a prefix: requests to /NAME/... are sent to URL/... (repeatable)")
    prx.add_argument("--keep", action="store_true",
                     help="add to the tool recordings of earlier runs instead of starting fresh")
    prx.set_defaults(run=_proxy)

    wrp = sub.add_parser("wrap", help="put in front of the command of an MCP server, for `canitknow proxy`",
                         description="Start an MCP server and pass everything through unchanged, while telling "
                                     "`canitknow proxy` what each tool returned. "
                                     "Example: canitknow wrap -- npx -y @your/mcp-server")
    wrp.add_argument("--port", type=int, default=4141, help="the port of `canitknow proxy` (default: 4141)")
    wrp.add_argument("server", nargs=argparse.REMAINDER, metavar="-- COMMAND [ARGS]",
                     help="the command that starts the MCP server")
    wrp.set_defaults(run=_wrap)

    prb = sub.add_parser("probe", help="see what a chat app passes on from an MCP tool to its model",
                         description="An MCP server that tests an app (ChatGPT, Claude, Gemini, a coding "
                                     "assistant): its tools return a code word in each place a result can hold "
                                     "one, and the model sends back the words it can see.",
                         epilog=PROBE_HOW, formatter_class=argparse.RawDescriptionHelpFormatter)
    prb.add_argument("--http", action="store_true", help="serve over HTTP, for apps that need a URL")
    prb.add_argument("--port", type=int, default=4142, help="the port for --http (default: 4142)")
    prb.add_argument("--results", action="store_true", help="compare the apps probed so far")
    prb.set_defaults(run=_probe)

    mcp = sub.add_parser("mcp", help="the report as an MCP server, for a coding agent",
                         description="Lets a coding agent (Claude Code, Codex, Gemini CLI, Cursor...) read the "
                                     "report and the fix instructions itself. Add it to the agent with the "
                                     "command `canitknow` and the argument `mcp`.")
    mcp.add_argument("--dir", metavar="FOLDER", help="the folder your agent is run from (default: where this starts)")
    mcp.set_defaults(run=_mcp)

    rep = sub.add_parser("report", help="what was hidden from your agent, from recorded calls",
                         description="Read the calls recorded by @watch and list the fields that changed "
                                     "while the agent saw exactly the same thing. Exit code 0 = nothing "
                                     "important was hidden, 1 = something was, 2 = nothing to read.")
    rep.add_argument("files", nargs="*", help="recordings to read (default: everything in .canitknow/)")
    rep.add_argument("--demo", action="store_true", help="show the report on made-up traffic")
    rep.add_argument("--ignore", action="append", default=[], metavar="FIELD",
                     help="leave this field out just this once (to remember it: canitknow ignore FIELD)")
    rep.add_argument("--save-test", metavar="FIELD",
                     help="save real calls where this field was hidden as a case file for `check`")
    rep.add_argument("--html", nargs="?", const="canitknow-report.html", metavar="FILE",
                     help="save the report as one web page (default: canitknow-report.html)")
    rep.add_argument("--for-agent", action="store_true",
                     help="print the findings as instructions to paste into a coding agent")
    rep.add_argument("--clear", action="store_true", help="delete the recordings and start over")
    rep.add_argument("--format", choices=["text", "json"], default="text",
                     help="text (default), or json for scripts")
    rep.set_defaults(run=_report)

    ign = sub.add_parser("ignore", help="leave a field out of every future report",
                         description=f"Remember fields that do not matter (IDs, durations). They are kept in "
                                     f"{CONFIG}, which you can commit. With no field: show the list.")
    ign.add_argument("fields", nargs="*", metavar="FIELD", help="a field name; a name also covers what is inside it")
    ign.set_defaults(run=_ignore)

    blind = sub.add_parser("blind", help="find fields the agent never sees, from one payload",
                           description="Change one field at a time in a JSON payload and report "
                                       "the fields that never change what the agent sees. "
                                       "Exit code 0 = no blind field, 1 = at least one, "
                                       "2 = the file or options are wrong.")
    blind.add_argument("file", help="JSON file with one real payload")
    blind.add_argument("--sees", action="append", default=[], required=True, metavar="MODULE:FUNCTION",
                       help="your code that builds the agent's input (repeat to chain steps)")
    blind.add_argument("--ignore", action="append", default=[], metavar="FIELD",
                       help="skip this field and everything inside it (repeatable)")
    blind.add_argument("--format", choices=["text", "json"], default="text",
                       help="text (default), or json for scripts")
    blind.set_defaults(run=_blind)
    return parser


def main(argv: Optional[Sequence[str]] = None, out=None) -> int:
    out = out or sys.stdout
    if hasattr(out, "reconfigure"):
        try:
            out.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "run", None):
        parser.print_help(out)
        return 0
    try:
        return args.run(args, out, _use_color(out))
    except CaseError as exc:
        print(f"canitknow: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
