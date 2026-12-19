# Reference

Everything in one page. For the two-minute version, read the [README](../README.md).

## `canitknow run`, `import canitknow.auto` and `@watch_tool`

```sh
canitknow run my_agent.py [its own arguments]     # instead of: python my_agent.py
canitknow run -m my_package.agent                 # instead of: python -m my_package.agent
canitknow run --keep my_agent.py                  # add to earlier runs instead of starting fresh
canitknow run --demo                              # the report of a made-up careless agent
```

Your program runs in the same way as with `python`, with the same output and the same exit code. When it ends, the report is printed on the error stream. `canitknow report` shows it again, and takes `--html`, `--for-agent`, `--format json` and `--ignore`.

When something else starts your program (a web server, `pytest`, a notebook), put one line anywhere before the agent runs:

```python
import canitknow.auto
```

**What is watched, in this process only**

| Side | What | How |
|---|---|---|
| The tool | The result of every MCP tool call | `ClientSession.call_tool` of the `mcp` package (1.x and 2.x), which the MCP clients of agent frameworks are built on |
| The tool | The return value of a plain Python function | Only functions you mark with `@watch_tool` |
| The model | The body of each request that carries tool results | Requests sent with `httpx`, `httpx2`, `requests` or `aiohttp`, in one of these formats: Anthropic Messages, OpenAI Chat Completions, OpenAI Responses, Gemini (`generateContent`, also on Vertex AI), Bedrock Converse |

Each tool result is then paired with the same result inside the request: by tool name (prefixes added by a framework are allowed) and by arguments. A result is saved once, the first time a request carries it. Results that cannot be paired are counted and never guessed.

Nothing is changed on the way: results and requests pass through untouched. No model is called by CanItKnow, and nothing is sent anywhere. Images and files are not saved, only their type and size.

**Tools that are plain functions**

```python
from canitknow import watch_tool

@watch_tool
def search_orders(customer_id): ...
```

For these, the report says when the return value reached the model cut short. The other findings need the fields of an MCP result.

**What each finding means, exactly**

| Finding | It is reported when |
|---|---|
| The model was not told that the tool failed | The tool result has `isError: true`, and: in the Anthropic format, the `tool_result` block was sent without `is_error: true`; in the OpenAI formats, which have no such field, the text sent has no word such as "error" or "failed", or it is identical to what was sent after a success. When the flag is lost but the text still says that the tool failed, it is shown as a note (`·`) and does not fail the report. |
| Structured data did not reach the model | A field of `structuredContent` whose name and whose value are both nowhere in what was sent. Short values (under 4 characters, numbers under 3 digits, true and false) are only looked for by the name of their field. |
| The result was cut short | Only a beginning of the text arrived, with nothing after it such as `...`, `[truncated]` or `380 more characters`. A text whose middle was removed counts too. |
| The model did not receive what the tool attached | An image, a sound or a file of the result has no counterpart in what was sent, and the text sent does not mention one. |
| A text from the tool did not reach the model | The text of the result is not in what was sent, not even its beginning: it was replaced or removed. The same data printed with other spacing does not count. |
| The model received an empty result | The tool returned something and the model was sent nothing. |
| A field changed while the model saw exactly the same thing | Two calls of the same tool differed in that field, and the model was sent the same thing for both. Needs at least two calls. |

To leave a finding out: `canitknow ignore isError`, `canitknow ignore structuredContent.took_ms`, `canitknow ignore structuredContent`, `canitknow ignore attachments`, `canitknow ignore text`.

**Limits**

- `canitknow run` is Python only, and only this process. A tool that is called from another process, or a model that is called from one, is not seen. For those, use `canitknow proxy`.
- Requests in another format, and requests sent with another HTTP library, are not read. The AWS SDK (`boto3`) is one of them: Bedrock requests are read when they go through `httpx` or `requests`, or through the proxy. The last line of the run then says that no request carried the tool results.
- When the conversation is kept by the provider (OpenAI `previous_response_id`), the request holds the results and not the calls they answer. They are then paired by the order of the calls, or by their text when the order is unclear. A result that cannot be recognised is counted as not seen.
- The structured-data check is a search for names and values. A value that is said in other words ("two orders" for `total: 2`) is reported as lost. Read the list before you act on it.
- The MCP specification asks servers to repeat structured data as text for older clients. A server that does this loses nothing in a client that only keeps the text. The finding shows up with servers that do not.
- It looks at the calls that happened during the run. A tool that was not called was not checked.

In Python: `find_hidden(recording)` returns a `Traffic` whose `dropped` list holds one `Dropped` per finding (`what`, `calls`, `of`, `fields`, `tool_said`, `model_got`, `minor`), next to `cut` and `hidden`.

## `canitknow proxy` and `canitknow wrap`

For an agent that is not in Python, or that runs in several processes. The same two things are watched as with `canitknow run`, from outside.

```sh
canitknow proxy [--port 4141] [--mcp NAME=URL] [--to URL] [--route NAME=URL] [--keep]
canitknow wrap [--port 4141] -- COMMAND [ARGS ...]
```

**1. The model.** Give your agent the proxy as the address of the model API. The proxy sends each request on to the real address, unchanged, and reads the tool results in it.

| Provider | Address to give your agent | Usual way to set it |
|---|---|---|
| Anthropic | `http://127.0.0.1:4141/anthropic` | `ANTHROPIC_BASE_URL`, or `baseURL` in the SDK |
| OpenAI | `http://127.0.0.1:4141/openai/v1` | `OPENAI_BASE_URL`, or `baseURL` in the SDK |
| Gemini | `http://127.0.0.1:4141/gemini` | `GOOGLE_GEMINI_BASE_URL`, or `httpOptions.baseUrl` in the SDK |
| Another one | `http://127.0.0.1:4141/NAME` | start the proxy with `--route NAME=URL` |

`--to URL` sends every request that has no such prefix to one provider, for example an OpenAI-compatible one.

**2. The tools.** Two cases:

- Your MCP server is started by a command: put `canitknow wrap --` in front of it, where your agent is told the command. `npx -y @your/mcp-server` becomes `canitknow wrap -- npx -y @your/mcp-server`.
- Your MCP server is at a URL: start the proxy with `--mcp NAME=URL` and connect your agent to `http://127.0.0.1:4141/mcp/NAME`.

Then run your agent. Ctrl+C stops the proxy and shows the report. `canitknow report` shows it again, in the folder where the proxy was started.

**What it does and does not do**

- It listens on `127.0.0.1` only: other machines cannot reach it.
- Requests and answers pass through unchanged, streaming included. Headers, and so API keys, are passed on in memory and never written to a file.
- `wrap` passes every line between your agent and the MCP server through unchanged. If the proxy is not running, the server still works, and nothing is recorded.
- Each start of the proxy begins with fresh recordings. `--keep` adds to the earlier ones.
- A request body compressed with anything other than gzip is passed on and not read.
- With only one of the two sides set up, there is nothing to compare: the report says which side is missing.
- Checked with the official JavaScript SDKs of Anthropic, OpenAI and Google, and the official MCP SDK for JavaScript: [`tests/agents/js`](https://github.com/DevWebDJ/canitknow/tree/main/tests/agents/js).

## `canitknow probe`

For apps you cannot run under `canitknow run` or behind the proxy: ChatGPT, the Claude apps, Gemini CLI, Codex, Cursor and others. The probe is an MCP server. Each of its tools returns a code word, such as `KRAM-407`, in one part of a tool result. The model is asked to send back every word it can see.

```sh
canitknow probe                 # for apps that start a command
canitknow probe --http          # for apps that need a URL (port 4142, change it with --port)
canitknow probe --results       # compare the apps probed so far
```

Then say to the app: **Run the canitknow probe: call probe_start and do what it says.**

| Tool | Where its code word is |
|---|---|
| `probe_text` | The text of the result |
| `probe_structured` | One word in the text and another in the structured data |
| `probe_structured_schema` | The same, from a tool that declares the shape of its structured data |
| `probe_status` | The result is an error, with the same text as a success. The model is asked whether it was told the call failed |
| `probe_blocks` | One in each of two text blocks, and one in the `_meta` of the result, which is not meant for the model |
| `probe_resource` | An embedded resource |
| `probe_link` | The description of a resource link |
| `probe_image` | Drawn in an image |
| `probe_long` | At 1,000, 2,000, 5,000, 10,000 and 20,000 characters of a long text |
| `probe_huge` | At 50,000, 100,000 and 150,000 characters. The model calls it only when you ask for the full probe |

`probe_submit` takes the answer and returns the table. Results are saved in `.canitknow/probes` in your home folder (or in the folder named by `CANITKNOW_PROBES`), one file per run, so that `--results` can compare apps.

**Apps that need a URL.** ChatGPT and claude.ai connect from the internet, so the probe must be reachable from there. Put a tunnel in front of it, give the app the tunnel address followed by `/mcp`, and stop the tunnel when you are done. The probe returns code words and nothing from your machine. Over HTTP it does not tell the app where the result was saved.

**What the apps ask you.** ChatGPT asks before the last step, and calls it suspicious: it sees random words sent back to an outside tool. That is what the probe does, so allow it once. It also asks before it opens the image. Without that, the image reaches the model as data it cannot look at.

**Limits**

- It relies on the answer of a model. A code word cannot be guessed, so a word that came back was really received. A word that did not come back was most likely not passed on, but a model can overlook one. Run it twice before you conclude.
- It tests the app with the probe's tools. Your own tools can be treated differently, for example when they return more data.
- It uses the model of the app, so it counts against your plan. The full probe sends about 200,000 characters.
- An app can change with any update. A result is true for the version that was probed.
- Gemini CLI: in December 2026 Google refused it for personal accounts and pointed to Antigravity. Its message says that Google Cloud and Enterprise accounts still work; that was not tried.

## `canitknow mcp`

The report as an MCP server, so that a coding agent can run the check and apply the fix.

```sh
claude mcp add canitknow -- canitknow mcp        # Claude Code
```

For another client, give it the command `canitknow` with the argument `mcp`. `--dir FOLDER` names the folder your agent is run from, when the client starts the server somewhere else.

| Tool | What it gives the agent |
|---|---|
| `canitknow_how_to` | How to check an agent in this project, step by step |
| `canitknow_report` | The report of the last run, as text, with a short summary as structured data |
| `canitknow_fix_instructions` | The findings written as instructions: where, what to change, how to check |
| `canitknow_ignore` | Remembers a field that does not matter |

The server reads the `.canitknow` folder. It does not run your agent and it changes none of your code: the coding agent does that, with its own tools and your permission.

## Watch one function, step by step

You wrote the function that builds what your agent sees, or the data does not come from an MCP tool? Put `@watch` on that function.

```python
from canitknow import watch

@watch
def to_agent_input(result):
    return {"text": result["text"]}
```

Run your app as usual. Your function works exactly as before. Then ask:

```sh
canitknow report
```

```text
CanItKnow?  ✗ 3 fields changed while the agent saw exactly the same thing

  Watched 400 calls to to_agent_input. The agent saw 5 different inputs.
  Your function passes on 23% of the data, by size.

  1. is_error
        The agent saw  {"text": "not found"}
        is_error was   false in 122 calls, true in 52 calls

  2. more_pages
        The agent saw   {"text": "showing 20 customers"}
        more_pages was  true in 72 calls, false in 37 calls

  3. total
        The agent saw  {"text": "showing 20 customers"}
        total was      57 in 40 calls, 20 in 37 calls, 140 in 32 calls

  Also hidden, but probably unimportant (they look like IDs, times or counters):
      request_id, took_ms
```

52 searches crashed, and the agent was told the same thing as when nothing matched. Want to see this report before you touch your code? Run `canitknow report --demo`.

It also tells you when a result was **cut short** and the agent was not told:

```text
  Cut short without telling the agent
      content was cut at 150 characters in 9 of 21 calls.
          the agent saw    …reports/q3.txt: revenue went up by 4.2%.
          it never saw     reports/q4.txt: Error - no such file or directory (0)…
```

Good to know:

- **Your data stays with you.** Calls are saved in a `.canitknow` folder next to your app. Nothing is sent anywhere. The folder is kept out of git for you.
- **Private fields:** `@watch(redact=["customer.email"])` saves a fingerprint instead of the value.
- **Off switch:** set the environment variable `CANITKNOW=off`. Recording also stops by itself after 5,000 calls.
- **After a fix:** when you edit the function, the old calls are dropped and recording starts fresh.
- **It lists what changed, not what matters.** You decide which hidden fields the right answer depends on.
- **Trimming results to save tokens?** Put `@watch` on the function that trims. The report says how much it keeps, and whether two different results ended up looking the same.

## `@watch`, `record` and `canitknow report`

```python
from canitknow import watch, record

@watch                                        # or @watch("tool results")
def to_agent_input(result): ...

@watch(redact=["customer.email"], limit=1000)
async def build_prompt(ticket, history): ...  # async works; several arguments are saved by name

record("search", raw_result, text_for_agent)  # by hand, when a decorator does not fit
```

| What | How it behaves |
|---|---|
| Where calls go | One file per function in `.canitknow/`, next to where your app runs. Change the folder with the environment variable `CANITKNOW_DIR`. |
| Privacy | Nothing leaves your machine. The folder gets a `.gitignore` so it stays out of git. `redact=[...]` saves a fingerprint instead of the value, so equal values still compare equal. |
| Safety | Recording never raises and never changes what your function returns. If it cannot write, it does nothing. |
| Limits | Stops after 5,000 calls per function (`limit=`). `CANITKNOW=off` switches it off. |
| After you edit the function | The old calls are dropped and recording starts fresh, so a report never mixes two versions of your code. `canitknow report --clear` does it by hand. |
| First call | Prints one line to stderr saying where it records. |

```sh
canitknow report
```

The report groups the recorded calls by what the agent saw. A field is **hidden** when it took different values inside one group. Fields that look like IDs, times or counters (by name, or because they are short and different on almost every call) are listed apart.

The report has four parts:

| Part | What it means |
|---|---|
| Hidden fields | The field took different values while the agent saw exactly the same thing. |
| Cut short | A text reached the agent as a beginning only, and nothing told the agent so. A text that ends with a short note (such as `[cut: 380 more characters]`), or an input with a flag such as `truncated: true` or `has_more: true`, counts as telling the agent. Texts under 20 characters are not checked. |
| Empty input | A count of the calls where the agent received nothing. It is a note, not a failure. |
| Passes on N% of the data | Size of what the agent saw, divided by the size of what your function received. Useful when the function exists to save tokens. |

| Option | What it does |
|---|---|
| `--for-agent` | Prints the findings as instructions to paste into a coding agent: where the function is, what is hidden, what to change, how to check. |
| `--html [FILE]` | Saves the report as one self-contained web page (default `canitknow-report.html`). It shows real data from your app. |
| `--save-test FIELD` | Writes `canitknow_FIELD.json`: real calls where that field was hidden, as cases for `canitknow check`. It holds real data from your app. |
| `--ignore FIELD` | Leaves a field out, this once. |
| `--clear` | Deletes the recordings. |
| `--demo` | Uses made-up traffic. Works with the options above. |

`canitknow ignore FIELD ...` remembers fields that do not matter in `canitknow.json` (`{"ignore": [...]}`), next to your app. Commit that file so that CI agrees with you. `canitknow ignore` alone shows the list.

In your test suite:

```python
from canitknow import assert_nothing_hidden

def test_agent_sees_everything_that_matters():      # runs after the code under @watch was used
    assert_nothing_hidden(ignore=["took_ms"])
```

In Python:

```python
from canitknow import find_hidden, load_recordings, assert_can_know

traffic = find_hidden(load_recordings()[0])
traffic.hidden                 # each has .field, .values, .calls, .sees, .seen_with
traffic.cut                    # each has .field, .calls, .of, .at, .kept, .removed, .mattered
traffic.noise, traffic.visible, traffic.empty, traffic.kept, traffic.ok
traffic.for_agent()            # the instructions for a coding agent
assert_can_know(traffic.to_cases("is_error"), to_agent_input)
```

`find_hidden` also takes any list of `(situation, sees)` pairs, so you can feed it logs you already have.

## Write a few cases, step by step

Use this when you know which decisions matter and want a test that says so.

**1. Write down a few situations, and the right decision for each.**

```python
cases = [
    {"name": "search worked, found nothing",
     "situation": {"text": "not found", "is_error": False},
     "decision": "say that nothing matched"},
    {"name": "search crashed",
     "situation": {"text": "not found", "is_error": True},
     "decision": "say the search failed"},
]
```

A `situation` is everything your system knows. A `decision` is the right thing to do.

**2. Bring the function that builds what your agent sees.** In your project you would import your real one. Here is a small one with the bug in it:

```python
def to_agent_input(result):          # yours: from myapp.adapters import to_agent_input
    return {"text": result["text"]}
```

**3. Ask.**

```python
from canitknow import check

print(check(cases, to_agent_input))
```

```text
CanItKnow?  ✗ NO   Best possible score: 1 of 2 (50%)
  ...
  How to fix it
      Let the agent see:  is_error
```

**4. Fix your function and ask again.**

```python
def to_agent_input(result):
    return {"text": result["text"], "is_error": result["is_error"]}

print(check(cases, to_agent_input))
```

```text
CanItKnow?  ✓ YES   Best possible score: 2 of 2 (100%)
```

The whole thing as one file: [`examples/quickstart.py`](https://github.com/DevWebDJ/canitknow/blob/main/examples/quickstart.py).

## Find the step that loses the information

Is your data changed by several functions before it reaches the agent? Pass them all, in order. The report names the guilty one.

```python
check(cases, [merge_tools, summarize])
```

```text
  Where the information got lost
      your data           3 of 3 possible
      after merge_tools   2 of 3 possible   dropped: dispute_open
      after summarize     1 of 3 possible   dropped: balance_due
```

Runnable version: [`examples/pipeline.py`](https://github.com/DevWebDJ/canitknow/blob/main/examples/pipeline.py).

## `check(cases, sees, ...)`

```python
from canitknow import check

report = check(cases, to_agent_input)
```

| Argument | What it is |
|---|---|
| `cases` | A list of dicts. Each has a `situation` (everything your system knows), a `decision` (the right thing to do), and optionally a `name`. |
| `sees` | The function that turns a situation into what the agent sees. Or a list of functions, run in order. Or `("name", function)` pairs, or a `{name: function}` dict, to choose the step names. Leave it out if every case already has a `"sees"` value. |
| `ignore=[...]` | Fields to pretend do not exist, such as IDs and timestamps. A unique ID makes two cases look "different" by accident. |
| `fields=[...]` | Only suggest these situation fields as a fix. Use it to keep private fields out of the suggestions. A name also allows everything inside it. |
| `costs={...}` | `{field: cost}`. The fix search prefers cheap fields. Fields you do not list cost 1. |
| `add=[...]` | Pretend the agent also sees these situation fields. Use it to try a fix before you write it. |

`assert_can_know(...)` takes the same arguments and raises `AssertionError` with the full report. Use it in tests.

A wrong argument raises `CaseError` with a message that says what to change.

## The report

`print(report)` gives the readable version.

| Question | Where to look |
|---|---|
| Can the agent know the right answer? | `report.can_know` (`True` or `False`) |
| What is the best any model could score on my cases? | `report.best_possible` of `report.total`, or `report.score` (0.0 to 1.0) |
| Which cases get mixed up? | `report.mixups`: each has `.sees`, `.cases`, `.decisions` |
| How much is left after each step? | `report.steps`: each has `.name`, `.best_possible`, `.dropped` |
| Which step dropped which field? | `report.lost`: each has `.field`, `.dropped_by`, `.between`, `.values` |
| What should I pass through? | `report.fix.fields`. Empty when there is nothing to suggest. |
| Is the answer missing from my data altogether? | `report.unknowable`: pairs of cases with identical data |
| Did my `fields` list hide a field that would help? | `report.blocked` |
| Anything I should double-check? | `report.warnings` |

For tools: `report.to_json()`, `report.to_dict()`, `report.to_markdown()`.

### What counts as "the same"

Two values are the same when they are equal as data. Key order in a dict does not matter. Objects (dataclasses, pydantic models, plain classes) are compared by their fields. Strings are compared character by character.

### How the fix is chosen

The cheapest set of fields that tells every mixed-up pair apart. On a tie: fewer fields first, then fields that do not look like an ID or a timestamp. With very many candidate fields the search switches to a quicker method, and the report says the set may not be the smallest (`report.fix.exact` is `False`).

## Only one payload at hand?

Give it one real tool result. It changes one field at a time and lists the fields whose changes the agent never sees.

```python
from canitknow import blind_spots

payload = {"text": "50 issues", "is_error": False, "took_ms": 212,
           "paging": {"is_last_page": False, "next_cursor": "abc123"}}

print(blind_spots(payload, lambda result: result["text"]))
```

```text
CanItKnow?  The agent is blind to 4 of 5 fields

  Change these and nothing the agent sees changes:
      is_error
      took_ms
      paging.is_last_page
      paging.next_cursor
```

From the command line: `canitknow blind payload.json --sees myapp.adapters:to_agent_input`.

## Not using Python? Use a JSON file

Run your own code in any language. For each case, save what the agent received as `"sees"`.

`captured.json`:

```json
{
  "cases": [
    {"name": "search worked", "situation": {"is_error": false}, "sees": "not found", "decision": "say that nothing matched"},
    {"name": "search crashed", "situation": {"is_error": true}, "sees": "not found", "decision": "say the search failed"}
  ]
}
```

```sh
canitknow check captured.json
```

Exit code `0` means the agent can know. `1` means it cannot. `2` means the file or the options are wrong.

## In CI

Keep your cases in a JSON file (`name`, `situation` and `decision` for each case, no `"sees"`) and point `--sees` at your function:

```yaml
- run: pip install git+https://github.com/DevWebDJ/canitknow
- run: canitknow check cases.json --sees myapp.adapters:to_agent_input --format md >> "$GITHUB_STEP_SUMMARY"
```

`--format md` writes a report you can read in the pull request. `--format json` is for scripts.

## `blind_spots(payload, sees, ignore=[...])`

```python
from canitknow import blind_spots

result = blind_spots(payload, to_agent_input)
result.blind      # no change to these changed what the agent sees
result.visible    # changing these does change what the agent sees
result.errors     # your function crashed on every change to these
```

Each field is changed in several ways (longer, shorter, emptied, much bigger), because a function may only read part of a value. It is a probe, not a proof: "blind" means none of the changes tried had any effect.

## Case files

A JSON file can hold a whole check.

```json
{
  "title": "Nothing matched, or the lookup failed?",
  "cases": [
    {"name": "search worked", "situation": {"text": "not found", "is_error": false}, "decision": "say that nothing matched"},
    {"name": "search crashed", "situation": {"text": "not found", "is_error": true}, "decision": "say the search failed"}
  ],
  "pipeline": [
    {"name": "to_agent_input", "keep": ["text"]}
  ],
  "ignore": ["request_id"],
  "fields": {"is_error": 1}
}
```

Something must say what the agent sees. Pick one:

| How | When to use it |
|---|---|
| `--sees module:function` on the command line | Your code is in Python. |
| A `"sees"` value on every case | Your code is in another language. Run it yourself and save the result. |
| A `"pipeline"` in the file | You want to describe the steps without code. Each step has a `name` and either `keep` or `drop` with a list of fields. |

`"fields"` is a list of names, or `{name: cost}`. `"ignore"` is a list of names. A file may also be just the list of cases.

In Python: `canitknow.load("cases.json").check(to_agent_input)`.

## Command line

```sh
canitknow demo [name] [--add FIELD] [--list]
canitknow run [--keep] FILE [ARGS ...] | -m MODULE [ARGS ...] | --demo
canitknow report [FILE ...] [--for-agent] [--html [FILE]] [--save-test FIELD] [--ignore FIELD] [--format text|json] [--demo] [--clear]
canitknow proxy [--port PORT] [--mcp NAME=URL] [--to URL] [--route NAME=URL] [--keep]
canitknow wrap [--port PORT] -- COMMAND [ARGS ...]
canitknow probe [--http] [--port PORT] [--results]
canitknow mcp [--dir FOLDER]
canitknow ignore [FIELD ...]
canitknow check FILE [--sees MODULE:FUNCTION] [--add FIELD] [--ignore FIELD] [--format text|md|json]
canitknow blind FILE --sees MODULE:FUNCTION [--ignore FIELD] [--format text|json]
```

`--sees` takes a module name, not a file path. For `./myapp/adapters.py`, write `myapp.adapters:to_agent_input` and run the command from the folder that contains `myapp`. Repeat `--sees` to chain several steps.

| Exit code | `check` | `blind` |
|---|---|---|
| `0` | The agent can know. | No blind field. |
| `1` | The agent cannot know. | At least one blind field. |
| `2` | The file or the options are wrong. | The file or the options are wrong. |

`report` exits with `0` when nothing important was hidden or lost, `1` when something was, and `2` when there is nothing to read. `run` exits with the exit code of your program, so it can replace `python` anywhere. To fail a build on a finding, run `canitknow report` after it.

Files must be saved as UTF-8.

## Speed

A check on a handful of cases takes milliseconds. The slow case is many cases that all look the same to the agent: a thousand of them, each with a different decision, take around ten seconds.
