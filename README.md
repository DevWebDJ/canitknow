<p align="center">
  <img src="https://raw.githubusercontent.com/DevWebDJ/canitknow/main/docs/assets/logo-160.png" width="96" height="96" alt="CanItKnow? logo">
</p>

<h1 align="center">CanItKnow?</h1>

<p align="center"><b>Find the AI failures that a smarter model can't fix.</b></p>

<p align="center">Run your agent once. See what your tools returned and the model never received.<br>Python or any other language. Claude, GPT or Gemini. Nothing to change in your code.</p>

<p align="center">
  <a href="https://github.com/DevWebDJ/canitknow/actions/workflows/ci.yml"><img src="https://github.com/DevWebDJ/canitknow/actions/workflows/ci.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/dependencies-0-brightgreen" alt="0 dependencies">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="MIT license">
</p>

<p align="center">
  <a href="https://devwebdj.github.io/canitknow/"><b>Try the live demo</b></a> (10 seconds, nothing to install)
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/DevWebDJ/canitknow/main/docs/assets/hero.svg" width="760" alt="A search that worked and a search that crashed both reach the agent as the same text: not found.">
</p>

## The problem

Your agent calls a search tool twice. Both times the model gets `No orders found.`

One search worked and found nothing. **The other one crashed.** The tool said so: it set its error flag. The flag was dropped on the way to the model.

How would the model know which is which? It can't. A bigger model will not fix that. A better prompt will not fix that. The information is gone.

It happens between the tool and the model, in code you rarely read: your agent framework, an adapter, a "keep the first 500 characters" helper. **CanItKnow? shows you what was lost there.**

- **Nothing to change.** Run your agent with one command.
- **No model calls of its own.** `run` and `proxy` need no API key and cost no tokens.
- **Stays on your machine.** What it records never leaves your computer.
- **Small.** Pure Python, zero dependencies.

## Try it in 10 seconds

```sh
pip install git+https://github.com/DevWebDJ/canitknow
canitknow run my_agent.py        # instead of: python my_agent.py
```

Your agent runs as usual. When it ends, you get this:

```text
CanItKnow?  ✗ 4 of 5 tools lost information on the way to the model

  Watched 11 tool results, from the tool to the request sent to the model.
  (Anthropic format.)

  find_orders   (4 calls)
      ✗ The model was not told that the tool failed.
          The tool marked 1 result as an error. The error flag did not reach the model.
          The text does not say so either.
          The model saw exactly what it sees after a success.
              the tool said    {"isError": true, "text": "No orders found.", "structuredContent": {"error": {"code": "DB_TIMEOUT", "retryabl…
              the model got    {"content": "No orders found."}
      ✗ Structured data did not reach the model: has_more, total
          In 4 of 4 calls that had it.
          That includes the details of an error: error.code, error.retryable.

  get_invoice   (2 calls)
      ✗ Structured data did not reach the model: amount_due, status
          In 2 of 2 calls that had it.

  read_log   (2 calls)
      ✗ The result was cut short at 500 characters, with nothing to say so.
          In 2 of 2 calls.
              the model saw    …d ⏎ 10:07 INFO payments: batch 7 processed
              it never saw     , 40 payments, all accepted ⏎ 10:08 INFO payments: batch 8 processed, 40…

  sales_chart   (1 call)
      ✗ The model did not receive what the tool attached (image).
          In 1 of 1 call that had one.

  ✓ Nothing lost: server_time   (2 calls)
```

No agent at hand? `canitknow run --demo` prints this report from made-up data.

| You have | Run |
|---|---|
| An agent in Python | `canitknow run my_agent.py` |
| An agent in JavaScript, Go or anything else | `canitknow proxy` |
| A chat app or coding assistant that uses MCP tools (ChatGPT, Claude, Codex, Gemini CLI, Cursor) | `canitknow probe` |

## What it found

Everything below was measured in December 2026, with no real model and no API key for the first two tables. You can run all of it again: [`tests/agents`](https://github.com/DevWebDJ/canitknow/tree/main/tests/agents).

### In agent frameworks and in the vendors' own SDKs

The same five MCP tools were run through each of them at its **default settings**. Then what the tools returned was compared with what the model was sent. Every cell was checked by hand in the raw request.

| Through | Error flag | Structured data | Long text | Image |
|---|---|---|---|---|
| **Anthropic SDK** 2.23.0 (its MCP helpers and tool runner) | ✓ passed on | ✗ **not sent** | ✓ whole | ✓ passed on |
| **OpenAI Agents SDK** 0.28.0 | ✗ **not sent** | ✗ **not sent** | ✓ whole | ✓ passed on |
| **Google Gen AI SDK** 3.12.0 (an MCP session given as a tool) | ✓ passed on | ✓ sent | ✓ whole | · sent as characters the model cannot look at |
| **LangChain** (`langchain-mcp-adapters` 0.3.1) | ✓ passed on | ✗ **not sent** | ✓ whole | ✓ passed on |
| **LlamaIndex** (`llama-index-tools-mcp` 0.7.0) | · only as words in the text | ✓ sent, as text | ✓ whole | · sent as characters the model cannot look at |
| **Pydantic AI** 2.83.0 | ✓ passed on | ✓ sent, as text | ✓ whole | ✓ passed on |

What that means for the model:

- With the OpenAI Agents SDK, a search that crashed and a search that found nothing arrived as the same text: `No orders found.`
- With the Anthropic SDK, the OpenAI Agents SDK and LangChain, the amount and the status of an invoice never arrived. The model got `Invoice for ACME Ltd.` and nothing else.
- With Pydantic AI, all four arrived. One thing to know: when a result has structured data and no attachment, the model gets that data **in place of** the tool's own text. `Found 2 orders for ada.` was not sent. We found no setting for it.

### In the model formats themselves

Some losses are not a choice of your framework: the format of the model API has no place for the information. This is what a tool result can hold in each one, read from the request types of each vendor's SDK and confirmed with an agent written to pass everything on.

| Format | A field that says "the tool failed" | Structured data | An image |
|---|---|---|---|
| Anthropic Messages | ✓ `is_error` | as text | ✓ |
| OpenAI Chat Completions | ✗ none: it must be said in the text | as text | ✗ text only |
| OpenAI Responses | ✗ none: it must be said in the text | as text | ✓ |
| Gemini | · by convention, the key `error` | ✓ a JSON object | ✓ |
| Bedrock Converse | ✓ `status` | ✓ a `json` block | ✓ |

So an agent that moves from Claude to GPT loses the error flag unless its code writes the error into the text.

### In the apps

`canitknow probe` asks the model inside an app which code words it can see. A different word sits in each part of a tool result.

| What the MCP tool returned | Claude Code 2.1.353, on a PC | Claude Code 2.1.354, cloud build | Codex CLI 0.177.4 | ChatGPT on the web, GPT-6.2 |
|---|---|---|---|---|
| Text, the error flag, a second text block, an embedded resource | ✓ | ✓ | ✓ | ✓ |
| Structured data | ✓ | ✗ **not passed on** | ✓ | ✓ |
| The tool's own text, when the result also has structured data | ✗ **not passed on** | ✓ | ✓ | ✗ **not passed on** when the tool declares the shape of its data |
| The description of a resource link | ✓ | ✓ | ✓ | ✗ **not passed on** |
| An image | ✓ | ✓ | ✓ | · only after you allow ChatGPT to open the attachment |
| A text of 25,000 characters | ✓ whole | ✓ whole | ✓ whole | ✓ whole |
| A text of 200,000 characters | replaced by a notice that it was too long and was saved to a file | not run | ✓ whole | ✓ whole, read with code |

So the same tool result reaches the model as its text in one app and as its structured data in another. Two builds of Claude Code made opposite choices. A tool that puts a fact in only one of the two places will lose it somewhere.

Runs: Claude Code on a PC four times (one of them over HTTP, with the same result), Codex and ChatGPT twice, the cloud build once. The 200,000-character text was run once per app. The Claude chat apps and Google's Antigravity are not in the table yet: run `canitknow probe` on yours (it takes two minutes, see below) and [send the result](https://github.com/DevWebDJ/canitknow/issues/new?template=failure-case.yml).

### Read it fairly

- **The test server is built to show losses.** Its text does not repeat its structured data. The MCP specification asks servers to repeat it for older clients. With a server that does, the "structured data" column and the Claude Code row lose nothing.
- **Settings exist.** The OpenAI Agents SDK has `use_structured_content=True`. LangChain keeps the structured data in the tool message's `artifact`, and `tool_interceptors` can add it to the text. We found no such setting in LlamaIndex.
- **These are design choices as much as bugs,** and a later release can behave differently.
- **The probe relies on the answer of a model.** A code word cannot be guessed, so a word that came back was really received. A word that did not come back could also have been overlooked.

Then run it on **your** agent, with **your** tools. That is the result that counts.

## From finding to fix

| You want to | Run |
|---|---|
| See the report again | `canitknow report` |
| Hand the fix to your coding agent | `canitknow report --for-agent` prints instructions to paste into Claude Code, Cursor or another one |
| Say "this does not matter" | `canitknow ignore structuredContent.took_ms`. Remembered in `canitknow.json`, which you can commit |
| Share the result | `canitknow report --html` saves one web page |
| Fail a build when something is lost | `canitknow report` exits with code 1 |

**Using a coding agent?** Give it the report as tools: add an MCP server with the command `canitknow mcp` (for example `claude mcp add canitknow -- canitknow mcp`). Or paste this and let it do the work:

```text
Install the Python package canitknow. Run our agent with `canitknow run <the file that starts it>`
so that its tools are called. Then run `canitknow report --for-agent` and follow what it prints.
```

## Five ways to use it

Start with the one that fits what you have. The last two are for when you want to look closer.

### 1. A Python agent: `canitknow run`

```sh
canitknow run my_agent.py --your --own options
canitknow run -m my_package.agent
```

While your agent runs, two things are watched in that process:

1. **What each tool returned.** Every MCP tool call, with its error flag, its structured data, its full text and its attachments.
2. **What the model was sent.** Each request to the model, in the Anthropic, OpenAI, Gemini or Bedrock Converse format, where the same tool result appears as the model really gets it.

The report is the difference between the two. It works with any framework built on the `mcp` package, because it does not look at your code. It looks at both ends.

- **Started by something else** (a web server, `pytest`)? Put `import canitknow.auto` anywhere before the agent runs.
- **Tools that are plain Python functions?** Put `@watch_tool` on them (`from canitknow import watch_tool`).
- **After a fix,** run it again. Each run starts from fresh recordings.
- **Your data stays with you.** Results are saved in a `.canitknow` folder next to your app, kept out of git for you. The bytes of images and files are not saved.
- **Off switch:** set the environment variable `CANITKNOW=off`.

What each finding means exactly, and what is not seen: [reference](https://github.com/DevWebDJ/canitknow/blob/main/docs/reference.md#canitknow-run-import-canitknowauto-and-watch_tool).

### 2. Any other language: `canitknow proxy`

Your agent is in JavaScript, Go, Rust or anything else? The same two things are watched from outside.

```sh
canitknow proxy
```

It prints the lines to use. There are two:

```sh
# 1. the model: send its requests through the proxy
ANTHROPIC_BASE_URL=http://127.0.0.1:4141/anthropic       # or the baseURL option of your SDK
OPENAI_BASE_URL=http://127.0.0.1:4141/openai/v1
GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:4141/gemini

# 2. the tools: put `canitknow wrap --` in front of the command of your MCP server
canitknow wrap -- npx -y @your/mcp-server
```

Run your agent, then `canitknow report`. Requests pass through unchanged, and so does streaming. The proxy listens on your machine only, and your API key is never written anywhere. An MCP server at a URL: `canitknow proxy --mcp NAME=URL`. More: [reference](https://github.com/DevWebDJ/canitknow/blob/main/docs/reference.md#canitknow-proxy-and-canitknow-wrap).

### 3. A chat app or a coding assistant: `canitknow probe`

Nobody can look inside ChatGPT, Claude or a coding assistant. So the probe asks the model. It is an MCP server whose tools return a different code word in each part of a result: the text, the structured data, an image, a second block, far down a long text. The model sends back the words it can see.

1. Add it to the app as an MCP server. Command: `canitknow`, argument: `probe`. For example `claude mcp add canitknow-probe -- canitknow probe`. Apps that need a URL (ChatGPT, claude.ai): `canitknow probe --http`.
2. Say to the app: **Run the canitknow probe: call probe_start and do what it says.**
3. Compare the apps you tried: `canitknow probe --results`

It uses the model of the app, so it costs a little of your plan. More, and its limits: [reference](https://github.com/DevWebDJ/canitknow/blob/main/docs/reference.md#canitknow-probe).

### 4. Watch one function of your own

You wrote the function that builds what your agent sees, or the data does not come from an MCP tool? Put `@watch` on that function and run your app as usual.

```python
from canitknow import watch

@watch
def to_agent_input(result):
    return {"text": result["text"]}
```

`canitknow report` then lists every field that changed while the agent saw exactly the same thing:

```text
  1. is_error
        The agent saw  {"text": "not found"}
        is_error was   false in 122 calls, true in 52 calls
```

52 searches crashed, and the agent was told the same thing as when nothing matched. See the whole report with `canitknow report --demo`. Private fields, limits, and turning a finding into a test: [reference](https://github.com/DevWebDJ/canitknow/blob/main/docs/reference.md#watch-one-function-step-by-step).

### 5. Write a few cases (exact, good for tests)

Use this when you know which decisions matter and want a test that says so. You write down a few situations and the right decision for each, and `check` tells you whether your function lets the agent tell them apart.

```python
from canitknow import check

cases = [
    {"name": "search worked, found nothing",
     "situation": {"text": "not found", "is_error": False},
     "decision": "say that nothing matched"},
    {"name": "search crashed",
     "situation": {"text": "not found", "is_error": True},
     "decision": "say the search failed"},
]

def to_agent_input(result):          # yours: from myapp.adapters import to_agent_input
    return {"text": result["text"]}

print(check(cases, to_agent_input))
```

```text
CanItKnow?  ✗ NO   Best possible score: 1 of 2 (50%)
  ...
  How to fix it
      Let the agent see:  is_error
```

Step by step, with the fix: [reference](https://github.com/DevWebDJ/canitknow/blob/main/docs/reference.md#write-a-few-cases-step-by-step). To see one without writing anything: `canitknow demo`.

## Then keep it fixed

### In your tests

```python
from canitknow import assert_can_know

def test_agent_can_tell_a_crash_from_an_empty_result():
    assert_can_know(cases, to_agent_input)
```

It passes with the fixed function from step 4. When somebody removes `is_error` again, it fails and prints the full report. Runnable version: [`examples/test_my_adapter.py`](https://github.com/DevWebDJ/canitknow/blob/main/examples/test_my_adapter.py).

### More

- Several functions between your data and the agent? Pass them all, and the report [names the one that loses the field](https://github.com/DevWebDJ/canitknow/blob/main/docs/reference.md#find-the-step-that-loses-the-information).
- Only one payload and no traffic yet? [`blind_spots`](https://github.com/DevWebDJ/canitknow/blob/main/docs/reference.md#only-one-payload-at-hand) lists the fields the agent never sees.
- Not using Python? [Use a JSON file](https://github.com/DevWebDJ/canitknow/blob/main/docs/reference.md#not-using-python-use-a-json-file) with what the agent received.
- [Run it in CI](https://github.com/DevWebDJ/canitknow/blob/main/docs/reference.md#in-ci) and read the report in the pull request.

## When the answer is not in your data

Sometimes no field can help, because nobody recorded the thing that matters. The report says so instead of suggesting a fix. Try `canitknow demo factory`.

## How it works

When you run your agent, in Python or through the proxy:

1. Each tool result is kept as the tool returned it.
2. Each request to the model is read. The same tool result is found in it, by tool name and arguments. When the request does not name the tool (the conversation is kept by the provider), it is found by the order of the calls and by its text, or not at all.
3. The two are compared: is the error flag there, are the fields of the structured data there, is the whole text there, are the attachments there?

When you watch a function or write cases:

1. Your cases, or the recorded calls, are run through your function and grouped by what the agent ends up seeing.
2. If one group holds cases that need different decisions, nobody can get them all right from that input.
3. For each mixed-up pair, the last step where the two still looked different is found. The fields that differed there are the ones that got dropped.

That is a comparison of two texts, a group-by, and a small set-cover search. It is exact matching on your own data. There is no AI inside and nothing to tune.

## What it does not do

- **It does not test your model.** It shows what the model was not given. It does not prove the model would have used it.
- **It lists what was lost, not what matters.** You decide which lost fields the right answer depends on. `canitknow ignore` removes the others.
- **It checks one tool result at a time.** If your agent can get the missing fact somewhere else (an earlier message, another tool call), it is not stuck.
- **It only knows what it was shown.** A tool that was not called during the run was not checked.
- **It reads the Anthropic, OpenAI, Gemini and Bedrock Converse formats.** Anything else is counted as "not seen", never guessed. `canitknow run` sees one Python process. For the rest there is `canitknow proxy`.
- **The probe is the least exact part.** It relies on what a model answers, and it tests the app with the probe's tools, not with yours.
- **The structured-data check is a search for names and values.** A value that is said in other words ("two orders" for `total: 2`) is listed as lost. Read the list before you act on it.
- **It compares exactly.** Two inputs that differ by one character count as different, so a unique ID can make two cases look "different" by accident. Use `ignore` to check without it.

## Examples and reference

- `canitknow demo --list` shows the five built-in examples. All data is made up. Three of them recreate the pattern of bugs reported in public MCP servers ([fastmcp #7015](https://github.com/PrefectHQ/fastmcp/issues/7015), since fixed; [atlassian-mcp-server #118](https://github.com/atlassian/atlassian-mcp-server/issues/118); [github-mcp-server #2250](https://github.com/github/github-mcp-server/issues/2250)). They do not run that code and say nothing about current releases.
- Runnable scripts: [`examples/`](https://github.com/DevWebDJ/canitknow/tree/main/examples).
- Every option, every report field, the JSON file format: [`docs/reference.md`](https://github.com/DevWebDJ/canitknow/blob/main/docs/reference.md).

## Related work

The idea is old and simple: if two situations look the same, no rule can treat them differently. CanItKnow? does not invent it. It packs it into a small test you can run on your own code. For background, see the `isError` flag in the [MCP specification](https://modelcontextprotocol.io/specification/2026-07-28/server/tools), the study [A Taxonomy of Runtime Faults in Model Context Protocol Servers](https://arxiv.org/abs/2606.05339), and the benchmarks [DC-Bench](https://arxiv.org/abs/2612.01503) and [AgentAbstain](https://arxiv.org/abs/2607.10059).

Tools with a different job: [MCP Inspector](https://github.com/modelcontextprotocol/inspector) (inspect a server), [Tool-Semantics](https://github.com/askmy-stack/tool-semantics) (compare tool interfaces between versions), [Agent Crash Test](https://github.com/pavloparaschakis/agent-crash-test) (inject failures). If you know a project that already does this well, please open an issue so it can be linked here.

## Share a case

Seen two different situations reach an agent as the same input? [Open an issue](https://github.com/DevWebDJ/canitknow/issues/new?template=failure-case.yml) with the smallest version of it. See [CONTRIBUTING.md](https://github.com/DevWebDJ/canitknow/blob/main/CONTRIBUTING.md).

## License

[MIT](https://github.com/DevWebDJ/canitknow/blob/main/LICENSE)
