# Changelog

## 1.0.0

First public release.

- `canitknow run my_agent.py`: nothing to change in your code. It runs your agent, watches what each MCP tool returns and what is sent to the model (Anthropic, OpenAI, Gemini and Bedrock Converse formats), and reports what was lost in between: an error flag, structured data, an image or a file, a text that was replaced, a result cut short. `import canitknow.auto` does the same from inside a program, and `@watch_tool` covers tools that are plain functions. `canitknow run --demo` shows the report on made-up data.
- `canitknow proxy` and `canitknow wrap`: the same check for an agent in any language. The proxy passes the requests to the model on unchanged and reads the tool results in them. `wrap` goes in front of the command of an MCP server. An MCP server at a URL goes through `--mcp NAME=URL`.
- `canitknow probe`: an MCP server that tests a chat app or a coding assistant. Its tools return a code word in each part of a result, and the model sends back the words it can see. `canitknow probe --results` compares the apps you tried.
- `canitknow mcp`: the report as an MCP server, so that a coding agent can read it and apply the fix.
- Tool results sent without the name of their tool (a conversation kept by the provider) are paired by the order of the calls, or by their text.
- `@watch`: one line on the function that builds your agent's input. It records real calls on your machine. `canitknow report` then lists the fields that changed while the agent saw exactly the same thing. No examples to write. Works on async functions, has an off switch (`CANITKNOW=off`), a limit, and `redact=[...]` for private fields.
- The report also says when a text reached the agent **cut short** with nothing to say so, counts empty inputs, and says how much of the data your function passes on.
- `canitknow report --for-agent` prints the findings as instructions for a coding agent. `canitknow report --html` saves a shareable page. `canitknow ignore FIELD` remembers fields that do not matter. `assert_nothing_hidden()` guards a test suite.
- `canitknow report --save-test FIELD` turns real recorded calls into a test. `canitknow report --demo` shows the report on made-up traffic.
- `check(cases, your_function)`: finds cases that need different decisions but reach the agent as the same input, and the best possible score on your cases.
- Pass several steps to see which step dropped which field.
- Suggests the cheapest set of fields to pass through, with optional costs and an allow-list. Prefers real fields over IDs and timestamps.
- Says so when no field can help because the answer is not in your data.
- `assert_can_know(...)` for test suites.
- `blind_spots(payload, your_function)`: lists the fields the agent never sees, from one payload and no labels. Each field is changed in several ways, so a field that is only partly used still counts as seen.
- JSON case files and a command line: `canitknow demo`, `canitknow check`, `canitknow blind`. Text, Markdown and JSON output. Exit code 1 when the agent cannot know.
- Warns when cases are only told apart by an identifier or a timestamp. `ignore=[...]` checks without it.
- Objects (dataclasses, pydantic models, plain classes) are compared by their fields.
- Every wrong input gives a one-line message and exit code 2, never a traceback.
- Five built-in examples and an interactive demo page.
- Pure Python, no dependencies, Python 3.9+.
