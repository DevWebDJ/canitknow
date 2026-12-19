# The agents behind the framework table

These files reproduce the tables of "What it found" in the main README. Nothing here calls a real model, and no API key is needed.

| File | What it is |
|---|---|
| `shop_server.py` | An MCP server with five tools: orders, invoices, a log, a chart, the time. Each returns something a client can lose: an error flag, structured data, a long text whose last line matters, an image. |
| `fake_model.py` | A stand-in for the model API. It runs on your machine, answers in the Anthropic and OpenAI formats, and always asks for the same ten tool calls. |
| `plain_agent.py` | A hand-written agent loop. `careless` keeps the text and cuts it at 500 characters. `careful` passes everything on. |
| `langchain_agent.py` | LangChain's standard agent with `langchain-mcp-adapters`, default settings. |
| `openai_agents_agent.py` | The OpenAI Agents SDK with its own MCP client, default settings. |
| `llamaindex_agent.py` | LlamaIndex's `FunctionAgent` with `llama-index-tools-mcp`, default settings. |
| `pydantic_ai_agent.py` | Pydantic AI's `Agent` with its own MCP client, default settings. |
| `anthropic_sdk_agent.py` | The Anthropic SDK's own MCP helpers and tool runner, default settings. |
| `google_genai_agent.py` | Google's Gen AI SDK with an MCP session given as a tool, default settings. |
| `js/agent.mjs` | A hand-written agent in JavaScript with the official SDKs of Anthropic, OpenAI and Google. It is watched from outside, with `canitknow proxy`. |

## Run one

Each framework gets its own environment, because their requirements differ (for example, `langchain-mcp-adapters` 0.3.1 needs `mcp<2`).

```sh
python -m venv .venv
.venv/bin/pip install git+https://github.com/DevWebDJ/canitknow mcp openai-agents      # or the packages of another framework
.venv/bin/canitknow run tests/agents/openai_agents_agent.py
```

On Windows, write `.venv\Scripts\` in place of `.venv/bin/`.

| Agent | Packages to install next to `canitknow` |
|---|---|
| `plain_agent.py` | `mcp anthropic openai` |
| `langchain_agent.py` | `"mcp<2" langchain langgraph langchain-anthropic langchain-mcp-adapters` |
| `openai_agents_agent.py` | `mcp openai-agents` |
| `llamaindex_agent.py` | `mcp llama-index-core llama-index-tools-mcp llama-index-llms-anthropic` |
| `pydantic_ai_agent.py` | `mcp "pydantic-ai-slim[anthropic,mcp]"` |
| `anthropic_sdk_agent.py` | `mcp anthropic` |
| `google_genai_agent.py` | `mcp google-genai` |

## Run the JavaScript agent

It needs Node.js, and Python for the test server. Three terminals, all in `tests/agents/js` after `npm install`:

```sh
python ../fake_model.py 4150                 # 1. the stand-in for the model
canitknow proxy --route anthropic=http://127.0.0.1:4150 --route openai=http://127.0.0.1:4150 --route gemini=http://127.0.0.1:4150     # 2. the proxy
node agent.mjs anthropic                     # 3. the agent (or: openai, gemini)
```

Then stop the proxy with Ctrl+C: it shows the report. The `--route` options are only there to send the requests to the stand-in. With a real model, leave them out. The agent starts the test server through `canitknow wrap --`, so `canitknow` and the `mcp` package must be installed for the `python` it finds.

## Read the result fairly

- **The server is built to show losses.** Its text does not repeat its structured data, and one of its errors has the same text as a success. The MCP specification asks servers to repeat structured data as text for older clients. With a server that does, a client that keeps only the text loses nothing.
- **Default settings only.** Some frameworks have a setting that changes the result. The main README names the ones we found.
- **Versions matter.** The table gives the versions that were run. A later release can behave differently: run the agent again to see.
- **These are design choices as much as bugs.** A framework can have good reasons to send only the text. The point is that you should know what your model was given.
