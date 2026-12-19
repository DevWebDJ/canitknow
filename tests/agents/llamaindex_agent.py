"""The standard LlamaIndex agent over MCP tools, at default settings.

    python llamaindex_agent.py

MCP client: llama-index-tools-mcp (BasicMCPClient + McpToolSpec). Agent: FunctionAgent,
the function-calling agent of llama_index.core.agent.workflow. Model class: Anthropic
(llama-index-llms-anthropic), pointed at a stand-in that runs on this machine: no model
is called. The stand-in is llamaindex_fake_model.py, a copy of fake_model.py that can
also answer as a stream, because FunctionAgent streams by default.
"""
import asyncio
import os
import sys

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.anthropic import Anthropic
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec

import llamaindex_fake_model as fake_model

HERE = os.path.dirname(os.path.abspath(__file__))


async def main():
    _, url = fake_model.start()
    client = BasicMCPClient(sys.executable, args=[os.path.join(HERE, "shop_server.py")])
    tools = await McpToolSpec(client=client).to_tool_list_async()
    model = Anthropic(model="claude-opus-5-5", api_key="not-a-real-key", base_url=url, max_retries=0)
    agent = FunctionAgent(tools=tools, llm=model)
    await agent.run("Check on the shop.")
    print("agent finished")


if __name__ == "__main__":
    asyncio.run(main())
