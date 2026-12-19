"""The standard LangChain agent over MCP tools, at default settings.

    python langchain_agent.py

MCP client: langchain-mcp-adapters (MultiServerMCPClient). Agent: langchain.agents.create_agent
(a LangGraph graph). Model class: ChatAnthropic, pointed at the stand-in of fake_model.py:
no model is called. Needs `mcp<2` (langchain-mcp-adapters 0.3.1 does not import with mcp 2.x).
"""
import asyncio
import os
import sys

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_mcp_adapters.client import MultiServerMCPClient

import fake_model

HERE = os.path.dirname(os.path.abspath(__file__))


async def main():
    _, url = fake_model.start()
    client = MultiServerMCPClient({"shop": {
        "transport": "stdio", "command": sys.executable, "args": [os.path.join(HERE, "shop_server.py")]}})
    tools = await client.get_tools()
    model = ChatAnthropic(model="claude-opus-5-5", api_key="not-a-real-key", base_url=url, max_retries=0)
    agent = create_agent(model, tools)
    await agent.ainvoke({"messages": [{"role": "user", "content": "Check on the shop."}]})
    print("agent finished")


if __name__ == "__main__":
    asyncio.run(main())
