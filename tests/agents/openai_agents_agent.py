"""The OpenAI Agents SDK over MCP tools, at its default settings.

    python openai_agents_agent.py

The SDK's own MCP client (MCPServerStdio) starts shop_server.py, and its standard
Agent and Runner do the rest: nothing here touches a tool result.
The model is a stand-in that runs on this machine (see fake_model.py): no model is called.
"""
import asyncio
import os
import sys

from agents import Agent, Runner, set_default_openai_client, set_tracing_disabled
from agents.mcp import MCPServerStdio
from openai import AsyncOpenAI

import fake_model

HERE = os.path.dirname(os.path.abspath(__file__))


async def main():
    _, url = fake_model.start()
    set_tracing_disabled(True)          # nothing is uploaded to OpenAI
    set_default_openai_client(AsyncOpenAI(api_key="not-a-real-key", base_url=url + "/v1", max_retries=0),
                              use_for_tracing=False)
    params = {"command": sys.executable, "args": [os.path.join(HERE, "shop_server.py")]}
    async with MCPServerStdio(params=params, name="shop") as shop:
        agent = Agent(name="Shop assistant", instructions="You look after a shop.", mcp_servers=[shop])
        result = await Runner.run(agent, "Check on the shop.")
    print(result.final_output)
    print("agent finished")


if __name__ == "__main__":
    asyncio.run(main())
