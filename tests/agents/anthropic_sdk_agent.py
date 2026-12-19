"""The Anthropic SDK's own MCP helpers, at their default settings.

    python anthropic_sdk_agent.py

`async_mcp_tool` turns each MCP tool into a tool for the SDK's tool runner, and the
runner does the rest: nothing here touches a tool result.
The model is the stand-in of fake_model.py: no model is called.
"""
import asyncio
import os
import sys

import anthropic
from anthropic.lib.tools.mcp import async_mcp_tool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import fake_model

HERE = os.path.dirname(os.path.abspath(__file__))


async def main():
    _, url = fake_model.start()
    client = anthropic.AsyncAnthropic(api_key="not-a-real-key", base_url=url, max_retries=0)
    server = StdioServerParameters(command=sys.executable, args=[os.path.join(HERE, "shop_server.py")])
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = (await session.list_tools()).tools
            runner = client.beta.messages.tool_runner(
                model="claude-opus-5-5", max_tokens=1000,
                tools=[async_mcp_tool(tool, session) for tool in listed],
                messages=[{"role": "user", "content": "Check on the shop."}])
            async for _ in runner:
                pass
    print("agent finished")


if __name__ == "__main__":
    asyncio.run(main())
