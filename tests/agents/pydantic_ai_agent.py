"""Pydantic AI over MCP tools, at its default settings.

    python pydantic_ai_agent.py

Pydantic AI's own MCP client (MCPToolset, built on the FastMCP client) starts shop_server.py
over stdio, and its standard Agent does the rest: nothing here touches a tool result.
Model class: AnthropicModel, pointed at the stand-in of pydantic_ai_fake_model.py (fake_model.py
plus streaming, which AnthropicModel uses at default settings): no model is called.
"""
import asyncio
import os
from pathlib import Path

os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")   # no "is there a newer release?" request

from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

import pydantic_ai_fake_model as fake_model

HERE = Path(__file__).resolve().parent


async def main():
    _, url = fake_model.start()
    model = AnthropicModel("claude-opus-5-5", provider=AnthropicProvider(api_key="not-a-real-key", base_url=url))
    shop = MCPToolset(HERE / "shop_server.py")          # the path of a .py file: started over stdio
    agent = Agent(model, instructions="You look after a shop.", toolsets=[shop])
    result = await agent.run("Check on the shop.")
    print(result.output)
    print("agent finished")


if __name__ == "__main__":
    asyncio.run(main())
