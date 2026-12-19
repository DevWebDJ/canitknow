"""Google's Gen AI SDK with an MCP session as a tool, at its default settings.

    python google_genai_agent.py

The SDK takes the MCP session itself in `tools=[...]`, calls the tools the model asks
for and sends the results back ("automatic function calling"): nothing here touches a
tool result. The model is the stand-in of fake_model.py: no model is called.
"""
import asyncio
import os
import sys

from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import fake_model

HERE = os.path.dirname(os.path.abspath(__file__))


async def main():
    _, url = fake_model.start()
    client = genai.Client(api_key="not-a-real-key", http_options=types.HttpOptions(base_url=url))
    server = StdioServerParameters(command=sys.executable, args=[os.path.join(HERE, "shop_server.py")])
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            reply = await client.aio.models.generate_content(
                model="gemini-test", contents="Check on the shop.",
                config=types.GenerateContentConfig(tools=[session]))
            print(reply.text)
    print("agent finished")


if __name__ == "__main__":
    asyncio.run(main())
