"""A hand-written agent loop over MCP tools, the way many are written, for five model APIs.

    python plain_agent.py careless anthropic
    python plain_agent.py careful gemini

Style:
  careless   keeps the text of a tool result and cuts it at 500 characters;
  careful    passes on everything the format of that API can carry: the error flag,
             the structured data, the image, and it says when it cuts.

API: anthropic, openai (Chat Completions), responses (OpenAI Responses), gemini, bedrock (Converse).
The model is a stand-in that runs on this machine (see fake_model.py): no model is called.
"""
import asyncio
import base64
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import fake_model

HERE = os.path.dirname(os.path.abspath(__file__))
LIMIT = 500
ASK = "Check on the shop."


def failed(result):
    return bool(getattr(result, "is_error", None) or getattr(result, "isError", None))


def structured(result):
    return getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)


def images(result):
    """[(mime type, base64 text)] of the images in a tool result."""
    return [(getattr(b, "mime_type", None) or getattr(b, "mimeType", "image/png"), b.data)
            for b in result.content if b.type == "image"]


def schema(tool):
    return getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {"type": "object"}


def to_text(result, careful, say_error=True):
    """What this agent makes of a tool result, as one text."""
    text = "\n".join(block.text for block in result.content if block.type == "text")
    if not careful:
        return text[:LIMIT]
    if structured(result):
        text += "\n" + json.dumps(structured(result))
    if len(text) > 4000:
        text = text[:4000] + f"\n[cut: {len(text) - 4000} more characters]"
    return ("ERROR: " if say_error and failed(result) else "") + text


async def anthropic_loop(session, listed, url, careful):
    import anthropic
    client = anthropic.Anthropic(api_key="not-a-real-key", base_url=url, max_retries=0)
    tools = [{"name": t.name, "description": t.description or "", "input_schema": schema(t)} for t in listed]
    messages = [{"role": "user", "content": ASK}]
    while True:
        reply = client.messages.create(model="claude-opus-5-5", max_tokens=1000, tools=tools, messages=messages)
        calls = [block for block in reply.content if block.type == "tool_use"]
        if not calls:
            return
        messages.append({"role": "assistant", "content": reply.content})
        results = []
        for call in calls:
            result = await session.call_tool(call.name, call.input)
            block = {"type": "tool_result", "tool_use_id": call.id, "content": to_text(result, careful)}
            if careful and failed(result):
                block["is_error"] = True
            if careful and images(result):
                block["content"] = [{"type": "text", "text": block["content"]}] + [
                    {"type": "image", "source": {"type": "base64", "data": data, "media_type": kind}}
                    for kind, data in images(result)]
            results.append(block)
        messages.append({"role": "user", "content": results})


async def openai_chat_loop(session, listed, url, careful):
    import openai
    client = openai.OpenAI(api_key="not-a-real-key", base_url=url + "/v1", max_retries=0)
    tools = [{"type": "function", "function": {"name": t.name, "description": t.description or "",
                                               "parameters": schema(t)}} for t in listed]
    messages = [{"role": "user", "content": ASK}]
    while True:
        reply = client.chat.completions.create(model="gpt-test", tools=tools, messages=messages)
        message = reply.choices[0].message
        if not message.tool_calls:
            return
        messages.append(message.model_dump(exclude_none=True))
        for call in message.tool_calls:
            result = await session.call_tool(call.function.name, json.loads(call.function.arguments))
            text = to_text(result, careful)
            if careful and images(result):          # a tool message of this format can only hold text
                text += "\n[an image was returned by the tool and is not shown here]"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": text})


async def openai_responses_loop(session, listed, url, careful):
    import openai
    client = openai.OpenAI(api_key="not-a-real-key", base_url=url + "/v1", max_retries=0)
    tools = [{"type": "function", "name": t.name, "description": t.description or "", "parameters": schema(t)}
             for t in listed]
    items = [{"role": "user", "content": ASK}]
    while True:
        reply = client.responses.create(model="gpt-test", tools=tools, input=items)
        calls = [item for item in reply.output if item.type == "function_call"]
        if not calls:
            return
        for call in calls:
            items.append({"type": "function_call", "call_id": call.call_id, "name": call.name,
                          "arguments": call.arguments})
        for call in calls:
            result = await session.call_tool(call.name, json.loads(call.arguments))
            output = to_text(result, careful)
            if careful and images(result):
                output = [{"type": "input_text", "text": output}] + [
                    {"type": "input_image", "image_url": f"data:{kind};base64,{data}"} for kind, data in images(result)]
            items.append({"type": "function_call_output", "call_id": call.call_id, "output": output})


async def gemini_loop(session, listed, url, careful):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key="not-a-real-key", http_options=types.HttpOptions(base_url=url))
    config = types.GenerateContentConfig(
        tools=[types.Tool(function_declarations=[
            types.FunctionDeclaration(name=t.name, description=t.description or "", parameters_json_schema=schema(t))
            for t in listed])],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
    contents = [types.Content(role="user", parts=[types.Part(text=ASK)])]
    while True:
        reply = client.models.generate_content(model="gemini-test", contents=contents, config=config)
        calls = reply.function_calls or []
        if not calls:
            return
        contents.append(reply.candidates[0].content)
        parts = []
        for call in calls:
            result = await session.call_tool(call.name, dict(call.args or {}))
            if not careful:
                answer = types.FunctionResponse(name=call.name, response={"result": to_text(result, False)})
            else:
                said = {"text": to_text(result, True, say_error=False)}
                if structured(result):
                    said["data"] = structured(result)
                answer = types.FunctionResponse(
                    name=call.name, response={"error" if failed(result) else "output": said},
                    parts=[types.FunctionResponsePart(inline_data=types.FunctionResponseBlob(
                        mime_type=kind, data=base64.b64decode(data))) for kind, data in images(result)] or None)
            parts.append(types.Part(function_response=answer))
        contents.append(types.Content(role="user", parts=parts))


async def bedrock_loop(session, listed, url, careful):
    import boto3
    client = boto3.client("bedrock-runtime", region_name="us-east-1", endpoint_url=url,
                          aws_access_key_id="not-a-real-key", aws_secret_access_key="not-a-real-key")
    tools = {"tools": [{"toolSpec": {"name": t.name, "description": t.description or "-",
                                     "inputSchema": {"json": schema(t)}}} for t in listed]}
    messages = [{"role": "user", "content": [{"text": ASK}]}]
    while True:
        reply = client.converse(modelId="anthropic.claude-test", messages=messages, toolConfig=tools)
        message = reply["output"]["message"]
        calls = [block["toolUse"] for block in message["content"] if "toolUse" in block]
        if not calls:
            return
        messages.append(message)
        results = []
        for call in calls:
            result = await session.call_tool(call["name"], call["input"])
            if not careful:
                answer = {"toolUseId": call["toolUseId"], "content": [{"text": to_text(result, False)}]}
            else:
                text = "\n".join(block.text for block in result.content if block.type == "text")
                content = [{"text": text}]
                if structured(result):
                    content.append({"json": structured(result)})
                content += [{"image": {"format": kind.split("/")[-1], "source": {"bytes": base64.b64decode(data)}}}
                            for kind, data in images(result)]
                answer = {"toolUseId": call["toolUseId"], "content": content,
                          "status": "error" if failed(result) else "success"}
            results.append({"toolResult": answer})
        messages.append({"role": "user", "content": results})


LOOPS = {"anthropic": anthropic_loop, "openai": openai_chat_loop, "responses": openai_responses_loop,
         "gemini": gemini_loop, "bedrock": bedrock_loop}


async def main(style, api):
    _, url = fake_model.start()
    server = StdioServerParameters(command=sys.executable, args=[os.path.join(HERE, "shop_server.py")])
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = (await session.list_tools()).tools
            await LOOPS[api](session, listed, url, style == "careful")
    print("agent finished")


if __name__ == "__main__":
    asyncio.run(main(*(sys.argv[1:3] + ["careless", "anthropic"])[:2]))
