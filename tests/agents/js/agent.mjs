// A hand-written agent loop in JavaScript, with the official SDKs, to try `canitknow proxy`.
//
//   node agent.mjs anthropic      (or: openai, gemini)
//
// It keeps the text of each tool result and cuts it at 500 characters, as many agents do.
// Two things make it visible to canitknow, and neither changes what the agent does:
//   - the MCP server is started through `canitknow wrap --`;
//   - the model URL points at `canitknow proxy`.
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

const api = process.argv[2] || "anthropic";
const proxy = process.env.CANITKNOW_PROXY || "http://127.0.0.1:4141";
const [command, ...args] = JSON.parse(process.env.MCP_COMMAND ||
  '["canitknow", "wrap", "--", "python", "../shop_server.py"]');
const ASK = "Check on the shop.";
const toText = (result) => result.content.filter((b) => b.type === "text").map((b) => b.text).join("\n").slice(0, 500);

const mcp = new Client({ name: "js-agent", version: "1.0.0" });
await mcp.connect(new StdioClientTransport({ command, args }));
const { tools } = await mcp.listTools();
const call = (name, input) => mcp.callTool({ name, arguments: input });

if (api === "anthropic") {
  const { default: Anthropic } = await import("@anthropic-ai/sdk");
  const client = new Anthropic({ apiKey: "not-a-real-key", baseURL: proxy + "/anthropic", maxRetries: 0 });
  const messages = [{ role: "user", content: ASK }];
  for (;;) {
    const reply = await client.messages.create({
      model: "claude-opus-5-5", max_tokens: 1000, messages,
      tools: tools.map((t) => ({ name: t.name, description: t.description || "", input_schema: t.inputSchema })),
    });
    const calls = reply.content.filter((b) => b.type === "tool_use");
    if (!calls.length) break;
    messages.push({ role: "assistant", content: reply.content });
    const results = [];
    for (const c of calls) {
      results.push({ type: "tool_result", tool_use_id: c.id, content: toText(await call(c.name, c.input)) });
    }
    messages.push({ role: "user", content: results });
  }
} else if (api === "openai") {
  const { default: OpenAI } = await import("openai");
  const client = new OpenAI({ apiKey: "not-a-real-key", baseURL: proxy + "/openai/v1", maxRetries: 0 });
  const messages = [{ role: "user", content: ASK }];
  for (;;) {
    const reply = await client.chat.completions.create({
      model: "gpt-test", messages,
      tools: tools.map((t) => ({ type: "function", function: { name: t.name, description: t.description || "", parameters: t.inputSchema } })),
    });
    const message = reply.choices[0].message;
    if (!message.tool_calls?.length) break;
    messages.push(message);
    for (const c of message.tool_calls) {
      const result = await call(c.function.name, JSON.parse(c.function.arguments));
      messages.push({ role: "tool", tool_call_id: c.id, content: toText(result) });
    }
  }
} else {
  const { GoogleGenAI } = await import("@google/genai");
  const client = new GoogleGenAI({ apiKey: "not-a-real-key", httpOptions: { baseUrl: proxy + "/gemini" } });
  const contents = [{ role: "user", parts: [{ text: ASK }] }];
  const config = { tools: [{ functionDeclarations: tools.map((t) => ({ name: t.name, description: t.description || "", parametersJsonSchema: t.inputSchema })) }] };
  for (;;) {
    const reply = await client.models.generateContent({ model: "gemini-test", contents, config });
    const calls = reply.functionCalls || [];
    if (!calls.length) break;
    contents.push(reply.candidates[0].content);
    const parts = [];
    for (const c of calls) {
      parts.push({ functionResponse: { name: c.name, response: { result: toText(await call(c.name, c.args || {})) } } });
    }
    contents.push({ role: "user", parts });
  }
}
await mcp.close();
console.log("agent finished");
