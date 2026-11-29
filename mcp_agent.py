"""
mcp_agent.py — your agent as an MCP CLIENT: tools come from MCP servers.

    mcp_servers.json ──► launch / connect each server ──► list_tools()
                                                             │ convert MCP schema
                                                             ▼ → Gemini declaration
                         AsyncAgent(tools=..., functions=...)   (your Stage 1-2 loop!)
                                                             │ model calls a tool
                                                             ▼
                                                   client.call_tool() → server

The agent loop doesn't change AT ALL. MCP tools are just more entries in the
same `tools` + `functions` you introduced in Stage 6. Add a server to
mcp_servers.json → the agent gains its tools, no code needed.

Lessons:
  1. NAMESPACING. Two servers may both have a "search" tool. We name tools
     "<server>__<tool>" so they can never collide.
  2. TRUST. An MCP server is code you run (stdio) or a service you call (HTTP).
     Its tool DESCRIPTIONS go straight into your model's context, so a malicious
     server can inject instructions ("tool poisoning"). Only connect servers
     you trust, like you'd only install packages you trust.
  3. APPROVAL FROM ANNOTATIONS. Tools that are NOT marked read-only need a
     human "yes" (safe default: unknown = ask). Since annotations come from the
     server, they're hints, not guarantees — for an untrusted server, ask always.
  4. SECRETS STAY HOME. A stdio server gets a minimal environment by default,
     not your shell's variables. Each server loads its own credentials.
"""

import asyncio
import json
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import Client, StdioServerParameters

from agent import MODEL
from async_agent import ASYNC_SYSTEM_PROMPT, AsyncAgent
from observability import start_trace

ROOT = Path(__file__).parent
CONFIG_FILE = ROOT / "mcp_servers.json"
MCP_CALL_TIMEOUT_SECONDS = 60

MCP_SYSTEM_PROMPT = ASYNC_SYSTEM_PROMPT + """
- Your tools come from MCP servers; their names look like server__tool.
- For questions about the user's documents, search them first and cite file and page."""


class MCPToolbox:
    """Connects to every server in the config and turns their tools into
    (declarations, functions) for an AsyncAgent."""

    def __init__(self):
        self.stack = AsyncExitStack()
        self.declarations: list[dict] = []
        self.functions: dict = {}
        self.read_only: dict[str, bool] = {}

    async def connect(self, config: dict):
        for server_name, spec in config["servers"].items():
            if "url" in spec:
                target = spec["url"]  # remote server over Streamable HTTP
            else:
                command = spec["command"]
                if command.startswith("."):
                    command = str(ROOT / command)  # relative to the project
                target = StdioServerParameters(command=command, args=spec.get("args", []),
                                               cwd=str(ROOT), env=spec.get("env"))
            client = await self.stack.enter_async_context(
                Client(target, read_timeout_seconds=MCP_CALL_TIMEOUT_SECONDS))
            tools = (await client.list_tools()).tools
            for tool in tools:
                self._add(server_name, client, tool)
            info = client.server_info
            print(f"🔌 {server_name}: {info.name if info else '?'} — {len(tools)} tools")

    def _add(self, server_name: str, client: Client, tool):
        full_name = f"{server_name}__{tool.name}"[:64]  # Gemini limit: 64 chars
        self.declarations.append({
            "name": full_name,
            "description": (tool.description or "")[:1000],
            "parameters_json_schema": tool.input_schema or {"type": "object", "properties": {}},
        })
        ann = tool.annotations
        self.read_only[full_name] = bool(ann and ann.read_only_hint)

        async def call(**arguments) -> str:
            result = await client.call_tool(tool.name, arguments)
            text = "\n".join(getattr(c, "text", "") or f"[{c.type} content]" for c in result.content)
            if not text and result.structured_content is not None:
                text = json.dumps(result.structured_content, ensure_ascii=False)
            return ("Error: " + text) if result.is_error else text

        self.functions[full_name] = call

    async def close(self):
        await self.stack.aclose()


async def ask_if_not_read_only(toolbox: MCPToolbox, name: str, args: dict) -> bool:
    if toolbox.read_only.get(name, False):
        return True
    print(f"\n  ✋ {name} is not marked read-only. Arguments: {json.dumps(args, ensure_ascii=False)}")
    reply = await asyncio.to_thread(input, "     Allow? [y/N] ")
    return reply.strip().lower() in {"y", "yes"}


async def main():
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    toolbox = MCPToolbox()
    try:
        await toolbox.connect(config)
        agent = AsyncAgent(system_prompt=MCP_SYSTEM_PROMPT, tools=toolbox.declarations,
                           functions=toolbox.functions, name="mcp-agent",
                           tool_timeout=MCP_CALL_TIMEOUT_SECONDS)
        agent.approve = lambda name, args: ask_if_not_read_only(toolbox, name, args)
        ro = sum(toolbox.read_only.values())
        print(f"🤖 MCP agent ready (model: {MODEL}): {len(toolbox.declarations)} tools "
              f"({ro} read-only, {len(toolbox.declarations) - ro} need approval). "
              "'tools' = list, 'exit' = quit\n")
        while True:
            try:
                # lstrip: PowerShell pipes may start with an invisible BOM character
                user = (await asyncio.to_thread(input, "You: ")).lstrip("﻿").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user:
                continue
            if user.lower() in {"exit", "quit"}:
                break
            if user.lower() == "tools":
                for d in toolbox.declarations:
                    print(f"  {'📖' if toolbox.read_only[d['name']] else '✋'} {d['name']}")
                print()
                continue
            with start_trace(user) as trace:
                try:
                    print(f"Agent: {await agent.run(user)}")
                except Exception as e:
                    print(f"⚠️  Error: {type(e).__name__}: {e}")
                trace.finish("done")
                trace.save()  # same data/traces/ files as Stage 7
                print(f"📊 {trace.one_line()}\n")
    finally:
        await toolbox.close()  # stops the server processes


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
