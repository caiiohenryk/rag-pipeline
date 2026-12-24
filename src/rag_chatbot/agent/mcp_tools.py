import asyncio
import os
import sys
import threading

from mcp import Client
from mcp.client.stdio import StdioServerParameters


def tool_result_text(result):
    parts = []
    for item in result.content:
        text = getattr(item, "text", None)
        if text:
            parts.append(text)
    if parts:
        return "\n".join(parts)
    if result.is_error:
        return "Erro: a ferramenta MCP falhou."
    return "A ferramenta MCP não devolveu texto."


def to_ollama_tools(listed):
    schemas = []
    for tool in listed.tools:
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema,
                },
            }
        )
    return schemas


class McpToolSession:
    def __init__(self):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._client = None
        self._started = threading.Event()
        self._stopped = threading.Event()
        self._stop_async = None
        self._error = None
        self.protocol_version = None
        self.tools = []

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _submit(self, coro):
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    async def _lifecycle(self):
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "rag_chatbot.mcp_server"],
            env=os.environ.copy(),
        )
        try:
            async with Client(params) as client:
                self._client = client
                self.protocol_version = client.protocol_version
                listed = await client.list_tools()
                self.tools = to_ollama_tools(listed)
                self._stop_async = asyncio.Event()
                self._started.set()
                await self._stop_async.wait()
        except Exception as error:
            self._error = error
            self._started.set()
        finally:
            self._client = None
            self._stopped.set()

    def start(self):
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self._lifecycle(), self._loop)
        self._started.wait()
        if self._error is not None:
            self.close()
            raise self._error

    def call(self, name, arguments):
        if self._client is None:
            raise RuntimeError("A sessão MCP não está aberta.")
        result = self._submit(self._client.call_tool(name, arguments or {}))
        return tool_result_text(result)

    def close(self):
        if self._stop_async is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._stop_async.set)
            self._stopped.wait(timeout=10)
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread.is_alive():
            self._thread.join(timeout=5)
