import os
import sys

import anyio
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from rag_chatbot.agent.mcp_tools import tool_result_text

DEFAULT_TOOL = "busca_hibrida"
DEFAULT_QUERY = "telefone da recepção"


async def run_client(tool_name, consulta):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "rag_chatbot.mcp_server"],
        env=os.environ.copy(),
    )
    async with Client(params) as client:
        print(f"Cliente avulso. MCP: {client.protocol_version}")
        listed = await client.list_tools()
        names = [tool.name for tool in listed.tools]
        print("Tools:", ", ".join(names))
        for tool in listed.tools:
            print(f"- {tool.name}: {tool.description}")
        if tool_name not in names:
            raise RuntimeError(f"O servidor não oferece a tool {tool_name}.")

        print(f"Chamada: {tool_name} consulta={consulta}")
        result = await client.call_tool(tool_name, {"consulta": consulta})
        print("Resultado:")
        print(tool_result_text(result))


def main():
    tool_name = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TOOL
    consulta = " ".join(sys.argv[2:]).strip() or DEFAULT_QUERY
    try:
        anyio.run(run_client, tool_name, consulta)
    except Exception as error:
        print(error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
