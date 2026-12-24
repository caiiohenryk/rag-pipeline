import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from mcp.server import MCPServer
from mcp.server.mcpserver import Context

from rag_chatbot.agent.tools import TOOL_SCHEMAS, execute_tool
from rag_chatbot.db import connect, ensure_schema
from rag_chatbot.graph.db import connect_graph
from rag_chatbot.ingestion.embed import load_model


@dataclass
class AppContext:
    conn: object
    driver: object
    embed_model: object


BAD_DESCRIPTIONS = {
    "busca_hibrida": "Faz uma coisa.",
    "consulta_grafo": "Faz outra coisa.",
}


def tool_description(name):
    worsen = os.environ.get("MCP_WORSEN_TOOL", "").strip()
    if worsen == name:
        return BAD_DESCRIPTIONS[name]
    for item in TOOL_SCHEMAS:
        function = item["function"]
        if function["name"] == name:
            return function["description"]
    raise KeyError(name)


def tool_context(ctx: Context[AppContext]):
    lifespan = ctx.request_context.lifespan_context
    return {
        "conn": lifespan.conn,
        "driver": lifespan.driver,
        "embed_model": lifespan.embed_model,
    }


@asynccontextmanager
async def app_lifespan(_server: MCPServer) -> AsyncIterator[AppContext]:
    conn = connect()
    ensure_schema(conn)
    driver = connect_graph()
    embed_model = load_model()
    try:
        yield AppContext(conn=conn, driver=driver, embed_model=embed_model)
    finally:
        driver.close()
        conn.close()


mcp = MCPServer("biblioteca-aurora", lifespan=app_lifespan)


@mcp.tool(name="busca_hibrida", description=tool_description("busca_hibrida"))
def busca_hibrida(consulta: str, ctx: Context[AppContext]) -> str:
    """Busca trechos nos documentos da biblioteca."""
    return execute_tool("busca_hibrida", {"consulta": consulta}, tool_context(ctx))


@mcp.tool(name="consulta_grafo", description=tool_description("consulta_grafo"))
def consulta_grafo(consulta: str, ctx: Context[AppContext]) -> str:
    """Consulta o grafo de pessoas, locais, serviços e códigos."""
    return execute_tool("consulta_grafo", {"consulta": consulta}, tool_context(ctx))


def main():
    mcp.run()


if __name__ == "__main__":
    main()
