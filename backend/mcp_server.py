from mcp.server.fastmcp import FastMCP

from utils.retriever import search

mcp = FastMCP(
    "AI-DOC_ASSISTANT_MCP",
    json_response=True,
    host="127.0.0.1",
    port=8000,
)

@mcp.tool()
async def search_tool(q: str, k: int = 5):
    """Search relevant document chunks."""
    chunks = await search(q, k)
    return chunks

if __name__ == "__main__":
    mcp.run(transport="stdio")
