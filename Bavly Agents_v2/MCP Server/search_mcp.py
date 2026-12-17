import os

from dotenv import load_dotenv
from tavily import TavilyClient
from mcp.server.fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("Internet Search Server")

tavily = TavilyClient(
    api_key=os.environ["TAVILY_API_KEY"]
)


@mcp.tool()
def search_web(query: str) -> dict:
    """Search the internet for relevant information."""

    response = tavily.search(
        query=query,
        max_results=5
    )

    return response


if __name__ == "__main__":
    mcp.run(transport="stdio")