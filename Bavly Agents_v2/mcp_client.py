import asyncio
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient

from config import BASE_DIR


mcp_client = MultiServerMCPClient({

    "search": {
        "command": sys.executable,
        "args": [
            str(BASE_DIR / "MCP Server" / "search_mcp.py")
        ],
        "transport": "stdio"
    },

    "content": {
        "command": sys.executable,
        "args": [
            str(BASE_DIR / "MCP Server" / "content_mcp.py")
        ],
        "transport": "stdio"
    }

})


async def get_mcp_tools():

    tools = await asyncio.wait_for(mcp_client.get_tools(), timeout=30)

    return tools
    
