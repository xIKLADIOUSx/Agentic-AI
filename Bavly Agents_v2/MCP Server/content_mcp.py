import httpx

from io import BytesIO
from bs4 import BeautifulSoup
from pypdf import PdfReader
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("Content Research Server")


@mcp.tool()
def read_webpage(url: str) -> dict:
    """Read and extract text from a webpage."""

    response = httpx.get(
        url,
        timeout=30,
        follow_redirects=True
    )

    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    for element in soup(["script", "style", "nav", "footer"]):
        element.decompose()

    text = soup.get_text(separator=" ", strip=True)

    return {
        "url": url,
        "text": text[:15000]
    }


@mcp.tool()
def read_pdf(url: str) -> dict:
    """Download a PDF and extract its text."""

    response = httpx.get(
        url,
        timeout=30,
        follow_redirects=True
    )

    response.raise_for_status()

    reader = PdfReader(BytesIO(response.content))

    text = "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    )

    return {
        "url": url,
        "text": text[:15000]
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")