"""Run with python -m mcp_tools.server. No HTTP listener."""

import asyncio
from functools import wraps
from pathlib import Path

from mcp_tools.files import ROOT
from mcp_tools.data import (
    analyze_dataset,
    calculate_statistics,
    detect_missing_values,
    generate_chart,
)
from mcp_tools.documents import extract_pdf_text, retrieve_document_context
from mcp_tools.language import analyze_sentiment, extract_keywords, generate_report
from mcp_tools.web import extract_website_content

TOOLS = {
    f.__name__: f
    for f in (
        calculate_statistics,
        analyze_dataset,
        detect_missing_values,
        generate_chart,
        extract_pdf_text,
        retrieve_document_context,
        extract_website_content,
        analyze_sentiment,
        extract_keywords,
        generate_report,
    )
}


def threaded_tool(fn, root: Path):
    """Keep blocking work off the MCP event loop and bind this turn's directory."""

    @wraps(fn)
    async def invoke(*args, **kwargs):
        token = ROOT.set(root)
        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        finally:
            ROOT.reset(token)

    return invoke


def make_server(root: Path | None = None):
    """Use the same schemas for in-memory and subprocess transports."""
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("Orqentra", log_level="WARNING")
    for fn in TOOLS.values():
        handler = threaded_tool(fn, root) if root is not None else fn
        server.add_tool(handler, structured_output=True)
    return server


if __name__ == "__main__":
    make_server().run(transport="stdio")
