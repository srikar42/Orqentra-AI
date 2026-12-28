"""One MCP session per workflow. Retry only read-only analytics on timeout."""

import asyncio
import os
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from langsmith import traceable
from pydantic import BaseModel, validate_call

from mcp_tools.files import ROOT
from mcp_tools.server import TOOLS, make_server
from services.model import Notice

# These operations read a staged file and return data. They never write, send
# network requests or bill a provider, so repeating once is safe.
ANALYTICS = frozenset(
    {
        "analyze_dataset",
        "calculate_statistics",
        "detect_missing_values",
        "generate_chart",
    }
)
MCP_ANALYTICS_TIMEOUT = 35
LOCAL_ANALYTICS_TIMEOUT = 90


async def local_call(root: Path, tool: str, args: dict, timeout: float) -> dict:
    """Keep each worker's files scoped to the current request."""
    token = ROOT.set(root)
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(validate_call(TOOLS[tool]), **args), timeout
        )
    finally:
        ROOT.reset(token)


class Payload(BaseModel):
    value: dict


@asynccontextmanager
async def connect(c, local: bool = False):
    session = None
    analytics_offline = False
    pending = []
    available = set(TOOLS)
    async with AsyncExitStack() as stack:
        if not local:
            try:
                from mcp import ClientSession, StdioServerParameters
                from mcp.client.stdio import stdio_client

                # Windows can avoid subprocess pipes without bypassing MCP.
                default = "memory" if sys.platform == "win32" else "stdio"
                transport = (
                    os.getenv(
                        "ORQENTRA_MCP_TRANSPORT",
                        os.getenv("OMNI_MCP_TRANSPORT", default),
                    )
                    .strip()
                    .lower()
                )
                if transport == "memory":
                    from mcp.shared.memory import (
                        create_connected_server_and_client_session,
                    )

                    client = await stack.enter_async_context(
                        create_connected_server_and_client_session(make_server(c.root))
                    )
                else:
                    transport = "stdio"
                    spec = StdioServerParameters(
                        command=sys.executable,
                        args=["-m", "mcp_tools.server"],
                        cwd=str(Path(__file__).resolve().parents[1]),
                        env=dict(
                            # Pass only network/cache configuration needed for MiniLM downloads.
                            **{
                                k: os.environ[k]
                                for k in (
                                    "HTTP_PROXY",
                                    "HTTPS_PROXY",
                                    "ALL_PROXY",
                                    "NO_PROXY",
                                    "SSL_CERT_FILE",
                                    "FASTEMBED_CACHE_PATH",
                                )
                                if k in os.environ
                            },
                            ORQENTRA_ROOT=str(c.root),
                            OMP_NUM_THREADS="1",
                            OPENBLAS_NUM_THREADS="1",
                            TOKENIZERS_PARALLELISM="false",
                        ),
                    )
                    err = stack.enter_context(open(os.devnull, "w"))
                    streams = await stack.enter_async_context(
                        stdio_client(spec, errlog=err)
                    )
                    client = await stack.enter_async_context(ClientSession(*streams))
                    await asyncio.wait_for(client.initialize(), 20)
                discovered = await asyncio.wait_for(client.list_tools(), 10)
                available &= {
                    t.name
                    for t in discovered.tools
                    if t.inputSchema.get("type") == "object"
                }
                if available != set(TOOLS):
                    raise RuntimeError()
                session = client
                c.events.append(f"MCP transport • {transport}")
                c.events.append(f"MCP discovered {len(available)} tools")
            except Exception:
                await stack.aclose()
                available = set(TOOLS)
                c.warnings.append("MCP unavailable. Using validated local tools.")

        @traceable(
            run_type="tool",
            process_inputs=lambda d: dict(name=d.get("name_")),
            process_outputs=lambda _: {},
        )
        async def invoke(name_: str, **args) -> dict:
            if name_ not in available:
                raise Notice("Unregistered tool blocked.")
            nonlocal analytics_offline
            analytics = name_ in ANALYTICS
            remote = session is not None and not (
                analytics_offline and (analytics or name_ == "generate_report")
            )
            limit = 95 if name_ == "retrieve_document_context" else 35
            if analytics:
                limit = MCP_ANALYTICS_TIMEOUT if remote else LOCAL_ANALYTICS_TIMEOUT
            try:
                if remote:
                    c.events.append(f"MCP tool • {name_}")
                    try:
                        request = asyncio.create_task(
                            session.call_tool(name_, arguments=args)
                        )
                        # Cancelling a stdio call immediately can strand its late
                        # reply after the SDK has closed the receive stream.
                        try:
                            result = await asyncio.wait_for(
                                asyncio.shield(request), limit
                            )
                        except (TimeoutError, asyncio.CancelledError):
                            pending.append(request)
                            raise
                    except TimeoutError:
                        if not analytics:
                            raise
                        analytics_offline = True
                        c.events.append(f"MCP timeout • {name_} • {limit}s")
                        c.warnings.append(
                            f"MCP timed out on {name_}. Switched to local analytics for this request."
                        )
                        c.events.append(f"Local tool • {name_}")
                        data = await local_call(
                            c.root, name_, args, LOCAL_ANALYTICS_TIMEOUT
                        )
                    else:
                        if result.isError:
                            raise ValueError()
                        data = result.structuredContent
                else:
                    c.events.append(f"Local tool • {name_}")
                    data = await local_call(c.root, name_, args, limit)
                if name_ == "extract_pdf_text":
                    c.events.append("Document processed")
                validated = Payload(value=data).value
                if remote and not (analytics and analytics_offline):
                    c.events.append(f"MCP completed • {name_}")
                return validated
            except TimeoutError:
                if analytics:
                    raise Notice(
                        f"Local {name_} timed out after {LOCAL_ANALYTICS_TIMEOUT}s. Check available memory and file format."
                    ) from None
                raise Notice(f"{name_} timed out after {limit}s.") from None
            except Exception:
                hints = {
                    "retrieve_document_context": "Try TF-IDF or smaller sources.",
                    "extract_website_content": "Use public HTTPS without redirects. Access may be restricted.",
                    "extract_pdf_text": "Use an unencrypted text PDF up to 80 pages or a UTF-8 TXT file.",
                    "analyze_dataset": "Use a valid CSV or XLSX up to 20,000 rows and 60 columns.",
                }
                raise Notice(
                    f"{name_} failed. "
                    + hints.get(name_, "Check file and field types.")
                ) from None

        c.tool = invoke
        try:
            yield invoke
        finally:
            if pending:
                # Discard late results before closing the session. Never replace
                # a local fallback result or retry a state-changing operation.
                _, unfinished = await asyncio.wait(pending, timeout=2)
                for task in unfinished:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                c.events.append(
                    "MCP timeout cleanup • request cancelled"
                    if unfinished
                    else "MCP timeout cleanup • late response discarded"
                )
    if session is not None:
        c.events.append("MCP session closed")
