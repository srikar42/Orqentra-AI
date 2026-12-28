"""Session isolation, approval boundary and resource ownership."""

import asyncio
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from langsmith import Client, tracing_context

from mcp_tools.client import connect
from mcp_tools.files import KINDS, ROOT, path, validate
from safety.checks import check, clean
from services.model import DEFAULT, Model, Notice
from workflows.graph import run
from workflows.state import Context


def stage(root: Path, uploads: list) -> dict:
    if len(uploads) > 4 or sum(len(b) for _, b in uploads) > 15000000:
        raise Notice("Upload at most four files totaling 15 MB.")
    token = ROOT.set(root)
    try:
        files = {}
        for n, b in uploads:
            if n.casefold() in [x.casefold() for x in files] or len(b) > 10000000:
                raise ValueError()
            path(n, KINDS.get(n.split(".")[-1].lower(), "invalid")).write_bytes(b)
            files[n] = validate(n)
        return files
    except Exception:
        raise Notice(
            "Invalid file. Check type, name, duplicate names, 10 MB size and image dimensions. Use UTF-8 text."
        ) from None
    finally:
        ROOT.reset(token)


async def execute(
    question: str,
    uploads: list,
    *,
    approved: bool,
    mode="auto",
    history="",
    key="",
    model=DEFAULT,
    rag=None,
    local=False,
    stream=None,
    trace_key="",
    project="Orqentra-AI",
):
    start = time.monotonic()
    with TemporaryDirectory(prefix="orqentra-") as directory:
        c = Context(
            Path(directory), history=history, mode=mode, stream=stream, rag=rag or {}
        )
        status = "Completed"
        result = {}
        try:
            question = check(question)
            if key and key.strip() and key.strip() in question:
                question = "[private input removed]"
                raise Notice("Remove your Gemini key from the question.")
            if not approved:
                raise Notice("Review the request and confirm processing first.")
            c.files = stage(c.root, uploads)
            if key:
                c.model = Model(key, model)
                c.events.append("Gemini • " + c.model.model)
                c.model.events = c.events
            tracing = (
                Client(api_key=trace_key, hide_inputs=True, hide_outputs=True)
                if trace_key
                else None
            )
            with tracing_context(
                enabled=bool(tracing), client=tracing, project_name=project
            ):
                async with connect(c, local):
                    try:
                        async with asyncio.timeout(240):
                            result = await run(question, c)
                    except Notice as exc:
                        c.warnings.append(str(exc))
                        status = "Stopped"
                    except TimeoutError:
                        c.warnings.append("Workflow timed out. Reduce the scope.")
                        status = "Stopped"
        except Notice as exc:
            c.warnings.append(str(exc))
            status = "Stopped"
        except Exception:
            if result.get("answer") and status == "Completed":
                # The graph already passed output checks before teardown failed.
                c.warnings.append(
                    "Tool session cleanup failed after processing. Restart the app if it recurs."
                )
            elif status == "Stopped":
                c.events.append("Tool cleanup interrupted after stopping")
            else:
                status = "Failed"
                c.warnings.append(
                    "Processing failed. Check the input or select local tools."
                )
        finally:
            if c.model:
                await c.model.client.aclose()
        return dict(
            question=clean(question),
            answer=result.get("answer", "Request stopped. See the warning below."),
            intent=clean(result.get("intent", "")),
            events=c.events,
            warnings=list(dict.fromkeys(c.warnings)),
            charts=c.charts if status == "Completed" else [],
            downloads=c.downloads if status == "Completed" else {},
            suggestions=c.suggestions if status == "Completed" else "",
            sources=c.sources if status == "Completed" else [],
            status="Partial" if c.partial and status == "Completed" else status,
            seconds=round(time.monotonic() - start, 2),
        )
