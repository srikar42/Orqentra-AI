import asyncio
import shutil

import pytest

from mcp_tools.client import connect
from services.model import Notice
from workflows.graph import run
from workflows.state import Context


@pytest.mark.parametrize("local", [False, True])
def test_tools(tmp_path, local):
    shutil.copy("sample_data/sales.csv", tmp_path)
    c = Context(tmp_path, files={"sales.csv": "data"})

    async def check():
        async with connect(c, local) as call:
            if not local:
                assert "MCP discovered 10 tools" in c.events
            assert (await call("detect_missing_values", name="sales.csv"))[
                "orders"
            ] == 1
            assert (
                await call(
                    "calculate_statistics", name="sales.csv", column="orders", op="sum"
                )
            )["value"]["orders"] == 772
            result = await run("Analyze trends and visualize in a report", c)
            assert result["done"] == ["data", "report"]
            assert len(c.charts) == 2 and "analysis.md" in c.downloads
            with pytest.raises(Notice):
                await call("exec")
            with pytest.raises(Notice):
                await call("analyze_dataset", name="../sales.csv")

    asyncio.run(check())


@pytest.mark.parametrize("transport", ["memory", "stdio"])
def test_sales_timeout_recovery(tmp_path, monkeypatch, transport):
    """Force a deadline on the MCP connection, then finish the sales demo."""
    import mcp_tools.client as client
    from services.runtime import execute

    monkeypatch.setenv("ORQENTRA_MCP_TRANSPORT", transport)
    monkeypatch.setattr(client, "MCP_ANALYTICS_TIMEOUT", 0.00001)
    raw = open("sample_data/sales.csv", "rb").read()
    turn = asyncio.run(
        execute(
            "Analyze this dataset, create bar and line charts and generate a business report.",
            [("sales.csv", raw)],
            approved=True,
        )
    )
    assert turn["status"] == "Completed", turn["warnings"]
    assert "MCP tool • analyze_dataset" in turn["events"]
    assert "Local tool • analyze_dataset" in turn["events"]
    assert "Local tool • generate_report" in turn["events"]
    assert turn["events"].count("Local tool • generate_chart") == 2
    assert len(turn["charts"]) == 2
    assert "analysis.md" in turn["downloads"]
    assert "34100" in turn["answer"]
    assert "MCP completed • analyze_dataset" not in turn["events"]
    assert "MCP session closed" in turn["events"]


def test_nonanalytics_timeout_no_replay(tmp_path, monkeypatch):
    from mcp import ClientSession

    async def timeout(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(ClientSession, "call_tool", timeout)
    c = Context(tmp_path)

    async def check():
        async with connect(c) as call:
            with pytest.raises(Notice, match="timed out"):
                await call("extract_website_content", url="https://example.org")
        assert not any(e.startswith("Local tool") for e in c.events)

    asyncio.run(check())


@pytest.mark.parametrize("transport", ["memory", "stdio"])
def test_sales_mcp_end_to_end(transport, monkeypatch):
    from pathlib import Path
    from services.runtime import execute

    monkeypatch.setenv("ORQENTRA_MCP_TRANSPORT", transport)
    turn = asyncio.run(
        execute(
            "Analyze this dataset, identify missing values, detect outliers, calculate descriptive statistics, generate a bar chart and line chart, and create a professional business report with recommendations.",
            [("sales.csv", Path("sample_data/sales.csv").read_bytes())],
            approved=True,
        )
    )
    events = turn["events"]
    assert turn["status"] == "Completed", turn["warnings"]
    assert not turn["warnings"], turn["warnings"]
    assert f"MCP transport • {transport}" in events
    assert "MCP completed • analyze_dataset" in events
    assert events.count("MCP completed • generate_chart") == 2
    assert "MCP completed • generate_report" in events
    assert "MCP session closed" in events
    assert not any(e.startswith("Local tool") for e in events)
    assert len(turn["charts"]) == 2 and "108,600" in turn["answer"]
    assert "analysis.md" in turn["downloads"]


def test_concurrent_memory_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("ORQENTRA_MCP_TRANSPORT", "memory")

    async def query(n):
        root = tmp_path / str(n)
        root.mkdir()
        (root / "sales.csv").write_text(f"revenue\n{n}\n")
        c = Context(root)
        async with connect(c) as call:
            response = await call(
                "calculate_statistics", name="sales.csv", column="revenue", op="sum"
            )
            assert response["value"]["revenue"] == n
            assert "MCP completed • calculate_statistics" in c.events
        assert "MCP session closed" in c.events

    async def both():
        await asyncio.gather(query(15), query(28))

    asyncio.run(both())
