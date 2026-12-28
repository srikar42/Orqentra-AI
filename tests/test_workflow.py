import asyncio
from unittest.mock import AsyncMock

from agents.supervisor import Plan
from workflows.graph import run
from workflows.state import Context


def test_supervisor_memory(tmp_path):
    model = AsyncMock()
    model.ask.side_effect = [
        Plan(intent="explain", steps=["coding", "coding"], clarification=""),
        "Use sorted().",
    ]
    result = asyncio.run(
        run("How?", Context(tmp_path, model=model, history="sort a list"))
    )
    assert result["done"] == ["coding"] and "sort a list" in model.ask.call_args.args[1]
