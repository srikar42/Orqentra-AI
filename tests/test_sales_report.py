import asyncio
import base64
import json

import numpy as np
from pathlib import Path

from agents.analysis import Analysis, Findings
from services.runtime import execute


def test_sales_rendering(monkeypatch):
    async def ask(self, instruction, user, schema=None):
        if schema is Analysis:
            return Analysis(metric="", operation="sum", group="", charts=[])
        assert schema is Findings
        evidence = json.loads(user)["evidence"]
        assert "preview" not in evidence
        assert "all 8 loaded rows" in evidence["scope"]
        assert evidence["revenue_summary"]["correlation"] == 0.993
        assert evidence["revenue_summary"]["pairs"] == 7
        assert "[redacted]" not in user
        return Findings(
            executive_summary="Revenue rose from $21,000 to $34,100.",
            findings=[
                "South | ###########",
                "West | ####",
                "Monthly revenue increased.",
            ],
            limitations=["One order count is missing."],
            recommendations=["Verify the April record."],
        )

    monkeypatch.setattr("services.model.Model.ask", ask)
    turn = asyncio.run(
        execute(
            "Analyze this dataset, create bar and line charts and generate a business report.",
            [("sales.csv", Path("sample_data/sales.csv").read_bytes())],
            approved=True,
            local=True,
            key="mockkey",
        )
    )
    assert turn["status"] == "Completed", turn["warnings"]
    bar, line = turn["charts"]

    def values(trace):
        y = trace.y
        if isinstance(y, dict):
            return np.frombuffer(
                base64.b64decode(y["bdata"]), dtype=y["dtype"]
            ).tolist()
        return list(y)

    assert values(bar.data[0]) == [66900, 41700]
    assert values(line.data[0]) == [21000, 24300, 29200, 34100]
    assert bar.data[0].type == "bar"
    assert list(bar.data[0].x) == ["South", "West"]
    assert list(line.data[0].x) == ["Jan", "Feb", "Mar", "Apr"]
    assert "lines" in line.data[0].mode
    for text in (turn["answer"], turn["downloads"]["analysis.md"].decode()):
        assert r"\$21,000 to \$34,100" in text
        assert "#######" not in text
        assert "108,600" in text and "66,900" in text and "41,700" in text
        assert "0.993 across 7 complete rows" in text
        assert text.count("Monthly revenue increased.") == 1
    assert len([k for k in turn["downloads"] if k.endswith(".html")]) == 2
