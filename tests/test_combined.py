"""Exercise real MCP, chart and retrieval tools with offline model responses."""

import asyncio
from pathlib import Path
import json

import pytest

from agents.analysis import Analysis, Findings, Grounded
from agents.supervisor import Plan
from services.model import failure
from services.runtime import execute


QUESTION = (
    "Analyze the sales dataset and identify revenue trends, missing values and business insights. "
    "Generate bar and line charts. Compare both uploaded documents and identify changes in "
    "launch dates, budgets and responsibilities. Finally, combine all findings into a "
    "professional executive report with recommendations and source citations."
)


@pytest.mark.parametrize(
    "outage", ["none", "documents", "coding", "unsupported", "bad_ids", "one_source"]
)
def test_combined(monkeypatch, outage):
    monkeypatch.setenv("ORQENTRA_MCP_TRANSPORT", "memory")
    asked = []

    async def ask(self, instruction, user, schema=None, **kwargs):
        asked.append(schema)
        if schema is Plan and outage == "coding":
            return Plan(
                intent="Include code",
                steps=["data", "documents", "coding", "report"],
                clarification="",
            )
        if schema is Analysis:
            return Analysis(
                metric="revenue", operation="sum", group="region", charts=[]
            )
        if schema is Findings:
            return Findings(
                executive_summary="Revenue increased.",
                findings=["One order count is missing."],
                recommendations=["Check the source."],
                limitations=["Four months."],
            )
        if schema is Grounded:
            assert "108,600" not in user and "sales dataset" not in user
            assert "responsibilities" in user
            if outage == "documents":
                raise failure(503)
            passages = json.loads(user)["evidence"]
            before = next(i for i, p in passages.items() if "90,000" in p["text"])
            after = next(i for i, p in passages.items() if "95,000" in p["text"])
            if outage in ("unsupported", "bad_ids", "one_source"):
                n = 99 if outage == "bad_ids" else int(before)
                return Grounded(
                    answer=f"Unreliable claim [{n}]",
                    evidence_ids=[n],
                    supported=outage != "unsupported",
                )
            return Grounded(
                answer=f"Budget increased from INR 90,000 [{before}] to INR 95,000 [{after}].",
                evidence_ids=[int(before), int(after)],
                supported=True,
            )
        if outage == "coding" and schema is None:
            raise failure(503)
        raise AssertionError("Unexpected generation")

    monkeypatch.setattr("services.model.Model.ask", ask)
    q = QUESTION + (" Include Python code." if outage == "coding" else "")
    uploads = [
        (n, Path("sample_data", n).read_bytes())
        for n in ("sales.csv", "pilot.txt", "update.pdf")
    ]
    t = asyncio.run(
        execute(q, uploads, approved=True, key="test_key", rag={"semantic": False})
    )
    assert t["status"] == ("Completed" if outage == "none" else "Partial"), t[
        "warnings"
    ]
    assert "MCP completed • generate_report" in t["events"]
    assert "MCP session closed" in t["events"]
    assert len(t["charts"]) == 2
    report = t["downloads"]["analysis.md"].decode()
    assert all(x in report for x in ("108,600", "pilot.txt", "update.pdf", "95,000"))
    if outage != "coding":
        assert "Plan • data → documents → report" in t["events"]
        assert asked == [Analysis, Findings, Grounded]
    if outage != "none":
        assert "Partial report" in report
        if outage in ("documents", "coding"):
            assert any("503" in w for w in t["warnings"])
    if outage in ("unsupported", "bad_ids", "one_source", "documents"):
        assert "Unreliable claim" not in report
        assert all(
            term in report
            for term in (
                "12 March",
                "19 March",
                "90,000",
                "95,000",
                "Priya",
                "Ravi",
                "update.pdf · page 1",
                "update.pdf · page 2",
            )
        )
        assert "Retrieved excerpts" in t["answer"]
    if outage == "documents":
        assert "Retrieved excerpts" in report
