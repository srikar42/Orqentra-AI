import asyncio
from pathlib import Path
from unittest.mock import AsyncMock
import pytest
from agents.analysis import WebBrief, WebPoint
from agents.supervisor import Plan, plan
from workflows.graph import run
from workflows.state import Context


@pytest.mark.parametrize("valid", [True, False])
def test_summary(valid):
    url = "https://www.python.org/"
    question = f"Summarize [{url}]({url}) and explain its main offerings with source citations."
    text = "Download Python and read documentation. Contact support@example.com"
    c = Context(Path("."), model=AsyncMock(), tool=AsyncMock())
    c.tool.side_effect = [
        {"text": text},
        {"method": "fixture", "chunks": 1, "hits": []},
    ]
    c.model.ask.return_value = WebBrief(
        points=[
            WebPoint(
                statement="Python offers downloads and documentation.",
                quote="Download Python and read documentation."
                if valid
                else "No such text is present.",
            )
        ]
    )
    result = asyncio.run(run(question, c))
    assert result["done"] == ["web"]
    c.tool.assert_any_await("extract_website_content", url=url)
    assert c.model.ask.await_count == 1
    assert "support@example.com" not in str(c.model.ask.await_args)
    assert "support@example.com" not in result["answer"]
    assert f"[1] <{url}>" in result["answer"]
    assert ("Website summary" if valid else "Retrieved excerpts") in result["answer"]
    assert ("Python offers" in result["answer"]) == valid


@pytest.mark.parametrize("kind", ["documents", "vision"])
def test_no_automatic_report(kind):
    c = Context(Path("."), files={"sample": kind}, model=AsyncMock())
    c.model.ask.return_value = Plan(
        intent="inspect", steps=[kind, "report"], clarification=""
    )
    assert asyncio.run(plan({"question": "Give me the main points."}, c))["steps"] == [
        kind
    ]


def test_multi_site_table():
    from agents.analysis import ComparisonRow, SiteFact, WebComparison

    a, b = "https://www.python.org/", "https://www.r-project.org/"
    question = f"Compare [{a}]({a}) and [{b}]({b}) in a table covering purpose, features and applications."
    c = Context(Path("."), model=AsyncMock(), tool=AsyncMock())
    one = "Python offers a standard library and online guides."
    two = "R supports statistical computing and graphics."
    c.tool.side_effect = [
        {"text": one},
        {"text": two},
        {
            "method": "fixture",
            "chunks": 3,
            "hits": [
                dict(source=url, page=1, text=text)
                for url, text in [(b, two), (a, one), (a, one)]
            ],
        },
    ]
    c.model.ask.return_value = WebComparison(
        rows=[
            ComparisonRow(
                aspect="Features",
                facts=[
                    SiteFact(
                        source_id=1,
                        quote="a standard library and online guides",
                    ),
                    SiteFact(
                        source_id=2,
                        quote="statistical computing and graphics",
                    ),
                ],
            ),
            ComparisonRow(
                aspect="Applications",
                facts=[SiteFact(source_id=2, quote="a standard library")],
            ),
        ]
    )
    result = asyncio.run(run(question, c))
    text = result["answer"]
    assert result["done"] == ["web"]
    assert text.count(a) == text.count(b) == 1
    assert "| python.org [1] | r-project.org [2] |" in text
    assert (
        r"| Features | a standard library and online guides | statistical computing and graphics |"
        in text
    )
    assert "Wrong site" not in text and "Not verified" in text and "[4]" not in text
    assert len([line for line in text.splitlines() if line.startswith("|")]) == 4
    assert len(c.sources) == 2


def test_own_product_and_alternative_quote():
    from agents.analysis import ComparisonRow, SiteFact, WebComparison, compare_web

    links = ["https://pandas.pydata.org/", "https://numpy.org/"]
    c = Context(Path("."), model=AsyncMock())
    hits = [
        dict(source=links[0], text="Data analysis and manipulation"),
        dict(
            source=links[1],
            text="Extract, Transform, Load: Pandas. Fast array-based operations.",
        ),
    ]
    c.model.ask.return_value = WebComparison(
        rows=[
            ComparisonRow(
                aspect="Applications",
                facts=[
                    SiteFact(source_id=2, quote="Extract, Transform, Load: Pandas"),
                    SiteFact(source_id=2, quote="fast array based operations"),
                    SiteFact(source_id=1, quote="Data analysis and manipulation"),
                ],
            )
        ]
    )
    answer = asyncio.run(
        compare_web({"question": "Compare", "outputs": []}, c, hits, links)
    )
    assert (
        "| Applications | Data analysis and manipulation | Fast array-based operations |"
        in answer
    )
    assert "Transform" not in answer
    assert len(c.sources) == 2


def test_typography_and_table_escaping():
    from agents.analysis import source_span, table_cell

    assert (
        source_span("enterprise ai solutions", "Enterprise AI – solutions.")
        == "Enterprise AI – solutions"
    )
    assert not source_span(
        "revenue increased this year", "Revenue never increased this year"
    )
    assert (
        table_cell("- Library\n- Guides | tutorials")
        == r"Library · Guides \| tutorials"
    )


def test_informal_summary_route():
    from agents.supervisor import web_overview

    url = "https://www.geeksforgeeks.org/"
    q = f"[{url}]({url}) give me about this link"
    assert web_overview(q)
    c = Context(Path("."), model=AsyncMock())
    assert asyncio.run(plan({"question": q}, c))["steps"] == ["web"]
    assert not web_overview(
        "Using only https://www.python.org/ explain annual revenue and number of employees."
    )


def test_report_references():
    from agents.analysis import citation_ids, web_refs

    a, b = "https://example.org/", "https://example.com/"
    hits = [dict(source=url, text=str(i)) for i, url in enumerate([a, a, a, b])]
    c = Context(Path("."))
    text = "First [1, 3]. Second [3, 4]. Third [1][3]."
    ids = citation_ids(text)
    assert ids == {1, 3, 4}
    body = web_refs(text, ids, hits, c)
    assert body.startswith("First [1]. Second [1, 2]. Third [1].")
    assert len(c.sources) == 3 and body.count(a) == body.count(b) == 1


def test_redirect_no_follow(monkeypatch):
    import requests
    from mcp_tools.web import extract_website_content

    calls = []

    def get(self, url, **kwargs):
        calls.append(url)
        assert not kwargs["allow_redirects"]
        r = requests.Response()
        r.status_code = 404 if url.endswith("robots.txt") else 302
        r.headers["Location"] = "https://other.example/"
        r._content_consumed = True
        r._content = b""
        return r

    monkeypatch.setattr(
        "mcp_tools.web.target",
        lambda url: ("example.org", "https://93.184.216.34", "/"),
    )
    monkeypatch.setattr(requests.Session, "get", get)
    assert extract_website_content("https://example.org/") == {"redirect": True}
    assert len(calls) == 2


def test_markdown_page(monkeypatch):
    import requests
    from mcp_tools.web import extract_website_content

    def get(self, url, **kwargs):
        r = requests.Response()
        r.status_code = 404 if url.endswith("robots.txt") else 200
        r.headers["Content-Type"] = "text/markdown; charset=utf-8"
        r._content_consumed = True
        r._content = b"# Developer resources"
        return r

    monkeypatch.setattr(
        "mcp_tools.web.target",
        lambda url: ("example.org", "https://93.184.216.34", "/"),
    )
    monkeypatch.setattr(requests.Session, "get", get)
    assert (
        extract_website_content("https://example.org/")["text"]
        == "# Developer resources"
    )
