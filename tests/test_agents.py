import asyncio
import os
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from agents.analysis import Grounded
from mcp_tools.data import Chart, analyze_dataset, generate_chart
from mcp_tools.documents import extract_pdf_text, retrieve_document_context
from mcp_tools.files import ROOT
from mcp_tools.language import analyze_sentiment, extract_keywords
from services.runtime import execute
from workflows.graph import run
from workflows.state import Context


def test_rag():
    token = ROOT.set(Path("sample_data"))
    try:
        pages = extract_pdf_text("update.pdf")["pages"]
        hits = retrieve_document_context({"update": pages}, "budget", semantic=False)[
            "hits"
        ]
        assert hits[0]["page"] == 2 and "95,000" in hits[0]["text"]
    finally:
        ROOT.reset(token)


def test_invalid_citation(tmp_path):
    c = Context(
        tmp_path,
        files={"a.txt": "documents"},
        mode="documents",
        model=AsyncMock(),
        tool=AsyncMock(),
    )
    c.model.ask.return_value = Grounded(
        answer="invented [7]", supported=True, evidence_ids=[7]
    )
    c.tool.side_effect = [
        {"pages": ["budget"]},
        {
            "method": "TF-IDF",
            "chunks": 1,
            "hits": [dict(text="budget", source="a.txt", page=1, score=1)],
        },
    ]
    assert "couldn't verify" in asyncio.run(run("budget?", c))["answer"]


def test_profiles_and_plots():
    token = ROOT.set(Path("sample_data"))
    try:
        assert analyze_dataset("sales.xlsx")["rows"] == 8
        assert analyze_dataset("sales.csv")["missing"]["orders"] == 1
        for kind in Chart.__args__:
            assert generate_chart("sales.csv", kind).keys() & {"plot", "png"}
    finally:
        ROOT.reset(token)


def test_nlp():
    assert analyze_sentiment("I love this!")["compound"] > 0
    assert extract_keywords("solar wind || solar wind")[
        "cosine_similarity"
    ] == pytest.approx(1)


def test_media(tmp_path):
    Image.new("RGB", (36, 24)).save(tmp_path / "x.png")
    m = AsyncMock()
    m.ask.return_value = "description"
    c = Context(tmp_path, files={"x.png": "vision"}, mode="vision", model=m)
    assert "36 × 24" in asyncio.run(run("describe", c))["answer"]
    assert m.ask.call_args.kwargs["images"][0].startswith(b"\x89PNG")
    (tmp_path / "x.wav").write_bytes(b"RIFF")
    m.transcribe.return_value = "Call Alex"
    c = Context(tmp_path, files={"x.wav": "audio"}, mode="audio", model=m)
    assert asyncio.run(run("transcribe", c))["answer"] == "Call Alex"


@pytest.mark.skipif(
    not os.getenv("GOOGLE_API_KEY") or os.getenv("LIVE_GEMINI") != "1",
    reason="Requires explicit paid call opt-in",
)
def test_live_gemini():
    r = asyncio.run(
        execute(
            "Reply with hello.",
            [],
            approved=True,
            key=os.environ["GOOGLE_API_KEY"],
            model=os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite",
        )
    )
    assert r["status"] == "Completed" and "hello" in r["answer"].lower()


@pytest.mark.skipif(os.getenv("LIVE_EMBEDDINGS") != "1", reason="Downloads MiniLM")
def test_minilm_mcp():
    r = asyncio.run(
        execute(
            "revised budget?",
            [("update.pdf", Path("sample_data/update.pdf").read_bytes())],
            approved=True,
        )
    )
    assert (
        "95,000" in r["answer"]
        and "MCP tool • retrieve_document_context" in r["events"]
    )


def test_public_page_with_mock_network(monkeypatch):
    import requests

    from mcp_tools.web import extract_website_content

    monkeypatch.setattr(
        "socket.getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", ("93.184.216.34", 443))]
    )

    def fetch(self, url, **kw):
        assert url.startswith("https://93.184.216.34/") and not kw["allow_redirects"]
        assert self.headers["Host"] == "example.org"
        r = requests.Response()
        r.status_code = 200
        r.headers["Content-Type"] = "text/html"
        r._content_consumed = True
        r._content = (
            b"User-agent: *\nAllow: /"
            if url.endswith("robots.txt")
            else b"<nav>skip</nav><main>Example<script>bad</script></main>"
        )
        return r

    monkeypatch.setattr(requests.Session, "get", fetch)
    assert extract_website_content("https://example.org/page")["text"] == "Example"
