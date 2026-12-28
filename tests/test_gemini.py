"""Wire-level tests using synthetic API responses. No external calls."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from safety.checks import clean
from services.model import DEFAULT, Model, Notice
from services.runtime import execute


def event(text, finish="STOP"):
    return {
        "candidates": [
            {
                "content": {
                    "parts": [{"thought": True, "text": "hidden"}, {"text": text}]
                },
                "finishReason": finish,
            }
        ]
    }


def stub(monkeypatch, respond):
    def factory(key, model):
        return Model(key, model, transport=httpx.MockTransport(respond))

    monkeypatch.setattr("services.runtime.Model", factory)


def test_auto_and_stream(monkeypatch):
    calls = []

    def respond(request):
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.headers["x-goog-api-key"] == "fake_secret"
        assert "fake_secret" not in str(request.url)
        body = json.loads(request.content)
        calls.append(request.url.path)
        if len(calls) == 1:
            assert request.url.path.endswith(DEFAULT + ":generateContent")
            assert body["generationConfig"]["responseJsonSchema"]["title"] == "Plan"
            answer = json.dumps(dict(intent="greet", steps=["chat"], clarification=""))
            return httpx.Response(200, json=event(answer))
        assert request.url.path.endswith(":streamGenerateContent")
        assert request.url.params["alt"] == "sse"
        return httpx.Response(
            200,
            text="".join(
                "data: " + json.dumps(e) + "\n\n"
                for e in [event("Hi", None), event(" there")]
            ),
        )

    stub(monkeypatch, respond)
    parts = []
    r = asyncio.run(
        execute(
            "Hello",
            [],
            key="fake_secret",
            approved=True,
            stream=parts.append,
            local=True,
        )
    )
    assert parts == ["Hi", "Hi there"] and r["answer"] == "Hi there"
    assert len(calls) == 2


@pytest.mark.parametrize("code", [400, 401, 402, 403, 404, 413, 429, 500, 503])
def test_safe_errors(code, monkeypatch):
    monkeypatch.setattr("services.model.asyncio.sleep", AsyncMock())
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(code, text="sensitive error")

    async def check():
        m = Model("mock", transport=httpx.MockTransport(respond))
        async with m.client:
            with pytest.raises(Notice, match=str(code)) as e:
                await m.ask("answer", "hi")
            assert "sensitive" not in str(e.value)
            assert len(calls) == (3 if code in [429, 500, 503] else 1)

    asyncio.run(check())


def test_media():
    types = []

    def respond(request):
        body = json.loads(request.content)
        assert request.url.path.endswith(DEFAULT + ":generateContent")
        part = body["contents"][0]["parts"][1]["inlineData"]
        assert part["data"] == "YWJj"
        types.append(part["mimeType"])
        return httpx.Response(200, json=event("hello"))

    async def check():
        m = Model("mock", transport=httpx.MockTransport(respond))
        async with m.client:
            assert await m.ask("describe", "look", images=[b"abc"]) == "hello"
            for name in ("a.wav", "b.mp3", "c.m4a"):
                assert await m.transcribe(name, b"abc") == "hello"
        assert types == ["image/png", "audio/wav", "audio/mp3", "audio/m4a"]

    asyncio.run(check())


def test_compare_plans_and_nlp(monkeypatch):
    def respond(request):
        body = json.loads(request.content)
        if "responseJsonSchema" in body["generationConfig"]:
            assert body["generationConfig"]["responseJsonSchema"]["title"] == "Grounded"
            text = body["contents"][0]["parts"][0]["text"]
            assert all(
                term in text for term in ["12 March", "19 March", "90,000", "95,000"]
            )
            return httpx.Response(
                200,
                json=event(
                    json.dumps(
                        dict(
                            answer="Comparison [1] [2] [3]",
                            supported=True,
                            evidence_ids=[1, 2, 3],
                        )
                    )
                ),
            )
        return httpx.Response(200, json=event("Mixed feedback."))

    stub(monkeypatch, respond)
    uploads = [
        (n, Path("sample_data", n).read_bytes()) for n in ("pilot.txt", "update.pdf")
    ]
    r = asyncio.run(
        execute(
            "Compare the launch dates and budgets in both documents.",
            uploads,
            approved=True,
            key="dummy",
            local=True,
            rag={"semantic": False},
        )
    )
    assert len(r["sources"]) == 3 and "Agent • documents" in r["events"]
    n = asyncio.run(
        execute(
            "Analyze sentiment and keywords: The dashboard looks great but the export is frustrating.",
            [],
            approved=True,
            key="dummy",
            local=True,
        )
    )
    assert "-0.3182" in n["answer"] and "Mixed feedback." in n["answer"]


def test_secret():
    assert clean("AIza" + "x" * 35) == "[redacted]"
    with pytest.raises(Notice):
        Model("key", "../../invalid")


@pytest.mark.parametrize("stage", ["planning", "commentary"])
def test_charts_survive_503(monkeypatch, stage):
    calls = []

    def respond(request):
        calls.append(request)
        if stage == "commentary" and len(calls) == 1:
            return httpx.Response(
                200,
                json=event(
                    json.dumps(dict(metric="", operation="sum", group="", charts=[]))
                ),
            )
        return httpx.Response(503)

    stub(monkeypatch, respond)
    monkeypatch.setattr("services.model.asyncio.sleep", AsyncMock())
    turn = asyncio.run(
        execute(
            "Create a pie chart showing regional revenue contribution, a scatter plot between revenue and orders, a histogram of revenue, a box plot for outlier detection and a correlation heatmap. Explain each visualization with business insights and recommendations.",
            [("sales.csv", Path("sample_data/sales.csv").read_bytes())],
            approved=True,
            local=True,
            key="mockkey",
        )
    )
    assert turn["status"] == "Completed", turn["warnings"]
    assert len(calls) == (3 if stage == "planning" else 4)
    assert any("503" in w for w in turn["warnings"])
    assert "61.6%" in turn["answer"] and "38.4%" in turn["answer"]
    assert turn["events"].count("Local tool • generate_chart") == 5
    assert len(turn["charts"]) == 4
    pie = next(fig.data[0] for fig in turn["charts"] if fig.data[0].type == "pie")
    assert list(pie.labels) == ["South", "West"]
    assert any(
        k.endswith("heatmap.png") and v.startswith(b"\x89PNG")
        for k, v in turn["downloads"].items()
    )
