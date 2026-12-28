from streamlit.testing.v1 import AppTest


def test_sales_demo(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    app = AppTest.from_file("../app.py", default_timeout=70).run()

    def click(label):
        next(b for b in app.button if b.label == label).click().run()
        assert not app.exception

    click("Analyze sales")
    assert app.session_state["stats"]["queries"] == 0
    click("Confirm & run")
    assert app.session_state["stats"]["tools"] == 4
    assert app.session_state["threads"][0][0]["status"] == "Completed"
    click("New chat")
    assert app.session_state["active"] == 1


def test_gemini_config(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "mockkey")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    async def probe(key, model):
        assert key == "mockkey" and model == "gemini-3.5-flash-lite"
        return "Gemini responded"

    monkeypatch.setattr("services.model.check_gemini", probe)
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    assert next(x for x in app.toggle if x.label == "Use Gemini").value
    next(x for x in app.button if x.label == "Test Gemini").click().run()
    assert not app.exception and "Gemini responded" in app.success[0].value
