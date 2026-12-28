# Gemini edition verification

Use Python 3.12. Run `python -m pip check` and `python -m pytest -q` from the directory containing app.py. The standard suite includes Streamlit AppTest interactions, real MCP discovery and invocation over stdio and in-memory transports, local fallback, chart generation, file and URL validation, retrieval, NLP and agent routing.

The Gemini transport tests use HTTPX MockTransport for endpoint and header checks, structured planning, streaming, media encoding, retry policy and error redaction. The comparison and sentiment tests exercise the actual tools and simulate Gemini generation.

Set LIVE_EMBEDDINGS=1 to also download MiniLM and exercise real semantic retrieval via MCP. Set LIVE_GEMINI=1 and export GOOGLE_API_KEY into the test environment only if you want a live chat and routing check that can incur costs. The app's Test Gemini button uses a small fixed request. Neither test verifies transcription accuracy or vision quality.

The build environment had no Gemini key. Live Gemini requests, RAGAS scoring, Windows runtime, LangSmith trace delivery and Streamlit Community Cloud deployment remain unverified.
