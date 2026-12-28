# Orqentra AI – Multimodal Agentic AI Assistant with MCP and Intelligent Tool Orchestration

**A multimodal assistant for documents, datasets, images, recordings and code**\
Built by **Emmadi Srikar** · Python 3.12 · Streamlit · LangGraph · MCP

Repository — https://github.com/srikar42/Orqentra-AI
Live app — _https://orqentra-ai-bdj6zzgmz9ssdhbptzfdhw.streamlit.app/
![Orqentra AI workspace](docs/workspace.png)

[Interview guide and résumé entry](PORTFOLIO.md) · [Verification guide](VERIFICATION.md)

## Reproduce the combined demo

With Gemini enabled, choose **Automatic routing** and turn off **Run tools locally without MCP**. Upload the supplied [sales CSV](sample_data/sales.csv), [pilot plan](sample_data/pilot.txt) and [revision](sample_data/update.pdf).

> Analyze the sales dataset and show regional and monthly revenue with bar and line charts. Compare both documents for changes in launch dates, budgets and responsibilities. Create a combined report with recommendations and citations.

The expected route is `data → documents → report`. Check for revenue of 108,600 across eight rows, one missing order count, a launch moved from 12 to 19 March, and an INR 5,000 budget increase. The revision does not say whether Ravi still checks weekly usage. Confirm source pages before using the report. If Gemini is unavailable the app can preserve results and mark a report partial.

## Why this project exists

A business question often spans more than one format. A team might need to check a launch budget in a PDF, compare it with a spreadsheet and write a brief. Orqentra gives these tasks one interface. The supervisor chooses a bounded sequence of specialists. Python tools calculate values, the retrieval pipeline supplies source passages and Google Gemini handles generation, image understanding and transcription. The existing MiniLM encoder runs locally for FAISS search. Gemini is the only generative provider.

## Start here on Windows

1. Extract this version into a new folder. Open the folder containing app.py in VS Code.
2. Create a key in [Google AI Studio](https://aistudio.google.com/apikey). Use an eligible project and check its limits and billing. Free access depends on project eligibility and model availability.
3. Copy .env.example to .env in that folder. Open .env, set GOOGLE_API_KEY and save. Keep the key private. Do not paste it into a prompt or commit it.
4. If your existing Python 3.12 environment is activated, run the commands below. If starting fresh, use the next section instead.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

5. Click **Model & tools → Test Gemini**. It sends only a fixed greeting, using a small amount of quota. A successful check verifies text generation. Then choose **Chat** and try “Explain RAG in two sentences”. Use Automatic routing for **Compare plans** and **Explore sentiment**.
6. Stop with Ctrl+C. Restart after editing .env. Existing terminal environment variables can take precedence over .env. Streamlit secrets take precedence over both.

## Configuration

```dotenv
GOOGLE_API_KEY=replace_with_your_private_key
GEMINI_MODEL=gemini-3.5-flash-lite
LANGSMITH_TRACING=false
LANGSMITH_PROJECT=Orqentra-AI
```

GEMINI_API_KEY is accepted if GOOGLE_API_KEY is empty. The optional LANGSMITH_API_KEY is for traces only. Tracing requires both the environment flag and a sidebar opt-in. The optional ORQENTRA_GUARDRAILS setting is explained below. Never share .env or .streamlit/secrets.toml.

**Use Gemini** turns generation on or off. With no key, the app opens in tools-only mode for statistics, retrieval and traditional NLP. **Run tools locally without MCP** is independent. Leave it on initially for Windows. Turn it off to use MCP and check the execution panel for actual transport labels.

## Fresh environment on Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Linux or macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Gemini requests and troubleshooting

The app uses the [Gemini Developer REST API](https://ai.google.dev/api/generate-content) directly through HTTPX. One configured [Gemini Flash model](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite) handles planning, chat, code, grounded answers, reports, vision and audio. Images and recordings use inline media. The client caps preprocessed media at 14 MB per call. Transcript output is limited to 8,192 tokens and other replies to 4,096. Split long recordings. Streaming is available in single-step Chat and Coding tasks.

| Symptom | Action |
|---|---|
| Use Gemini disabled | Check the exact .env filename next to app.py and restart. Ensure it is not .env.txt. |
| 400 or 401 | Verify key, model ID, media type and request size. A new key may need a minute. |
| 403 | Check project eligibility, location, key restrictions and model access in AI Studio. |
| 404 | Select a supported multimodal Gemini model available in your project. |
| 429 | Review project quota and wait for reset. Use manual Chat for a single call. |
| 5xx | Transient responses receive at most two retries. Try again later if needed. |

Check [pricing](https://ai.google.dev/gemini-api/docs/pricing) before use. Google may use free-tier inputs to improve its services. Use synthetic or non-sensitive data. A multi-agent request can use multiple calls.

## First demo with tools only

Turn off Use Gemini, leave Automatic routing enabled and click Analyze sales, then Confirm & run. Expect eight rows, one missing order count, two charts and a Markdown report. Compare plans should retrieve the original and revised dates and budgets. Turn off semantic search to use TF-IDF when MiniLM downloads are unavailable. Turn Use Gemini back on to generate a cited comparison.

## Architecture

```mermaid
flowchart TD
    U["Streamlit chat and previews"] --> A{"User confirms?"}
    A -->|Cancel| U
    A -->|Yes| G["Validate request and stage files"]
    G --> S["LangGraph supervisor"]
    S -->|Missing input| F["Output checks"]
    S --> P["Ordered plan"]
    P --> N{"Next specialist"}
    N --> L["Chat, code, vision or audio"]
    N --> D["Data, documents, web, NLP or report"]
    D --> M["MCP client and FastMCP server"]
    M --> T["Validated Python tools"]
    T --> V["Validate result and update state"]
    L --> V
    V -->|More steps| N
    V -->|Done| F
    F --> R["Answer, evidence and downloads"]
```

The supervisor requests a Pydantic Plan with an intent, ordered specialist names and optional clarification. Manual mode selects a specialist directly. In Tools only mode, file types and prompt patterns drive routing. Conditional edges consume one step at a time. Duplicate agents are removed and reports run last. Six steps and an independent graph recursion limit bound the run. Each specialist receives previous outputs. The final node joins sections, or returns a clarification.

Typed state holds the question, intent, pending steps, completed agents, outputs and answer. A separate turn context owns the selected model client, tool callable, private directory and UI artifacts. This keeps credentials out of graph state. Streamlit retains up to six chats of twelve turns and passes the last four successful exchanges within 6,000 characters. Reattach files after switching chats.

### Specialist capabilities

| Specialist | Implementation |
|---|---|
| Conversation | Streaming text, summarization, translation, generation and recent conversation context |
| Documents | PyPDF and UTF-8 TXT, LangChain recursive splitting, MiniLM via FastEmbed ONNX and FAISS CPU |
| Vision | Pillow orientation and metadata, OpenCV color conversion and PNG encoding, Gemini image input for OCR, comparison and chart questions |
| Data | Pandas, NumPy and OpenPyXL profiling, IQR outliers, Pearson correlations, grouped aggregations and cleaning suggestions |
| NLP | NLTK tokens, scikit-learn stopwords and TF-IDF cosine similarity, VADER sentiment, optional spaCy NER and separate model interpretation |
| Audio | MP3, WAV or M4A transcription, downloadable text, transcript Q&A, meeting notes and action items |
| Web | Requests and BeautifulSoup for user-supplied public HTTPS pages, then the document retriever |
| Coding | Fenced Python and SQL, debugging, optimization advice and interview practice. Code is never executed |
| Report | Markdown synthesis from earlier results or conversation. Tools only packages computed findings |

Plotly handles bar, line, histogram, scatter, box and pie charts. Seaborn and Matplotlib generate a downloadable correlation heatmap. Bar and pie values sum a numeric measure by category, or count rows without one. Time totals recognize common additive field names and preserve file order. Sort periods before importing. Interactive row-level plots sample at most 2,000 rows.

### Retrieval and evidence

The tool extracts pages, normalizes whitespace and splits each page with a configurable overlap. MiniLM produces 384-dimensional vectors using the Hugging Face sentence-transformers/all-MiniLM-L6-v2 model on CPU. L2 normalization makes inner product equivalent to cosine similarity for nonzero vectors. FAISS IndexFlatIP returns exact neighbors. Retrieval prioritizes one result per source when k permits. Overview requests also include bounded page excerpts. The agent checks support flags and matches citation IDs to retrieved passages. These checks cannot prove every claim. Inspect the displayed excerpts. TF-IDF is an explicit alternative for environments without model downloads.

### MCP and safety

The official Python SDK connects a ClientSession to FastMCP. Windows defaults to in-memory transport. Linux and macOS default to a stdio subprocess. Set `ORQENTRA_MCP_TRANSPORT=memory` or `ORQENTRA_MCP_TRANSPORT=stdio` in the local environment to select a transport explicitly. Each request has a private input directory. Look for `MCP completed` events and `MCP session closed` in the execution panel. ClientSession initializes, discovers tools and checks the registry before calling typed tools. The app uses the SDK directly so transport errors and structured results stay visible. No network listener or standalone backend is needed. The session closes and temporary files are deleted after each turn. If setup fails, local calls use Pydantic-validated arguments and carry a Local label. On an MCP timeout, read-only dataset operations retry once locally. The execution panel records both attempts. Later analytics operations in the same turn stay local. Other tool timeouts stop without replay. Local thread timeouts cannot forcibly terminate native code.

| Area | Registered tools |
|---|---|
| Data | calculate_statistics, analyze_dataset, detect_missing_values, generate_chart |
| Sources | extract_pdf_text, retrieve_document_context, extract_website_content |
| Language and reports | analyze_sentiment, extract_keywords, generate_report |

The user reviews each request before processing. Pydantic, signature checks, file limits, filename restrictions, redaction and prompt-injection heuristics supplement the fixed tool registry. The model cannot submit Python, shell commands, paths or arbitrary tool names for execution. URLs must appear in the question. Public DNS results are checked and the destination IP is pinned while validating the TLS hostname. Redirects, restricted robots paths, private destinations and oversized pages are refused. This is URL reading only.

Sensitive-data detection is partial. Images, audio, charts, previews and raw profile downloads can contain personal data. Remove confidential information before use. Gemini may receive recent history, attachments and tool results. Optional LangSmith traces hide inputs and outputs and record transitions, calls, errors and latency. Review provider retention policies before using real data.

## Repository map

| Path | Responsibility |
|---|---|
| app.py, ui/ and .streamlit/ | UI, session dashboard and theme |
| agents/ | Supervisor, analysis and language/media handlers |
| workflows/ | Typed state and conditional graph |
| services/ | Gemini and resource lifecycle |
| mcp_tools/ | Client, server, file checks, retrieval and tool implementations |
| safety/ | Request validation, redaction and optional Guardrails audit |
| tests/ and sample_data/ | Offline tests, opt-in checks and synthetic demo files |
| evaluation/ | Optional RAGAS runner and fixtures |
| PORTFOLIO.md | Demo script, interview questions and résumé copy |

## Testing

Use the virtual environment's Python. In PowerShell replace python with .\.venv\Scripts\python.exe if the environment is inactive.

```bash
python -m pip check
python -m pytest -q
```

Set LIVE_EMBEDDINGS=1 for the real MiniLM download and MCP retrieval test. Set LIVE_GEMINI=1 and export GOOGLE_API_KEY in the test environment for a paid routing and chat smoke test. Tests do not automatically load .env. On PowerShell set a flag with `$env:LIVE_EMBEDDINGS="1"`.

### Optional extensions

Install the English entity model using `python -m spacy download en_core_web_sm` in the active environment. Network access is required. Without it, the UI labels local NER as unavailable.

Guardrails AI 0.11.0 has optional dependencies that the main app does not need. Use an isolated environment from the project root. Set ORQENTRA_GUARDRAILS=1 in .env only after installation. The app invokes the fixed local schema audit with no model re-asks. It fails closed if enabled and unavailable.

```bash
python -m venv .venv-guard
.venv-guard/bin/python -m pip install guardrails-ai==0.11.0
```

Optional RAGAS scoring uses Gemini with local MiniLM embeddings. Set GOOGLE_API_KEY in .env. The evaluation uses API quota and may cost money. The two synthetic fixtures are frozen examples. Replace their answers and contexts with actual runs before assessing changes. No benchmark score is implied.

```bash
python -m venv .venv-eval
.venv-eval/bin/python -m pip install ragas==0.4.4 python-dotenv socksio httpx langsmith fastembed==0.10.0 Pillow
.venv-eval/bin/python -m evaluation.rag_evaluation
```

On Windows replace each environment's bin/python with Scripts/python.exe. Faithfulness checks support in context, answer relevancy checks alignment with the question, context precision assesses passage ranking and context recall checks reference coverage.

## Streamlit Community Cloud deployment

1. Create a GitHub repository and upload the contents of this folder with app.py at the root. Include .streamlit/config.toml, requirements.txt and sample_data. Inspect Git status for credentials first.
2. At [Streamlit Community Cloud](https://share.streamlit.io/) choose **Create app**, select the GitHub repository and branch, and set the entry point to app.py. Choose Python 3.12 under advanced settings.
3. Enter the TOML settings below in Secrets. Omit the key for a tools-only demo. Keep the optional evaluation and Guardrails environments outside Cloud.
4. Deploy. To test MCP, turn off Run tools locally without MCP, run Analyze sales and inspect the execution panel for successful MCP tool completions. If child processes are restricted select local tools. If model download or memory fails select TF-IDF. Follow the [official deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) for platform settings.
5. Keep a key-backed deployment private or add authentication, per-user limits and spending controls before public access. Any visitor could otherwise consume your quota.

```toml
GOOGLE_API_KEY = "replace-in-private-secrets"
GEMINI_MODEL = "gemini-3.5-flash-lite"
LANGSMITH_TRACING = "false"
```

## Try these prompts

- Upload sales.xlsx. “What is total revenue by region? Show a bar chart and write a business report.”
- Upload pilot.txt and update.pdf. “Compare launch dates and budgets. Cite each source.”
- Upload a screenshot. “Read the error, explain its likely cause and suggest a fix.”
- Upload a meeting recording. “List decisions, owners and deadlines. Flag anything unspecified.”
- “Text similarity: revenue increased || sales increased”
- “Summarize https://example.org/ and cite the page.”
- “Write a SQL query for the top three products per region and explain ties.”

## Limits and next steps

Four uploads, 10 MB each and 15 MB combined. Images up to 12 megapixels. Text PDFs up to 80 pages, 200,000 extracted characters per document and 400,000 per retrieval. Scanned PDFs require separate OCR. The first Excel sheet is used. Datasets are capped at 20,000 rows and 60 columns. Natural-language analysis supports a bounded aggregation per dataset and predefined charts. Long sources and transcripts can be truncated. Static HTTPS pages only. No public search provider or persistent user database.

CPU model weights can be cached on disk. Private indexes are rebuilt per request. Cloud restarts clear chat state. For future versions, consider authenticated access, encrypted per-user caches with expiry, larger labeled evaluation sets and a validated multi-filter query language.

## License

MIT · Emmadi Srikar
