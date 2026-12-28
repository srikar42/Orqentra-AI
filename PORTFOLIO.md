# Orqentra AI | Interview and portfolio guide

**Emmadi Srikar** · AI Engineer portfolio

## Résumé entry

**Orqentra AI – Multimodal Agentic AI Assistant with MCP and Intelligent Tool Orchestration**\
Python, Streamlit, Google Gemini, LangGraph, LangChain, MCP, FAISS, Pandas, Pydantic

- Built a LangGraph supervisor that routes requests across nine specialist agents and combines results into cited answers and downloadable reports.
- Integrated ten typed MCP tools using in-memory and stdio transports for document retrieval, dataset profiling, visualization, NLP and website extraction.
- Implemented CPU-based MiniLM and FAISS retrieval with page citations, isolated temporary storage, approval checks and automated workflow tests.

Use only claims you can demonstrate. Add a live URL after deployment. Avoid claims about improved accuracy, latency or cost until measured.

## 45-second walkthrough

“I built Orqentra AI to handle questions that involve several kinds of evidence. For example, I can upload a sales spreadsheet and ask for trends, charts and a report. The supervisor creates a structured plan, and LangGraph routes it to analytics and reporting. The analytics agent selects predefined Pandas operations through MCP. I can inspect which tools ran and download the results. For documents, the assistant retrieves relevant pages with MiniLM and FAISS and checks citation IDs. I also added a review step, temporary file isolation and tests for invalid inputs and API errors.”

## Three-minute technical demo

1. Select **Analyze sales** in Tools only mode with the MCP transport enabled. Point out the missing value before processing.
2. Confirm the task. Show January revenue of 21,000 and April revenue of 34,100. Explain why April order totals are incomplete.
3. Expand Execution. Identify the supervisor plan, real MCP transport labels and chart calls. Download the report.
4. Choose **New chat**, then **Compare plans**. Show that the PDF moves the launch from 12 to 19 March and increases the budget by INR 5,000. Verify page 2 of update.pdf.
5. With Gemini enabled, ask for a cited comparison. Explain which data leaves the app. Demonstrate cancellation before sending a second request.

## Interview questions and answers

### 1. What makes the workflow agentic?

The supervisor selects an ordered set of specialists based on the request and files. Each specialist works with a bounded set of capabilities. A conditional edge decides whether to run another step or finalize. Planning happens once per request, so this implementation has a predictable upper bound.

### 2. What does LangGraph do here?

It executes a typed state machine. Pending steps, completed agents and outputs flow between nodes. The graph consumes one step after each validated result. A separate recursion limit prevents an accidental loop.

### 3. Where does LangChain fit?

The document pipeline uses its recursive text splitter to create overlapping passages while preserving page metadata. Gemini uses JSON schemas for planning and structured answers. The MCP SDK manages discovery and transport.

### 4. Why use MCP if the tools are local?

MCP exposes typed tool descriptions and a uniform invocation interface. Each turn has a separate file directory. Windows uses an in-memory MCP session to avoid subprocess startup and pipe issues. Linux defaults to a separate stdio process. Both use the same registered tools.

### 5. How do you prove a call used MCP?

The test starts a server, initializes a ClientSession, discovers ten schemas and checks structured results. It fails if local fallback occurs. The UI records the transport for each actual invocation.

### 6. How does similarity search work?

MiniLM maps each chunk and the question to 384 numbers. I normalize each vector to unit length. Their dot product is then cosine similarity. FAISS searches all indexed vectors for the nearest passages. Flat search is simple and accurate for small uploads.

### 7. What happens when a document cannot answer the question?

The generation schema requires a support flag and evidence IDs. Missing support or invalid references produces an insufficient-evidence message. A valid ID can still point to an irrelevant passage, so users can inspect excerpts and evaluate faithfulness.

### 8. How are spreadsheets protected from unsafe model output?

A Pydantic schema restricts operations and chart kinds. Python checks column membership. Only predefined aggregations and visualization functions run. User or model code is never passed to an interpreter.

### 9. How are outliers detected?

I compute the difference between the 75th and 25th percentiles. A value below Q1 minus 1.5 times that difference or above Q3 plus 1.5 times it is flagged for review. An unusual transaction can be valid, so the application keeps it.

### 10. What is the difference between traditional NLP and the language model?

VADER applies sentiment rules, NLTK splits tokens, and TF-IDF cosine similarity compares word usage. The selected model interprets meaning and produces summaries or classifications. The interface labels them separately so the user can compare methods.

### 11. How do you prevent prompt injection and server-side request forgery?

Source text is untrusted. The model cannot invent executable operations or request a new URL through the tool interface. The URL tool checks all resolved addresses, connects to a validated IP, verifies the original hostname and refuses redirects. Detection patterns add warnings but cannot guarantee safety.

### 12. How do you handle API failure and limited memory?

The Gemini HTTP client retries transient failures twice and reports quota errors. Tool and workflow timeouts bound waiting. CPU inference, capped uploads, sampled plots and per-turn index disposal limit memory. A user can choose TF-IDF to avoid the embedding download.

### 13. How would you measure answer quality?

Start with representative questions, verified reference answers and retrieved contexts. Evaluate faithfulness, answer relevancy, context precision and context recall. Review failures by source and compare configurations on the same questions. The two supplied examples are suitable for a smoke test only.

### 14. What would you improve for production?

Add authentication, per-user budgets, a hardened document parser, and evaluation cases for ambiguous or adversarial questions. Measure cold-start latency before deciding whether to reuse subprocesses or cache indexes.
