"""Streamlit UI. Keep per-user state here, never in global caches."""

import asyncio
from html import escape
import re
from agents import supervisor
from agents.supervisor import urls
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st
from dotenv import load_dotenv

from mcp_tools.files import KINDS
from safety.checks import check, clean
from services.model import DEFAULT, Notice, check_gemini
from services.runtime import execute, stage

from ui.design import brand, hero, status_line, theme

wants_search = getattr(supervisor, "wants_search", lambda question, mode: False)

base = Path(__file__).resolve().parent
logo = str(base / "ui" / "mark.png")
st.set_page_config(page_title="Orqentra AI", page_icon=logo, layout="wide")
load_dotenv()


def setting(name: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(name, os.getenv(name, default)))
    except FileNotFoundError:
        return os.getenv(name, default)


ss = st.session_state
ss.setdefault("threads", {0: []})
ss.setdefault("active", 0)
ss.setdefault("pending", None)
ss.setdefault("revision", 0)
ss.setdefault(
    "stats", dict(queries=0, agents=0, tools=0, documents=0, seconds=0.0, warnings=0)
)
stats = ss.stats


def demo_key() -> str:
    """Use only the dedicated, explicitly enabled Streamlit demo credential."""
    try:
        config = st.secrets.get("demo", {})
    except FileNotFoundError:
        return ""
    if not hasattr(config, "get") or config.get("enabled") is not True:
        return ""
    value = config.get("api_key", "")
    return value.strip() if isinstance(value, str) else ""


def local_key() -> str:
    """Keep local .env support. With Cloud secrets, default to visitor keys only."""
    try:
        has_settings = bool(st.secrets.to_dict())
    except FileNotFoundError:
        has_settings = False
    default = "true" if has_settings else "false"
    if setting("ORQENTRA_VISITOR_KEYS_ONLY", default).strip().lower() != "false":
        return ""
    return setting("GOOGLE_API_KEY").strip() or setting("GEMINI_API_KEY").strip()


def remove_key() -> None:
    """Forget the session credential and cancel any outstanding review."""
    ss.pop("visitor_key", None)
    ss.pop("gemini_enabled", None)
    ss.pending = None


shared_key = demo_key()
host_key = "" if shared_key else local_key()
visitor = ss.get("visitor_key", "")
using_demo = bool(shared_key and not visitor)
key = visitor or shared_key or host_key
theme()


def switch(i: int):
    ss.active = i
    ss.pending = None
    ss.revision += 1
    st.rerun()


def choose(q: str, demo=""):
    try:
        if key and key in q:
            raise Notice("Keep your Gemini key out of chat. Use Model & tools instead.")
        ss.pending = (check(q), demo)
    except Notice as e:
        stats["warnings"] += 1
        st.warning(str(e))
        return
    st.rerun()


with st.sidebar:
    brand()
    if st.button("New chat", icon=":material/add:", type="primary", width="stretch"):
        i = max(ss.threads) + 1
        ss.threads[i] = []
        if len(ss.threads) > 6:
            del ss.threads[min(ss.threads)]
        switch(i)
    st.html('<div class="section-title">Workspace</div>')
    mode = st.selectbox(
        "Agent",
        [
            "auto",
            "chat",
            "documents",
            "vision",
            "data",
            "nlp",
            "audio",
            "web",
            "coding",
            "report",
        ],
        format_func=lambda a: dict(
            auto="Automatic routing",
            data="Data analytics",
            documents="Document Q&A",
            web="Web research",
            nlp="NLP",
        ).get(a, a.title()),
    )
    uploads = st.file_uploader(
        "Add context",
        type=list(KINDS),
        accept_multiple_files=True,
        key=f"files{ss.revision}",
        help="Up to 4 files, 10 MB each and 15 MB total. Reattach after switching chats.",
    )
    with st.expander("Model & tools", icon=":material/tune:", expanded=not (host_key or shared_key)):
        if using_demo:
            st.caption("Public demo · No key needed. Use your own key for audio or live search.")
        if not host_key:
            if visitor:
                st.caption("Your Gemini key is active for this session.")
                st.button("Remove key", on_click=remove_key, width="stretch")
            else:
                st.caption(
                    "Optional. Use your own Gemini quota for AI features. "
                    "The app server receives your key and uses it to call Google. "
                    "Only enter a key if you trust this deployment."
                )
                with st.form("connect_gemini", clear_on_submit=True):
                    entered = st.text_input(
                        "Gemini API key", type="password", autocomplete="off",
                        placeholder="Paste your key here", max_chars=256,
                    ).strip()
                    if st.form_submit_button("Use my key", type="primary", width="stretch"):
                        if not re.fullmatch(r"[A-Za-z0-9_.-]{20,256}", entered):
                            st.warning("Paste only the key, without quotes or GOOGLE_API_KEY=.")
                        else:
                            ss.visitor_key = entered
                            ss.pending = None
                            ss.pop("gemini_enabled", None)
                            st.rerun()
                st.link_button("Get a Gemini API key", "https://aistudio.google.com/apikey")
        online = st.toggle(
            "Use Gemini", value=bool(key), disabled=not key, key="gemini_enabled"
        )
        configured_model = setting("GEMINI_MODEL", DEFAULT) or DEFAULT
        if using_demo:
            # Never accept a browser-supplied model ID for the shared account.
            model = configured_model.strip().removeprefix("GEMINI_MODEL=").strip()
            st.caption(f"Demo model · {model}")
        else:
            model = st.text_input(
                "Gemini model", configured_model
            ).strip().removeprefix("GEMINI_MODEL=").strip()
        if not key:
            st.caption("Tools only. Try Analyze sales without a key.")
        elif online and not using_demo:
            st.caption(
                "Test Gemini sends a short fixed prompt to Google and uses API quota."
            )
            if st.button("Test Gemini", width="stretch", disabled=not model):
                try:
                    with st.spinner("Checking generation…"):
                        st.success(asyncio.run(check_gemini(key, model)))
                except Notice as exc:
                    st.warning(str(exc))
        elif not online:
            st.caption("Tools only · statistics, retrieval and NLP without generation.")
        local = st.toggle("Run tools locally without MCP", value=True)
        ts = "" if visitor or using_demo else setting("LANGSMITH_API_KEY")
        tracing = st.checkbox(
            "Share trace metadata with LangSmith",
            disabled=not ts or setting("LANGSMITH_TRACING").lower() != "true",
        ) and bool(ts)
        if online and not using_demo:
            st.caption("Short text requests go directly to Gemini with recent ordinary chat. API charges may apply.")
    with st.expander("Document retrieval", icon=":material/manage_search:"):
        semantic = st.toggle(
            "MiniLM semantic search",
            True,
            help="Downloads CPU model weights on first use. Turn off for TF-IDF.",
        )
        size = st.slider("Chunk characters", 400, 1500, 800, 100)
        overlap = st.slider("Overlap", 0, 150, 100, 10)
        k = st.slider("Top results", 1, 12, 5)
    st.html('<div class="section-title">Recent chats</div>')
    for i, thread in reversed(ss.threads.items()):
        label = thread[0]["question"][:30] if thread else "New conversation"
        if st.button(
            label,
            key=f"chat{i}",
            icon=":material/chat_bubble_outline:",
            width="stretch",
            disabled=i == ss.active,
        ):
            switch(i)
    if st.button(
        "Clear conversation", icon=":material/delete_outline:", width="stretch"
    ):
        ss.threads[ss.active] = []
        switch(ss.active)
    with st.expander("About Orqentra"):
        st.write(
            "Built by Emmadi Srikar. LangGraph routes tasks to nine specialists. Web research reads public HTTPS links and uses Gemini with Google Search for live news."
        )
        st.caption(
            "Six recent chats, 12 turns each. Files are temporary. Remove sensitive data before upload. Generated code is never executed."
        )

thread = ss.threads[ss.active]
left, right = st.columns([4, 1.4], vertical_alignment="center")
with left:
    label = f"Public demo · {model}" if using_demo else model
    status_line(label if online else "Tools only", local, mode)
with right.popover("Session activity", icon=":material/monitoring:", width="stretch"):
    for name, value in [
        ("Queries", stats["queries"]),
        ("Agents", stats["agents"]),
        ("Tool calls", stats["tools"]),
        ("Documents", stats["documents"]),
        ("Avg time", f"{stats['seconds'] / max(stats['queries'], 1):.1f}s"),
        ("Warnings", stats["warnings"]),
    ]:
        st.markdown(f"**{name}** · {value}")


def render(turn: dict, index: int):
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant", avatar=logo):
        for warning in turn["warnings"]:
            st.warning(warning)
        for j, fig in enumerate(turn["charts"]):
            st.plotly_chart(fig, key=f"plot{ss.active}-{index}-{j}", width="stretch")
        st.markdown(turn["answer"])
        if turn.get("suggestions"):
            # Keep provider markup in a separate sandbox without scripts or same-origin access.
            content = (
                """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:"><base target="_blank">"""
                + turn["suggestions"]
            )
            st.iframe(
                f'<iframe title="Google Search suggestions" sandbox="allow-popups allow-popups-to-escape-sandbox" style="width:100%;height:120px;border:0" srcdoc="{escape(content, quote=True)}"></iframe>',
                height=135,
            )
        for j, (name, content) in enumerate(turn["downloads"].items()):
            if name.endswith(".png"):
                st.image(content)
            st.download_button(
                name,
                content,
                file_name=name,
                key=f"dl{ss.active}-{index}-{j}",
                on_click="ignore",
                icon=":material/download:",
            )
        if turn["sources"]:
            with st.expander("Source excerpts"):
                for label, t in turn["sources"]:
                    st.text(label)
                    st.text(t[:1200])
        with st.expander(f"Execution  ·  {turn['status']}  ·  {turn['seconds']}s"):
            st.text("Intent • " + turn["intent"])
            for event in turn["events"]:
                st.text(event)


if not thread and not ss.pending:
    hero()
    if using_demo and online:
        st.caption("Try Gemini without a key. Google processes your prompts and selected content. Use sample files and avoid personal information.")
    with st.container():
        if question := st.chat_input(
            "Ask Orqentra anything…", max_chars=6000, key="welcome_input"
        ):
            choose(question)
    st.html('<div class="samples">Try a sample</div>')
    for col, (label, icon, q, demo) in zip(
        st.columns(3),
        [
            (
                "Analyze sales",
                "monitoring",
                "Analyze this dataset, create bar and line charts and generate a business report.",
                "sales.csv",
            ),
            (
                "Compare plans",
                "difference",
                "Compare the launch dates and budgets in both documents.",
                "pilot.txt,update.pdf",
            ),
            (
                "Explore sentiment",
                "forum",
                "Analyze sentiment and keywords: The dashboard looks great but the export is frustrating.",
                "",
            ),
        ],
    ):
        if col.button(
            label, key=f"demo_{icon}", icon=f":material/{icon}:", width="stretch"
        ):
            choose(q, demo)
    if not online:
        st.caption(
            "Local tools are ready. Open Model & tools in the sidebar to enable Gemini with a Google API key."
        )
for i, turn in enumerate(thread):
    render(turn, i)

items = [(f.name, f.getvalue()) for f in uploads]
if ss.pending and ss.pending[1]:
    items = [
        (n, (base / "sample_data" / n).read_bytes()) for n in ss.pending[1].split(",")
    ]
if items:
    with st.expander("Attachments · " + str(len(items)), expanded=True):
        try:
            with TemporaryDirectory() as tmp:
                types = stage(Path(tmp), items)
                for name, b in items:
                    st.text(f"{name}  ·  {len(b) / 1000:.1f} KB")
                    if types[name] == "vision":
                        st.image(b, width=220)
                    elif types[name] == "audio":
                        st.audio(b, format="audio/" + name.split(".")[-1])
                    elif types[name] == "data":
                        import pandas as pd

                        read = (
                            pd.read_csv
                            if name.lower().endswith(".csv")
                            else pd.read_excel
                        )
                        st.dataframe(read(io.BytesIO(b), nrows=5), hide_index=True)
                    elif name.lower().endswith(".txt"):
                        st.text(clean(b.decode("utf-8-sig")[:350]))
        except Exception:
            st.warning(
                "Cannot preview. Check upload size, file type, encoding and name."
            )

if ss.pending:
    q, demo = ss.pending
    demo_restricted = using_demo and online and (
        mode == "audio" or wants_search(q, mode)
        or any(KINDS.get(n.rsplit(".", 1)[-1].lower()) == "audio" for n, _ in items)
    )
    # Only allow a single bounded text specialist without a review.
    direct_mode = mode
    if mode == "auto":
        if re.search(r"\b(?:code|coding|debug|sql|programming|scripts?|python function)\b", q, re.I):
            direct_mode = "coding"
        elif ":" in q and re.search(
            r"\b(?:sentiment|keywords?|similarity|tokenization|entities|nlp|word frequency)\b",
            q.partition(":")[0], re.I
        ):
            direct_mode = "nlp"
        else:
            direct_mode = "chat"
    automatic = (
        direct_mode in ("chat", "coding", "nlp")
        and not demo_restricted
        and not (items or demo or tracing or urls(q) or wants_search(q, mode))
        and len(q) <= 1200
        and not re.search(
            r"\b(?:https?://|www\.|reports?\b|passwords?\b|private\b|sensitive\b|"
            r"confidential\b|passport\b|aadhaar\b|bank\b|payment\b|credentials?\b|"
            r"medical\b|phone\b|home address\b|api key\b|secret\b|social security\b)"
            r"|(?:\d[ -]?){10,}", q, re.I
        )
    )
    confirmed = False
    if demo_restricted:
        ss.pending = None
        st.info("For audio or live search, open Model & tools, add your own Gemini key and resubmit. The public demo can still analyze an article from a public HTTPS link.")
    elif not automatic:
        with st.container(border=True, key="review"):
            st.subheader("Review this request")
            st.text(q)
            st.caption(
                "Google Gemini may receive the question, recent chat, uploaded content and tool results. API usage can cost money. Avoid sensitive data."
                if online
                else "Tools only. MiniLM may download weights. URL tasks contact the supplied websites."
            )
            if online:
                if wants_search(q, mode):
                    st.warning(
                        "This request may use Google Search through Gemini. Search may incur additional charges. Remove attachments for live search."
                    )
                else:
                    st.caption("Website tasks contact the supplied URLs directly.")
            if tracing:
                st.warning("LangSmith trace metadata sharing enabled.")
            if demo:
                st.caption("Sample inputs replace attachments for this turn.")
            a, b = st.columns(2)
            if b.button("Cancel", width="stretch"):
                ss.pending = None
                st.rerun()
            confirmed = a.button(
                "Confirm & run",
                type="primary",
                width="stretch",
                disabled=online and (not key or not model),
            )
    if automatic or confirmed:
        ss.pending = None
        history = "\n".join(
            "User: " + t["question"] + "\nAssistant: " + t["answer"]
            for t in thread[-4:]
            if t["status"] == "Completed" and (not automatic or t.get("ordinary_text", False))
        )[-6000:]
        draft = st.empty()
        with st.spinner("Running workflow…", show_time=True):
            turn = asyncio.run(
                execute(
                    q,
                    items,
                    approved=True,
                    mode=direct_mode if automatic else mode,
                    history=history,
                    key=key if online else "",
                    model=model,
                    rag=dict(size=size, overlap=overlap, k=k, semantic=semantic),
                    local=local,
                    stream=lambda text: draft.text(clean(text)),
                    trace_key=ts if tracing else "",
                    project=setting("LANGSMITH_PROJECT", "Orqentra-AI"),
                )
            )
        draft.empty()
        if using_demo and online and turn["status"] == "Stopped":
            turn["warnings"].append(
                "You can turn off Use Gemini in Model & tools to try local analytics, or add your own key."
            )
        turn["ordinary_text"] = automatic
        thread.append(turn)
        del thread[:-12]
        stats["queries"] += 1
        stats["agents"] += sum(e.startswith("Agent •") for e in turn["events"])
        stats["tools"] += sum(" tool •" in e for e in turn["events"])
        stats["documents"] += sum(e == "Document processed" for e in turn["events"])
        stats["seconds"] += turn["seconds"]
        stats["warnings"] += len(turn["warnings"])
        st.rerun()
if (thread or ss.pending) and (
    q := st.chat_input(
        "Ask Orqentra anything…", max_chars=6000, disabled=bool(ss.pending)
    )
):
    choose(q)
