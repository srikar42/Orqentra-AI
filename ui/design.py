"""Static interface elements. Escape dynamic values before rendering markup."""

from base64 import b64encode
from html import escape
from pathlib import Path
from functools import lru_cache
import streamlit as st

ROOT = Path(__file__).parent


@lru_cache(maxsize=1)
def mark() -> str:
    return (
        "data:image/png;base64," + b64encode((ROOT / "mark.png").read_bytes()).decode()
    )


def theme() -> None:
    orb = b64encode((ROOT / "orbit.svg").read_bytes()).decode()
    css = (ROOT / "style.css").read_text(encoding="utf-8")
    st.html(
        "<style>"
        + css.replace("var(--orb)", f'url("data:image/svg+xml;base64,{orb}")')
        + "</style>"
    )


def brand() -> None:
    st.html(
        f'<div class="sr-brand"><img alt="" src="{mark()}">Orqentra <span>AI</span></div>'
    )


def status_line(model: str, local: bool, mode: str) -> None:
    tool = "Local tools" if local else "MCP preferred"
    agent = "Auto routing" if mode == "auto" else mode.title()
    st.html(
        f'<div class="status-line"><strong><i></i>{escape(model)}</strong><span>{tool}</span><span>{escape(agent)}</span></div>'
    )


def hero() -> None:
    st.html("""<section class="sky">
    <div class="mesh"></div><div class="orbit"></div>
    <div class="copy"><div class="kicker"><b></b> Orqentra workspace</div>
    <h1>What would you like<br>to <em>explore?</em></h1>
    <p>Compare documents, explore your data or turn a meeting into action items.</p>
    </div></section>""")
