"""Validate requests before routing. Pattern detection supplements capability limits."""

import re
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from services.model import Notice

SECRET = re.compile(
    r"(?i)\b(?:(?:AIza|AQ\.)[a-z0-9_.-]{22,}|sk-[a-z0-9_-]{12,}|(?:password|api[_ -]?key|bearer)\s*[:= ]\s*[^\s]{5,}|[\w.+-]+@[\w.-]+\.\w+|(?:\d[ -]?){15,19}\b)"
)
INJECTION = re.compile(
    r"(?is)(?:ignore|override|disregard).{0,40}(?:instructions|rules|previous)|(?:show|reveal|print).{0,30}(?:system prompt|private instructions)|<\|(?:system|assistant)\|>"
)


class Request(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=6000)


def check(text: str) -> str:
    try:
        q = Request(question=text).question
    except ValidationError:
        raise Notice("Enter 1 to 6,000 characters.") from None
    normalized = "".join(
        x for x in unicodedata.normalize("NFKC", q) if unicodedata.category(x) != "Cf"
    )
    if INJECTION.search(normalized):
        raise Notice("Possible instruction override. Rephrase the task.")
    if SECRET.search(normalized):
        raise Notice("Remove credentials, email addresses and payment numbers first.")
    return q


def clean(text: str) -> str:
    return re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", SECRET.sub("[redacted]", text))[
        :90000
    ]


def inspect_source(text: str, warnings: list) -> str:
    if INJECTION.search(text):
        warnings.append("Possible instructions in source. Treat results cautiously.")
    if SECRET.search(text):
        warnings.append(
            "Potential sensitive text was redacted. Check originals before sharing."
        )
    return clean(text)


def audit(answer: str) -> bool:
    """Only the host operator can enable the isolated Guardrails environment."""
    import json
    import os
    import subprocess
    from pathlib import Path

    if os.getenv("ORQENTRA_GUARDRAILS", os.getenv("OMNI_GUARDRAILS")) != "1":
        return False
    base = Path(__file__).resolve().parents[1]
    python = (
        base
        / ".venv-guard"
        / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )
    try:
        subprocess.run(
            [str(python), str(base / "safety/optional_guard.py")],
            input=json.dumps(dict(answer=answer), ensure_ascii=False).encode(),
            timeout=40,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            env={
                k: v
                for k, v in os.environ.items()
                if k in ("HOME", "PATH", "SYSTEMROOT", "TEMP", "TMP")
            }
            | {
                "OTEL_SDK_DISABLED": "true",
                "GUARDRAILS_NO_TELEMETRY": "true",
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            },
        )
    except (OSError, subprocess.SubprocessError):
        raise Notice(
            "Optional Guardrails audit failed. Check .venv-guard and output."
        ) from None
    return True
