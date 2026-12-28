"""Specialist handlers receive only the current turn's capabilities."""

import json

from safety.checks import clean, inspect_source
from services.model import Notice
from workflows.state import Context, State


def prompt(s: State, c: Context, evidence=None) -> str:
    return clean(
        json.dumps(
            dict(
                request=s["question"],
                history=c.history[-6000:],
                previous="\n".join(s["outputs"])[-12000:],
                evidence=evidence,
            ),
            ensure_ascii=False,
            default=str,
        )
    )


async def conversation(s: State, c: Context, agent: str) -> str:
    if not c.model:
        raise Notice("Enable Gemini in Model & tools to generate an answer.")
    role = (
        "Generate, explain or debug code, SQL or interview exercises. Use fenced language-tagged code blocks. Never execute code."
        if agent == "coding"
        else "Answer conversationally. Summarize, translate or draft content as requested."
    )
    return await c.model.ask(
        role, prompt(s, c), stream=c.stream if len(s["steps"]) == 1 else None
    )


async def nlp(s: State, c: Context, agent: str) -> str:
    text = s["question"].partition(":")[2].strip() or s["question"]
    if c.names("documents"):
        text = "\n".join(
            (await c.tool("extract_pdf_text", name=c.names("documents")[0]))["pages"]
        )[:50000]
    scores = await c.tool("analyze_sentiment", text=text)
    features = await c.tool("extract_keywords", text=text)
    # Bound precision before redaction so long fractional digits never look
    # like payment numbers. Leave all sensitive-data filters in place.
    similarity = features.get("cosine_similarity")
    if similarity is not None:
        features["cosine_similarity"] = round(similarity, 6)
    label = (
        "positive"
        if scores["compound"] >= 0.05
        else "negative"
        if scores["compound"] <= -0.05
        else "neutral"
    )
    out = (
        f"### Traditional NLP · {label}\n\nVADER, NLTK, spaCy and scikit-learn\n\n```json\n"
        + json.dumps(dict(sentiment=scores, **features), ensure_ascii=False, indent=2)
        + "\n```"
    )
    if similarity is not None:
        out = (
            f"### TF-IDF cosine similarity · {similarity:.4f} ({similarity:.2%})\n\n"
            "This measures shared wording. The sentiment score below is separate.\n\n"
            + out
        )
    if c.model:
        out += "\n\n### Gemini interpretation\n\n" + await c.model.ask(
            "Classify, identify named entities, summarize or explain the linguistic features as requested.",
            prompt(s, c, [scores, features, text[:30000]]),
        )
    return out


async def audio(s: State, c: Context, agent: str) -> str:
    if not c.model:
        raise Notice("Enable Gemini to transcribe audio.")
    transcripts = {}
    for name in c.names("audio"):
        t = await c.model.transcribe(name, (c.root / name).read_bytes())
        if not t.strip():
            raise Notice("No speech recognized.")
        t = inspect_source(t, c.warnings)
        transcripts[name] = t
        c.downloads[name + ".txt"] = t.encode()
    if sum(map(len, transcripts.values())) > 40000:
        c.warnings.append(
            "Only the first part of the transcript fits in the analysis window."
        )
    if s["question"].strip().lower() in ("transcribe", "transcribe audio"):
        return "\n".join(transcripts.values())[:40000]
    return await c.model.ask(
        "Answer only from transcripts. For meeting notes separate decisions, action items, owners and deadlines. Mark missing details.",
        prompt(s, c, transcripts),
    )


async def report(s: State, c: Context, agent: str) -> str:
    body = "\n\n".join(s["outputs"]) or c.history
    reuse = bool(set(s.get("done", [])) & {"data", "documents", "web", "vision"})
    if c.model and not reuse:
        body = await c.model.ask(
            "Draft a concise Markdown report with executive summary, findings, recommendations and limitations. Use only supplied evidence. Retain citations and distinguish proposals from facts.",
            prompt(s, c, body[:35000]),
        )
    elif not body:
        raise Notice("Analyze a file or provide previous findings first.")
    if c.partial:
        body = (
            "> Partial report. Review any incomplete sections before sharing.\n\n"
            + body
        )
    md = (
        await c.tool("generate_report", title="Orqentra analysis", body=clean(body))
    )["markdown"]
    c.downloads["analysis.md"] = md.encode()
    return (
        md
        if (c.model and not reuse) or not s["outputs"]
        else "Markdown report ready to download."
    )
