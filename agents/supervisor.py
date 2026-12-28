import json
import re

from pydantic import BaseModel

from services.model import Notice
from workflows.state import Agent, Context, State


class Plan(BaseModel):
    intent: str
    steps: list[Agent]
    clarification: str


def urls(question: str) -> list[str]:
    # A copied Markdown link may contain the URL twice. Only fetch its target.
    question = re.sub(r"\[[^\]\n]*\]\((https?://[^\s()]+)\)", r" \1 ", question)
    return [u.rstrip(".,)") for u in re.findall(r'https?://[^\s<>"]+', question)]


def web_overview(question: str) -> bool:
    """Treat conversational requests about a link as summaries, not targeted Q&A."""
    text = re.sub(r"https?://\S+", "", question).strip(" [].?!")
    return bool(
        re.search(r"\b(?:summari[sz]e|summary|overview)\b", text, re.I)
        or re.fullmatch(
            r"(?:please\s+)?(?:(?:give|tell) me (?:some |more )?(?:information |details )?about|describe|explain|what is)\s*(?:(?:this|the)\s*)?(?:link|url|website|site|page)?(?: about)?",
            text,
            re.I,
        )
    )


def inline_nlp(instruction: str) -> bool:
    """Match an analysis directive before the colon, never the supplied passage."""
    return bool(
        re.match(
            r"^(?:please\s+)?(?:analy[sz]e|extract|identify|detect|find|classify|"
            r"calculate|compare|perform|tokeni[sz]e|remove|sentiment|keywords?|"
            r"named entities|ner|nlp|text similarity|word frequency)\b",
            instruction.strip(),
            re.I,
        )
        and re.search(
            r"\b(sentiment|keywords?|named entities|ner|nlp|similarity|"
            r"tokeni[sz](?:e|ation)|stopwords?|word frequency)\b",
            instruction,
            re.I,
        )
        and not re.search(
            r"\b(python|sql|code|script|translate|translation|summari[sz]e|web|image|audio)\b",
            instruction,
            re.I,
        )
    )


def wants_search(question: str, mode: str) -> bool:
    """Use the same gate for consent, routing and execution."""
    if mode not in ("auto", "web", "chat") or urls(question):
        return False
    if re.search(
        r"\b(?:do not|don't|without|no)\s+(?:live |web |online )?search", question, re.I
    ):
        return False
    if re.match(
        r"^(?:please )?(?:search (?:the )?(?:web|internet|online|google)|web search|look up online)\b",
        question,
        re.I,
    ):
        return True
    if re.search(
        r"\b(?:translate|sentiment|keywords?|write|code|script|classify|summari[sz]e this|fictional)\b",
        question,
        re.I,
    ):
        return False
    return mode == "web" or bool(
        re.search(
            r"\b(?:news|headlines|current affairs|current events)\b", question, re.I
        )
        and (
            len(question.split()) <= 3
            or re.search(
                r"\b(?:today(?:['’]?s)?|latest|breaking|recent|current|top|yesterday|this week|live|give me|show me)\b",
                question,
                re.I,
            )
        )
    )


async def plan(s: State, c: Context) -> dict:
    q = s["question"]
    kinds = list(dict.fromkeys(c.files.values()))
    if urls(q):
        kinds.append("web")
    intent = q[:120]
    instruction, separator, passage = q.partition(":")
    report_request = q
    if not kinds and wants_search(q, c.mode):
        kinds.append("web")
        steps = ["web"]
    elif c.mode != "auto":
        steps = [c.mode]
    elif (
        set(kinds) == {"data", "documents"}
        and re.search(
            r"\b(dataset|spreadsheet|csv|sales|charts?|plots?|statistics)\b", q, re.I
        )
        and re.search(r"\b(documents?|pdfs?|texts?|files?)\b", q, re.I)
        and re.search(
            r"\b(compare|contrast|summari[sz]e|differences?|changes?)\b", q, re.I
        )
        and not re.search(
            r"\b(code|coding|debug|scripts?|python|sql|programming|function|javascript|nlp|sentiment|translate|ignore|without|skip|only)\b",
            q,
            re.I,
        )
    ):
        # Both inputs and their specialists are explicit. Append a report below.
        steps = ["data", "documents"]
        intent = "Analyze dataset and review documents"
    elif (
        kinds == ["data"]
        and re.search(
            r"\b(charts?|plots?|visualizations?|histograms?|heatmaps?)\b",
            q,
            re.IGNORECASE,
        )
        and not re.search(
            r"\b(code|python|sql|nlp|sentiment|without|no|don't)\b", q, re.IGNORECASE
        )
    ):
        # Explicit charts need no Gemini routing call. Reports are appended below.
        steps = ["data"]
    elif (
        kinds == ["web"]
        and (
            web_overview(q)
            or re.search(
                r"\b(compare|comparison|contrast|differences?)\b",
                q,
                re.I,
            )
        )
        and not re.search(r"\b(code|script|sentiment|translate)\b", q, re.I)
    ):
        steps = ["web"]
    elif not kinds and separator and inline_nlp(instruction):
        # Explicit inline text is sufficient. Keep the passage out of routing
        # decisions, even if it contains words like "report" or "code".
        intent = instruction.strip()[:120]
        if not passage.strip():
            return dict(
                answer="Please add the text to analyze after the colon.",
                steps=[],
                intent=intent,
            )
        report_request = instruction
        steps = ["nlp"]
    elif (
        kinds == ["documents"]
        and len(c.names("documents")) >= 2
        and re.search(r"\b(compare|comparison|contrast|differences?)\b", q, re.I)
        and not re.search(
            r"\b(sentiment|keywords?|nlp|python|sql|code|translation|translate|similarity)\b",
            q,
            re.I,
        )
    ):
        # Comparison has its inputs. Skip the planner's optional format question.
        # The document agent still performs retrieval and grounded generation.
        steps = ["documents"]
    elif c.model:
        p = await c.model.ask(
            "Plan the minimum ordered specialists needed. General questions and greetings use chat. Use coding only for a programming task. Charts, calculations, citations and reports alone do not require coding. Use documents for PDF/TXT comparisons, vision for images, data for spreadsheets and audio for recordings. Only choose web for a URL in this question. Include report last only when explicitly requested. Only ask for missing essential inputs. Never ask for output formatting. Default to a table for comparisons. Otherwise return an empty clarification string. Never execute the task.",
            json.dumps(dict(request=q, files=c.files, history=c.history[-2500:])),
            Plan,
        )
        if p.clarification:
            return dict(answer=p.clarification, steps=[], intent=p.intent)
        steps = p.steps
        intent = p.intent
    else:
        steps = kinds.copy()
        if re.search(
            "sentiment|keywords?|tokeniz|nlp|similarity|entities|frequency", q, re.I
        ):
            steps.append("nlp")
        if not steps:
            steps = [
                "coding" if re.search("python|sql|code|debug", q, re.I) else "chat"
            ]
    if c.mode == "auto" and steps == ["report"] and kinds:
        steps = kinds + steps
    steps = list(dict.fromkeys(steps))
    if c.mode == "auto":
        # A model-suggested report is not consent to another generation.
        steps = [a for a in steps if a != "report"]
        request = re.sub(r"https?://\S+", "", report_request)
        if re.search(r"\breports?\b", request, re.I) and not re.search(
            r"\b(?:no|without|avoid|skip|do not|don't)\b[^.?!]{0,45}\breports?\b",
            request,
            re.I,
        ):
            steps.append("report")
        if not steps:
            steps = kinds or ["chat"]
    if not steps or len(steps) > 6:
        raise Notice("Please narrow the request to between one and six tasks.")
    for a in steps:
        if a in ("vision", "audio", "data", "documents", "web") and a not in kinds:
            return dict(
                answer=f"Please provide a URL or matching input for the {a} agent.",
                steps=[],
                intent=intent,
            )
    c.events.append("Plan • " + " → ".join(steps))
    return dict(steps=steps, intent=intent)
