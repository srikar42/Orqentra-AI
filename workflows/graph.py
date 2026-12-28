"""Each validation edge consumes exactly one step of the bounded plan."""

from langgraph.graph import END, START, StateGraph

from agents.analysis import data, documents, vision
from agents.specialists import audio, conversation, nlp, report
from agents.supervisor import plan
from safety.checks import audit, clean
from safety.checks import check as screen
from services.model import Notice, TemporaryFailure
from workflows.state import Context, State

HANDLERS = dict(
    chat=conversation,
    coding=conversation,
    data=data,
    vision=vision,
    documents=documents,
    web=documents,
    nlp=nlp,
    audio=audio,
    report=report,
)


async def run(q: str, c: Context) -> State:
    graph = StateGraph(State)

    def check(s):
        question = screen(s["question"])
        c.events.append("Input validated")
        return dict(question=question, done=[], outputs=[])

    async def supervisor(s):
        return await plan(s, c)

    def select(s):
        return s["steps"][0] if s["steps"] else "finish"

    def node(name):
        async def execute(s):
            c.events.append("Agent • " + name)
            # Retain already validated work if a later generation is unavailable.
            charts, downloads, sources = len(c.charts), set(c.downloads), len(c.sources)
            try:
                answer = await HANDLERS[name](s, c, name)
            except TemporaryFailure as exc:
                if not s["outputs"]:
                    raise
                del c.charts[charts:]
                del c.sources[sources:]
                for key in set(c.downloads) - downloads:
                    del c.downloads[key]
                c.partial = True
                c.warnings.append(
                    f"{exc} Could not complete {name}. Earlier results retained."
                )
                c.events.append(f"Skipped • {name} unavailable")
                return dict(
                    outputs=s["outputs"]
                    + [f"**{name.title()}** · Unavailable. This section is incomplete."]
                )
            return dict(outputs=s["outputs"] + [clean(answer)], done=s["done"] + [name])

        return execute

    def validate(s):
        if not isinstance(s["outputs"][-1], str) or not s["outputs"][-1].strip():
            raise Notice("Empty agent response.")
        c.events.append("Result validated")
        return dict(steps=s["steps"][1:])

    def finish(s):
        result = s.get("answer") or "\n\n---\n\n".join(s["outputs"])
        if audit(clean(result)):
            c.events.append("Guardrails AI schema validated")
        c.events.append("Output checked")
        return dict(answer=clean(result))

    graph.add_node("input_check", check)
    graph.add_node("supervisor", supervisor)
    graph.add_node("validate", validate)
    graph.add_node("finish", finish)
    graph.add_edge(START, "input_check")
    graph.add_edge("input_check", "supervisor")
    for name in HANDLERS:
        graph.add_node(name, node(name))
        graph.add_edge(name, "validate")
    for name in ("supervisor", "validate"):
        graph.add_conditional_edges(name, select, [*HANDLERS, "finish"])
    graph.add_edge("finish", END)
    return await graph.compile().ainvoke(
        dict(question=q), config={"recursion_limit": 18}
    )
