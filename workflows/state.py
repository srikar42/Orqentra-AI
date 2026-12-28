from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypedDict

from services.model import Model

Agent = Literal[
    "chat", "documents", "vision", "data", "nlp", "audio", "web", "coding", "report"
]


class State(TypedDict, total=False):
    question: str
    intent: str
    steps: list[Agent]
    done: list[str]
    outputs: list[str]
    answer: str


@dataclass
class Context:
    """Per-turn capabilities kept out of graph snapshots."""

    root: Path
    files: dict[str, str] = field(default_factory=dict)
    history: str = ""
    mode: str = "auto"
    model: Model | None = None
    tool: Callable | None = None
    stream: Callable | None = None
    rag: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    downloads: dict = field(default_factory=dict)
    charts: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    suggestions: str = ""
    partial: bool = False

    def names(self, kind: str) -> list[str]:
        return [n for n, k in self.files.items() if k == kind]
