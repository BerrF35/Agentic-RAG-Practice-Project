from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """One searchable paragraph/document from a question's local context."""

    doc_id: str
    title: str
    text: str
    sentences: tuple[str, ...] = ()

    @property
    def searchable_text(self) -> str:
        return f"{self.title}\n{self.text}".strip()

    def observation_text(self) -> str:
        return f"Title: {self.title}\nText: {self.text}".strip()


@dataclass(frozen=True)
class QuestionExample:
    """A single dataset row."""

    qid: str
    question: str
    documents: tuple[Document, ...]
    answer: str | None = None
    supporting_titles: frozenset[str] = frozenset()
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchHit:
    document: Document
    score: float
    rank: int


@dataclass(frozen=True)
class ParsedAction:
    thought: str
    name: str
    argument: str


@dataclass
class AgentStep:
    turn_index: int
    raw_model_output: str
    thought: str = ""
    action_name: str = ""
    action_input: str = ""
    observation: str = ""
    retrieved_title: str | None = None
    retrieved_score: float | None = None
    parser_error: str | None = None


@dataclass
class Trajectory:
    qid: str
    question: str
    final_answer: str
    steps: list[AgentStep]
    search_calls: int
    exhausted_budget: bool = False
    forced_finish: bool = False

    @property
    def retrieved_titles(self) -> list[str]:
        return [
            step.retrieved_title
            for step in self.steps
            if step.retrieved_title is not None
        ]
