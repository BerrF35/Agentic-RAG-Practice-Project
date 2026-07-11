from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .retriever import TfidfRetriever
from .schema import Document, SearchHit


@dataclass(frozen=True)
class ToolResult:
    observation: str
    document: Document | None = None
    score: float | None = None


ToolCallable = Callable[[str], ToolResult]


class ToolRegistry:
    """Minimal hand-built registry for named tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolCallable] = {}

    def register(self, name: str, tool: ToolCallable) -> None:
        canonical = name.strip().lower()
        if not canonical:
            raise ValueError("Tool name cannot be empty")
        self._tools[canonical] = tool

    def call(self, name: str, argument: str) -> ToolResult:
        canonical = name.strip().lower()
        if canonical not in self._tools:
            available = ", ".join(sorted(self._tools.keys()))
            raise KeyError(f"Unknown tool {name!r}. Available tools: {available}")
        return self._tools[canonical](argument)

    def names(self) -> list[str]:
        return sorted(self._tools.keys())


def build_search_registry(documents: list[Document] | tuple[Document, ...]) -> ToolRegistry:
    retriever = TfidfRetriever(documents)
    registry = ToolRegistry()

    def search(query: str) -> ToolResult:
        hit: SearchHit = retriever.search(query)
        return ToolResult(
            observation=hit.document.observation_text(),
            document=hit.document,
            score=hit.score,
        )

    registry.register("Search", search)
    return registry
