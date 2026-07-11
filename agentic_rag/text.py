from __future__ import annotations

import re
import string
from collections.abc import Iterable


TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?", re.IGNORECASE)
ARTICLE_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Lowercase tokenization used consistently by documents and queries."""

    return [match.group(0).lower() for match in TOKEN_RE.finditer(text or "")]


def normalize_answer(text: str | None) -> str:
    """HotpotQA-style exact-match normalization."""

    if text is None:
        return ""
    lowered = text.lower()
    no_punctuation = "".join(
        " " if char in string.punctuation else char for char in lowered
    )
    no_articles = ARTICLE_RE.sub(" ", no_punctuation)
    return " ".join(no_articles.split())


def normalize_title(text: str | None) -> str:
    if text is None:
        return ""
    return " ".join(str(text).strip().lower().split())


def flatten_strings(value: object) -> list[str]:
    """Flatten nested sentence values into plain strings."""

    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable) and not isinstance(value, (bytes, bytearray, dict)):
        flattened: list[str] = []
        for item in value:
            flattened.extend(flatten_strings(item))
        return flattened
    return [str(value)]
