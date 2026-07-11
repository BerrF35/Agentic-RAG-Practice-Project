from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Any

from .schema import Document, QuestionExample
from .text import flatten_strings, normalize_title


QUESTION_KEYS = ("question", "query")
CONTEXT_KEYS = ("context", "contexts", "documents", "docs")
ANSWER_KEYS = ("answer", "final_answer", "gold_answer")
SUPPORTING_KEYS = ("supporting_facts", "supporting_titles", "gold_titles")
ID_KEYS = ("id", "_id", "qid", "question_id")


def load_dataset(path: str | Path, limit: int | None = None) -> list[QuestionExample]:
    """Load JSON, JSONL, CSV, or TSV rows into examples."""

    dataset_path = Path(path)
    rows = _read_rows(dataset_path)
    examples: list[QuestionExample] = []
    for index, row in enumerate(rows):
        example = parse_row(row, index)
        examples.append(example)
        if limit is not None and len(examples) >= limit:
            break
    return examples


def parse_row(row: dict[str, Any], index: int) -> QuestionExample:
    question = _first_present(row, QUESTION_KEYS)
    context = _first_present(row, CONTEXT_KEYS)
    if question is None:
        raise ValueError(f"Row {index} is missing a question column")
    if context is None:
        raise ValueError(f"Row {index} is missing a context/documents column")

    qid = str(_first_present(row, ID_KEYS, default=index))
    answer = _first_present(row, ANSWER_KEYS)
    supporting = _first_present(row, SUPPORTING_KEYS, default=[])
    documents = tuple(parse_context(context, qid))
    supporting_titles = frozenset(parse_supporting_titles(supporting))
    return QuestionExample(
        qid=qid,
        question=str(question),
        documents=documents,
        answer=None if answer is None else str(answer),
        supporting_titles=supporting_titles,
        raw=row,
    )


def parse_context(value: Any, qid: str = "") -> list[Document]:
    parsed = _parse_structured_value(value)
    documents: list[Document] = []

    if isinstance(parsed, dict):
        title_key = _find_key(parsed, "title")
        sentences_key = _find_key(parsed, "sentences")
        if title_key is not None and sentences_key is not None:
            titles = flatten_strings(parsed[title_key])
            sentence_groups = parsed[sentences_key]
            if not isinstance(sentence_groups, (list, tuple)):
                sentence_groups = [sentence_groups]
            for index, title in enumerate(titles):
                content = sentence_groups[index] if index < len(sentence_groups) else ""
                documents.append(_document_from_parts(qid, index, title, content))
            return documents

        iterable = list(parsed.items())
        for index, (title, content) in enumerate(iterable):
            documents.append(_document_from_parts(qid, index, title, content))
        return documents

    if isinstance(parsed, (list, tuple)):
        for index, item in enumerate(parsed):
            documents.append(_document_from_context_item(qid, index, item))
        return documents

    text = str(parsed)
    return [Document(doc_id=f"{qid}:0", title="Document 1", text=text)]


def parse_supporting_titles(value: Any) -> set[str]:
    parsed = _parse_structured_value(value)
    titles: set[str] = set()

    if isinstance(parsed, dict):
        title_keys = [key for key in parsed.keys() if "title" in str(key).lower()]
        if title_keys:
            for key in title_keys:
                val = parsed[key]
                if isinstance(val, (list, tuple, set)):
                    for item in val:
                        titles.add(normalize_title(str(item)))
                else:
                    titles.add(normalize_title(str(val)))
            return {title for title in titles if title}

        for val in parsed.values():
            if isinstance(val, (list, tuple, set)):
                for item in val:
                    titles.add(normalize_title(str(item)))
        return {title for title in titles if title}

    if isinstance(parsed, str):
        return {normalize_title(parsed)} if parsed.strip() else set()

    if isinstance(parsed, (list, tuple, set)):
        for item in parsed:
            item = _parse_structured_value(item)
            if isinstance(item, dict):
                for key in ("title", "doc_title", "document", "name"):
                    if key in item:
                        titles.add(normalize_title(str(item[key])))
                        break
            elif isinstance(item, (list, tuple)) and item:
                titles.add(normalize_title(str(item[0])))
            elif item is not None:
                titles.add(normalize_title(str(item)))
    return {title for title in titles if title}


def _read_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                stripped = line.strip()
                if stripped:
                    rows.append(json.loads(stripped))
        return rows

    if suffix == ".json":
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if isinstance(payload, dict):
            for key in ("data", "examples", "rows"):
                if key in payload and isinstance(payload[key], list):
                    return [dict(row) for row in payload[key]]
            return [payload]
        if isinstance(payload, list):
            return [dict(row) for row in payload]
        raise ValueError(f"Unsupported JSON dataset shape in {path}")

    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            return [dict(row) for row in csv.DictReader(file, delimiter=delimiter)]


    raise ValueError(f"Unsupported dataset file type: {path.suffix}")


def _first_present(
    row: dict[str, Any], keys: tuple[str, ...], default: Any = None
) -> Any:
    lowered = {str(key).lower(): key for key in row.keys()}
    for key in keys:
        actual = lowered.get(key.lower())
        if actual is not None:
            value = row[actual]
            if value != "":
                return value
    return default


def _parse_structured_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return value
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(stripped)
        except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
            continue
    if "array(" in stripped:
        try:
            return _safe_eval_ast(ast.parse(stripped, mode="eval").body)
        except (SyntaxError, ValueError, TypeError):
            pass
    return value


def _safe_eval_ast(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List):
        return [_safe_eval_ast(item) for item in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_safe_eval_ast(item) for item in node.elts)
    if isinstance(node, ast.Dict):
        return {
            _safe_eval_ast(key): _safe_eval_ast(val)
            for key, val in zip(node.keys, node.values)
        }
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == "array" and node.args:
            return _safe_eval_ast(node.args[0])
    if isinstance(node, ast.Name) and node.id == "object":
        return "object"
    raise ValueError(f"Unsupported structured value syntax: {ast.dump(node)}")


def _find_key(mapping: dict[Any, Any], wanted: str) -> Any:
    for key in mapping.keys():
        if str(key).lower() == wanted.lower():
            return key
    return None


def _document_from_context_item(qid: str, index: int, item: Any) -> Document:
    item = _parse_structured_value(item)
    if isinstance(item, dict):
        title = (
            item.get("title")
            or item.get("name")
            or item.get("doc_title")
            or f"Document {index + 1}"
        )
        content = (
            item.get("sentences")
            or item.get("text")
            or item.get("paragraph")
            or item.get("content")
            or ""
        )
        return _document_from_parts(qid, index, title, content)

    if isinstance(item, (list, tuple)):
        if len(item) >= 2:
            title = item[0]
            content = item[1] if len(item) == 2 else item[1:]
            return _document_from_parts(qid, index, title, content)
        if len(item) == 1:
            return _document_from_parts(qid, index, f"Document {index + 1}", item[0])

    return _document_from_parts(qid, index, f"Document {index + 1}", item)


def _document_from_parts(qid: str, index: int, title: Any, content: Any) -> Document:
    sentences = tuple(flatten_strings(content))
    text = " ".join(sentence.strip() for sentence in sentences if sentence.strip())
    if not text:
        text = str(content or "").strip()
    return Document(
        doc_id=f"{qid}:{index}",
        title=str(title).strip() or f"Document {index + 1}",
        text=text,
        sentences=sentences,
    )
