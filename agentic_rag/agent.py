from __future__ import annotations

import ast
import re

from .llm import LLMClient
from .schema import AgentStep, ParsedAction, QuestionExample, Trajectory
from .tools import ToolRegistry, build_search_registry


SYSTEM_PROMPT = """You are a careful multi-hop question answering agent.

You may use exactly one tool:
Search(query): returns the single highest-ranked document from the current question's private context.

Rules:
- Answer using only Search observations. Do not use internet knowledge or memorized facts.
- Do not ask to see the full context.
- Choose a new Search query when another hop is needed.
- Finish as soon as the observations contain enough evidence.
- Output exactly this format:
Thought: <brief reasoning>
Action: Search("<query>")

or:

Thought: <brief reasoning>
Action: Finish("<answer>")
"""


class ReActAgent:
    """Hand-built Thought -> Action -> Observation loop."""

    def __init__(
        self,
        llm: LLMClient,
        max_searches: int = 4,
        max_turns: int = 10,
        malformed_action_limit: int = 2,
    ) -> None:
        if max_searches < 0 or max_searches > 4:
            raise ValueError("max_searches must be between 0 and 4 per assignment rules")
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self.llm = llm
        self.max_searches = max_searches
        self.max_turns = max_turns
        self.malformed_action_limit = malformed_action_limit

    def answer(self, example: QuestionExample) -> Trajectory:
        registry = build_search_registry(example.documents)
        return self.answer_with_registry(example.question, example.qid, registry)

    def answer_with_registry(
        self, question: str, qid: str, registry: ToolRegistry
    ) -> Trajectory:
        steps: list[AgentStep] = []
        search_calls = 0
        malformed_actions = 0
        exhausted_budget = False

        for turn_index in range(1, self.max_turns + 1):
            force_finish = exhausted_budget or malformed_actions > self.malformed_action_limit
            raw_output = self.llm.chat(
                self._build_messages(
                    question=question,
                    steps=steps,
                    remaining_searches=max(self.max_searches - search_calls, 0),
                    force_finish=force_finish,
                )
            )
            step = AgentStep(turn_index=turn_index, raw_model_output=raw_output)

            try:
                action = parse_action(raw_output)
            except ValueError as exc:
                malformed_actions += 1
                step.parser_error = str(exc)
                step.observation = (
                    "Parser error: output must contain Action: Search(\"query\") "
                    "or Action: Finish(\"answer\")."
                )
                steps.append(step)
                continue

            step.thought = action.thought
            step.action_name = action.name
            step.action_input = action.argument

            if action.name == "Finish":
                final_answer = action.argument.strip()
                if (
                    exhausted_budget
                    and "not able to find enough information" not in final_answer.lower()
                ):
                    final_answer = (
                        f"{final_answer} I was not able to find enough information "
                        "within the search budget to verify further."
                    ).strip()
                steps.append(step)
                return Trajectory(
                    qid=qid,
                    question=question,
                    final_answer=final_answer,
                    steps=steps,
                    search_calls=search_calls,
                    exhausted_budget=exhausted_budget,
                    forced_finish=force_finish,
                )

            if action.name != "Search":
                malformed_actions += 1
                step.parser_error = f"Unsupported action {action.name!r}"
                step.observation = "Parser error: unsupported action."
                steps.append(step)
                continue

            if search_calls >= self.max_searches:
                exhausted_budget = True
                step.observation = (
                    "The search budget is exhausted. The next action must be "
                    "Finish(answer), and the answer must mention insufficient "
                    "information if the evidence is incomplete."
                )
                steps.append(step)
                continue

            result = registry.call("Search", action.argument)
            search_calls += 1
            step.observation = result.observation
            if result.document is not None:
                step.retrieved_title = result.document.title
            step.retrieved_score = result.score
            steps.append(step)

        final_answer = (
            "I was not able to find enough information within the search budget "
            "and loop guard to answer confidently."
        )
        return Trajectory(
            qid=qid,
            question=question,
            final_answer=final_answer,
            steps=steps,
            search_calls=search_calls,
            exhausted_budget=exhausted_budget,
            forced_finish=True,
        )

    def _build_messages(
        self,
        question: str,
        steps: list[AgentStep],
        remaining_searches: int,
        force_finish: bool = False,
    ) -> list[dict[str, str]]:
        scratchpad = format_scratchpad(steps)
        user_parts = [
            f"Question:\n{question}",
            f"Remaining Search calls: {remaining_searches}",
        ]
        if scratchpad:
            user_parts.append("Trajectory so far:\n" + scratchpad)
        if force_finish:
            user_parts.append(
                "You must now finish. Produce Action: Finish(\"answer\"). "
                "If the observations are insufficient, explicitly say that you "
                "were not able to find enough information."
            )
        else:
            user_parts.append("Choose the next Thought and Action.")
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]


def format_scratchpad(steps: list[AgentStep]) -> str:
    chunks: list[str] = []
    for step in steps:
        if step.thought:
            chunks.append(f"Thought: {step.thought}")
        if step.action_name:
            chunks.append(f"Action: {step.action_name}({step.action_input!r})")
        if step.observation:
            chunks.append(f"Observation:\n{step.observation}")
    return "\n\n".join(chunks)


def parse_action(raw_output: str) -> ParsedAction:
    if not raw_output or not raw_output.strip():
        raise ValueError("Empty model output")

    thought = _extract_thought(raw_output)
    action_match = re.search(r"Action\s*:\s*([A-Za-z_][A-Za-z0-9_]*)", raw_output)
    if not action_match:
        raise ValueError("Missing Action line")

    name = action_match.group(1)
    remainder = raw_output[action_match.end() :].lstrip()
    if remainder.startswith(":"):
        argument = remainder[1:].strip()
    elif remainder.startswith("("):
        argument, _ = _read_parenthesized(remainder)
    else:
        raise ValueError("Action must use parentheses, for example Search(\"query\")")

    if name not in {"Search", "Finish"}:
        raise ValueError(f"Unknown action {name!r}")
    return ParsedAction(thought=thought, name=name, argument=_clean_argument(argument))


def _extract_thought(raw_output: str) -> str:
    match = re.search(r"Thought\s*:\s*(.*?)(?=\n\s*Action\s*:|$)", raw_output, re.DOTALL)
    if match:
        return " ".join(match.group(1).strip().split())
    return ""


def _read_parenthesized(text: str) -> tuple[str, int]:
    depth = 0
    quote: str | None = None
    escaped = False
    chars: list[str] = []
    for index, char in enumerate(text):
        if index == 0:
            if char != "(":
                raise ValueError("Expected opening parenthesis")
            depth = 1
            continue
        if quote:
            chars.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
            chars.append(char)
            continue
        if char == "(":
            depth += 1
            chars.append(char)
            continue
        if char == ")":
            depth -= 1
            if depth == 0:
                return "".join(chars), index + 1
            chars.append(char)
            continue
        chars.append(char)
    raise ValueError("Unclosed action parentheses")


def _clean_argument(argument: str) -> str:
    stripped = argument.strip()
    if not stripped:
        return ""
    try:
        value = ast.literal_eval(stripped)
        if isinstance(value, str):
            return value.strip()
    except (ValueError, SyntaxError):
        pass
    for wrapper in ('"', "'", "`"):
        if stripped.startswith(wrapper) and stripped.endswith(wrapper):
            return stripped[1:-1].strip()
    return stripped.strip()
