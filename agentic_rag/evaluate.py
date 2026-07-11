from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from .agent import ReActAgent
from .schema import QuestionExample, Trajectory
from .text import normalize_answer, normalize_title


@dataclass(frozen=True)
class EvaluationSummary:
    total_questions: int
    answer_count: int
    exact_match: float | None
    retrieval_recall: float | None
    average_steps_to_answer: float
    incorrect_count: int
    premature_stop_fraction: float | None
    reasoning_failure_fraction: float | None


def evaluate_examples(
    examples: list[QuestionExample],
    agent: ReActAgent,
    output_dir: str | Path,
) -> EvaluationSummary:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    trajectories: list[Trajectory] = []
    rows: list[dict[str, str | int | float | bool]] = []

    for example in examples:
        trajectory = agent.answer(example)
        trajectories.append(trajectory)
        retrieved_norm = {normalize_title(title) for title in trajectory.retrieved_titles}
        gold_norm = {normalize_title(title) for title in example.supporting_titles}
        retrieved_gold = bool(gold_norm and retrieved_norm.intersection(gold_norm))
        has_answer = example.answer is not None
        exact = (
            normalize_answer(trajectory.final_answer) == normalize_answer(example.answer)
            if has_answer
            else False
        )
        rows.append(
            {
                "id": example.qid,
                "question": example.question,
                "expected_answer": example.answer or "",
                "predicted_answer": trajectory.final_answer,
                "exact_match": int(exact) if has_answer else "",
                "search_calls": trajectory.search_calls,
                "retrieved_titles": " | ".join(trajectory.retrieved_titles),
                "gold_titles": " | ".join(sorted(example.supporting_titles)),
                "retrieved_gold": int(retrieved_gold) if gold_norm else "",
                "exhausted_budget": int(trajectory.exhausted_budget),
                "forced_finish": int(trajectory.forced_finish),
            }
        )

    summary = _summarize(examples, trajectories, rows)
    write_trajectories(output_path / "trajectories.txt", examples, trajectories)
    write_results_csv(output_path / "results.csv", rows)
    write_metrics(output_path / "metrics.txt", summary)
    write_predictions(output_path / "predictions.jsonl", trajectories)
    return summary


def write_trajectories(
    path: Path, examples: list[QuestionExample], trajectories: list[Trajectory]
) -> None:
    with path.open("w", encoding="utf-8") as file:
        for index, (example, trajectory) in enumerate(zip(examples, trajectories), start=1):
            file.write("=" * 88 + "\n")
            file.write(f"Question {index} | id={example.qid}\n")
            file.write(f"Question: {example.question}\n")
            if example.answer is not None:
                file.write(f"Expected answer: {example.answer}\n")
            file.write(f"Final answer: {trajectory.final_answer}\n")
            file.write(f"Search calls: {trajectory.search_calls}\n")
            file.write(f"Retrieved titles: {' | '.join(trajectory.retrieved_titles)}\n\n")
            for step in trajectory.steps:
                file.write(f"--- Step {step.turn_index} ---\n")
                file.write("Raw model output:\n")
                file.write(step.raw_model_output.strip() + "\n")
                if step.parser_error:
                    file.write(f"Parser error: {step.parser_error}\n")
                if step.thought:
                    file.write(f"Parsed thought: {step.thought}\n")
                if step.action_name:
                    file.write(
                        f"Parsed action: {step.action_name}({step.action_input!r})\n"
                    )
                if step.retrieved_title is not None:
                    file.write(f"Retrieved title: {step.retrieved_title}\n")
                if step.retrieved_score is not None:
                    file.write(f"Retriever score: {step.retrieved_score:.6f}\n")
                if step.observation:
                    file.write("Observation:\n")
                    file.write(step.observation.strip() + "\n")
                file.write("\n")
            file.write("\n")


def write_results_csv(
    path: Path, rows: list[dict[str, str | int | float | bool]]
) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_metrics(path: Path, summary: EvaluationSummary) -> None:
    lines = [
        f"total_questions: {summary.total_questions}",
        f"answer_count: {summary.answer_count}",
        f"exact_match: {_format_metric(summary.exact_match)}",
        f"retrieval_recall: {_format_metric(summary.retrieval_recall)}",
        f"average_steps_to_answer: {summary.average_steps_to_answer:.4f}",
        f"incorrect_count: {summary.incorrect_count}",
        f"premature_stop_fraction: {_format_metric(summary.premature_stop_fraction)}",
        f"reasoning_failure_fraction: {_format_metric(summary.reasoning_failure_fraction)}",
        "",
        "Definitions:",
        "- exact_match: normalized predicted answer equals normalized gold answer.",
        "- retrieval_recall: at least one gold supporting title was retrieved at any point.",
        "- average_steps_to_answer: average number of Search calls before Finish.",
        "- premature_stop_fraction: incorrect answers with no retrieved gold paragraph.",
        "- reasoning_failure_fraction: incorrect answers after retrieving a gold paragraph.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_predictions(path: Path, trajectories: list[Trajectory]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for trajectory in trajectories:
            file.write(
                json.dumps(
                    {
                        "id": trajectory.qid,
                        "question": trajectory.question,
                        "answer": trajectory.final_answer,
                        "search_calls": trajectory.search_calls,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def _summarize(
    examples: list[QuestionExample],
    trajectories: list[Trajectory],
    rows: list[dict[str, str | int | float | bool]],
) -> EvaluationSummary:
    answer_rows = [row for row in rows if row["exact_match"] != ""]
    exact_match = None
    if answer_rows:
        exact_match = sum(int(row["exact_match"]) for row in answer_rows) / len(answer_rows)

    recall_rows = [row for row in rows if row["retrieved_gold"] != ""]
    retrieval_recall = None
    if recall_rows:
        retrieval_recall = sum(int(row["retrieved_gold"]) for row in recall_rows) / len(
            recall_rows
        )

    average_steps = (
        sum(trajectory.search_calls for trajectory in trajectories) / len(trajectories)
        if trajectories
        else 0.0
    )

    incorrect_rows = [
        row for row in rows if row["exact_match"] != "" and int(row["exact_match"]) == 0
    ]
    premature_stop_fraction = None
    reasoning_failure_fraction = None
    if incorrect_rows:
        no_gold = sum(1 for row in incorrect_rows if int(row["retrieved_gold"] or 0) == 0)
        with_gold = len(incorrect_rows) - no_gold
        premature_stop_fraction = no_gold / len(incorrect_rows)
        reasoning_failure_fraction = with_gold / len(incorrect_rows)

    return EvaluationSummary(
        total_questions=len(examples),
        answer_count=len(answer_rows),
        exact_match=exact_match,
        retrieval_recall=retrieval_recall,
        average_steps_to_answer=average_steps,
        incorrect_count=len(incorrect_rows),
        premature_stop_fraction=premature_stop_fraction,
        reasoning_failure_fraction=reasoning_failure_fraction,
    )


def _format_metric(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"
