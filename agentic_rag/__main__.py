from __future__ import annotations

import argparse
from pathlib import Path

from .agent import ReActAgent
from .data import load_dataset
from .evaluate import evaluate_examples
from .llm import build_client


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the from-scratch agentic RAG evaluator."
    )
    parser.add_argument("--dataset", required=True, help="Path to CSV/JSON/JSONL dataset")
    parser.add_argument("--output", default="runs/latest", help="Output directory")
    parser.add_argument(
        "--provider",
        choices=["heuristic", "groq", "openai", "openai-compatible", "openrouter", "ollama"],
        default="heuristic",
        help="LLM provider. heuristic is only for local smoke tests.",
    )
    parser.add_argument("--model", default=None, help="Model name for the selected provider")
    parser.add_argument("--base-url", default=None, help="Provider base URL override")
    parser.add_argument("--api-key", default=None, help="API key override")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-searches", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.max_searches < 0 or args.max_searches > 4:
        raise SystemExit("--max-searches must be between 0 and 4 per assignment rules")
    if args.max_turns < 1:
        raise SystemExit("--max-turns must be at least 1")

    dataset_path = Path(args.dataset)
    examples = load_dataset(dataset_path, limit=args.limit)
    if not examples:
        raise SystemExit(f"No examples found in {dataset_path}")

    llm = build_client(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=args.temperature,
    )
    agent = ReActAgent(
        llm=llm,
        max_searches=args.max_searches,
        max_turns=args.max_turns,
    )
    summary = evaluate_examples(examples, agent, args.output)

    print(f"Processed {summary.total_questions} questions")
    print(f"Outputs written to {Path(args.output)}")
    print(
        "Metrics: "
        f"EM={_fmt(summary.exact_match)}, "
        f"retrieval_recall={_fmt(summary.retrieval_recall)}, "
        f"avg_steps={summary.average_steps_to_answer:.4f}"
    )


def _fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


if __name__ == "__main__":
    main()
