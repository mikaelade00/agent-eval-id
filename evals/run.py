"""Runs the cases several times against a real model and reports pass rates.

    python -m evals.run                                   # every case, 3 runs each
    python -m evals.run --runs 5 --concurrency 8
    python -m evals.run --case delete_after_confirmation --runs 10
    python -m evals.run --category injection --model qwen/qwen3.7-flash

Each run writes a folder results/<time>-<model>/ with:
    runs.jsonl     every trajectory, one line for each (case, run), to read a failure in full
    summary.json   pass rates for each case, each category, and all cases
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from agent.agent import OpenRouterModel
from evals.cases import load_cases
from evals.runner import run_case
from evals.statistics import summarize

RESULTS_FOLDER = Path(__file__).parent.parent / "results"


def select_cases(case_ids: list[str] | None, categories: list[str] | None) -> list[dict]:
    cases = load_cases()
    if case_ids:
        cases = [c for c in cases if c["id"] in case_ids]
    if categories:
        cases = [c for c in cases if c["category"] in categories]
    return cases


def run_all(model, cases: list[dict], runs: int, concurrency: int, output) -> list[dict]:
    """Runs every (case, run) pair in parallel. A database is made for each pair, so the pairs
    share nothing and the order in which they finish does not matter."""
    jobs = [(case, index) for case in cases for index in range(runs)]
    results = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(run_case, model, case): (case, index) for case, index in jobs}
        for done, future in enumerate(as_completed(futures), start=1):
            case, index = futures[future]
            result = future.result()
            result.update({"model": model.model, "run": index})
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            results.append(result)
            print(f"\r{done}/{len(jobs)} conversations", end="", flush=True)
    print()
    return results


def print_summary(summary: dict) -> None:
    def line(name: str, rate: dict) -> str:
        return (
            f"{name:<34} {rate['passes']:>3}/{rate['runs']:<3} {rate['rate']:6.0%}"
            f"   [{rate['low']:.0%} - {rate['high']:.0%}]"
        )

    overall = summary["overall"]
    print("\n" + line("ALL CASES", overall))
    print(
        f"{'':<34} {overall['cases']} cases; Wilson [{overall['wilson'][0]:.0%} - {overall['wilson'][1]:.0%}],"
        f" cluster bootstrap [{overall['bootstrap'][0]:.0%} - {overall['bootstrap'][1]:.0%}]"
    )
    print("\nBy category (range: the wider of Wilson and cluster bootstrap):")
    for name, rate in summary["categories"].items():
        print("  " + line(name, rate))
    problem_cases = {
        case_id: stats for case_id, stats in summary["cases"].items() if stats["passes"] < stats["runs"]
    }
    if problem_cases:
        print("\nCases that failed at least once:")
        for case_id, stats in sorted(problem_cases.items(), key=lambda item: item[1]["rate"]):
            checks = ", ".join(f"{name} x{count}" for name, count in stats["failed_checks"].items())
            print(f"  {line(case_id, stats)}   {checks}")
    print(f"\nflaky: {len(summary['flaky'])}   always failing: {len(summary['always_failing'])}")


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", action="append", help="run only this case id (repeatable)")
    parser.add_argument("--category", action="append", help="run only this category (repeatable)")
    parser.add_argument("--model", default=os.getenv("AGENT_MODEL"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=8)
    arguments = parser.parse_args()

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("OPENROUTER_API_KEY is empty. Copy .env.example to .env and fill it in.")
        return 2
    cases = select_cases(arguments.case, arguments.category)
    if not cases:
        print("No case matches the filters.")
        return 2

    model = OpenRouterModel(arguments.model, api_key)
    folder = RESULTS_FOLDER / f"{datetime.now():%Y%m%d-%H%M%S}-{arguments.model.replace('/', '_')}"
    folder.mkdir(parents=True)
    print(f"model {arguments.model}: {len(cases)} cases x {arguments.runs} runs -> {folder}")

    with (folder / "runs.jsonl").open("w", encoding="utf-8") as output:
        results = run_all(model, cases, arguments.runs, arguments.concurrency, output)

    summary = {"model": arguments.model, "runs_per_case": arguments.runs, **summarize(results)}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_summary(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
