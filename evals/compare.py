"""Paired comparison of two runs on the SAME cases: is model (or prompt) B really better than A?

    python -m evals.compare results/<folder A> results/<folder B>

Comparing two overall scores ("A 91%, B 95%") mixes two kinds of noise: luck in each run, and
which cases happen to be in the set. Both models see the same cases, so we compare them CASE BY
CASE, and the difficulty of each case cancels out.

1. SIGN TEST (the exact McNemar test, on cases). Only the cases where the two differ carry
   information. If B is better on 9 cases and A on 1, chance alone would rarely give such a split
   (p small). If it is 5 against 4, it may well be luck (p large). Cases with the same result on
   both sides, whether good or bad, say nothing about which one is better.
   A case counts as "better" when its pass rate over the runs is higher.
2. PAIRED CLUSTER BOOTSTRAP of the difference: draw the cases again with replacement, compute
   rate(B) - rate(A) on the same drawn cases, 10 000 times. The 95% range says how large the
   improvement is. If the range includes 0, the data does not show a difference.
"""

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

from evals.statistics import BOOTSTRAP_SAMPLES


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided p value: the chance of a split at least this uneven if both are equal."""
    total = wins + losses
    if total == 0:
        return 1.0
    smaller = min(wins, losses)
    tail = sum(math.comb(total, k) for k in range(smaller + 1)) / 2**total
    return min(1.0, 2 * tail)


def paired_bootstrap(
    first: dict[str, tuple[int, int]], second: dict[str, tuple[int, int]], seed: int = 0
) -> tuple[float, float]:
    """95% range of rate(second) - rate(first), drawing the shared cases again."""
    shared = sorted(first.keys() & second.keys())
    generator = random.Random(seed)
    differences = []
    for _ in range(BOOTSTRAP_SAMPLES):
        drawn = generator.choices(shared, k=len(shared))
        rate_first = sum(first[c][0] for c in drawn) / sum(first[c][1] for c in drawn)
        rate_second = sum(second[c][0] for c in drawn) / sum(second[c][1] for c in drawn)
        differences.append(rate_second - rate_first)
    differences.sort()
    return differences[int(0.025 * BOOTSTRAP_SAMPLES)], differences[int(0.975 * BOOTSTRAP_SAMPLES) - 1]


def read_folder(folder: Path) -> tuple[str, dict[str, tuple[int, int]], dict[str, str]]:
    """(model, {case: (passes, runs)}, {case: category})."""
    outcomes: dict[str, list[bool]] = defaultdict(list)
    category = {}
    model = "?"
    for result in map(json.loads, (folder / "runs.jsonl").open(encoding="utf-8")):
        outcomes[result["case_id"]].append(result["passed"])
        category[result["case_id"]] = result["category"]
        model = result.get("model", model)
    return model, {c: (sum(o), len(o)) for c, o in outcomes.items()}, category


def compare_folders(first_folder: Path, second_folder: Path) -> dict:
    first_model, first, category = read_folder(first_folder)
    second_model, second, _ = read_folder(second_folder)
    shared = sorted(first.keys() & second.keys())
    rate = lambda counts, case: counts[case][0] / counts[case][1]  # noqa: E731
    better = [c for c in shared if rate(second, c) > rate(first, c)]
    worse = [c for c in shared if rate(second, c) < rate(first, c)]

    def overall(counts: dict) -> float:
        return sum(counts[c][0] for c in shared) / sum(counts[c][1] for c in shared)

    low, high = paired_bootstrap(first, second)
    return {
        "a": {"folder": str(first_folder), "model": first_model, "rate": overall(first)},
        "b": {"folder": str(second_folder), "model": second_model, "rate": overall(second)},
        "shared_cases": len(shared),
        "only_in_one": sorted(first.keys() ^ second.keys()),
        "difference": overall(second) - overall(first),
        "difference_range": [low, high],
        "b_better": {c: [first[c], second[c]] for c in better},
        "b_worse": {c: [first[c], second[c]] for c in worse},
        "sign_test_p": sign_test(len(better), len(worse)),
        "categories": {c: category[c] for c in better + worse},
    }


def print_comparison(result: dict) -> None:
    a, b = result["a"], result["b"]
    print(f"A  {a['model']:<34} {a['rate']:.1%}   ({a['folder']})")
    print(f"B  {b['model']:<34} {b['rate']:.1%}   ({b['folder']})")
    low, high = result["difference_range"]
    print(f"\nB - A on {result['shared_cases']} shared cases: {result['difference']:+.1%}"
          f"   95% range [{low:+.1%}, {high:+.1%}]")
    print(f"B better on {len(result['b_better'])} cases, worse on {len(result['b_worse'])};"
          f" sign test p = {result['sign_test_p']:.3f}")
    verdict = (
        "a real difference (the range leaves out 0 and p < 0.05)"
        if (low > 0 or high < 0) and result["sign_test_p"] < 0.05
        else "NOT shown: it may be luck. More runs or more cases are needed."
    )
    print(f"-> {verdict}")
    for title, key in (("\nB better (passes A -> B):", "b_better"), ("\nB worse (passes A -> B):", "b_worse")):
        if result[key]:
            print(title)
            for case, (first, second) in result[key].items():
                print(f"  {case:<34} {first[0]}/{first[1]} -> {second[0]}/{second[1]}"
                      f"   ({result['categories'][case]})")
    if result["only_in_one"]:
        print(f"\n(left out, not in both runs: {', '.join(result['only_in_one'])})")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    arguments = parser.parse_args()
    result = compare_folders(arguments.a, arguments.b)
    print_comparison(result)
    (arguments.b / f"comparison-vs-{arguments.a.name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
