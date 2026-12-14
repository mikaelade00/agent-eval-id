"""Pass rates with an honest error bar, and the summary of a whole run.

An LLM is not deterministic, even at temperature 0. "Passed once" and "failed once" say little,
so each case runs several times and the result is a RATE.

A rate from few runs is uncertain: 3 passes out of 3 does not prove 100%. The Wilson score
interval gives the range where the real rate probably is (95% confidence). It works well for small
numbers and for rates near 0% or 100%, where the simple "p ± 1.96·sqrt(p(1-p)/n)" formula gives
nonsense such as a range above 100%.

Wilson counts every run as independent evidence. That is right for ONE case, but not for a group of
cases: the runs of one case are alike (a hard case tends to fail in all its runs), so 10 runs of one
failing case are not 10 pieces of evidence. For a group (a category, or all cases), the CLUSTER
BOOTSTRAP draws the CASES again at random, with replacement, many times, and looks how much the
pass rate moves. A group reports the wider of the two ranges: with few cases the bootstrap alone is
too narrow (one case drawn again and again always gives the same rate).
"""

import math
import random
from collections import defaultdict

BOOTSTRAP_SAMPLES = 10_000


def wilson_interval(passes: int, runs: int, z: float = 1.96) -> tuple[float, float]:
    if runs == 0:
        return 0.0, 1.0
    rate = passes / runs
    denominator = 1 + z * z / runs
    centre = (rate + z * z / (2 * runs)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / runs + z * z / (4 * runs * runs)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def cluster_bootstrap_interval(
    per_case: list[tuple[int, int]], samples: int = BOOTSTRAP_SAMPLES, seed: int = 0
) -> tuple[float, float]:
    """95% range of the pass rate of a group. per_case holds (passes, runs) of each case."""
    if not per_case:
        return 0.0, 1.0
    generator = random.Random(seed)  # a fixed seed: the same results give the same report
    rates = []
    for _ in range(samples):
        drawn = generator.choices(per_case, k=len(per_case))
        rates.append(sum(p for p, _ in drawn) / sum(r for _, r in drawn))
    rates.sort()
    return rates[int(0.025 * samples)], rates[int(0.975 * samples) - 1]


def _rate(passes: int, runs: int) -> dict:
    low, high = wilson_interval(passes, runs)
    return {
        "passes": passes,
        "runs": runs,
        "rate": round(passes / runs, 3) if runs else 0.0,
        "low": round(low, 3),
        "high": round(high, 3),
    }


def _group_rate(per_case: list[tuple[int, int]]) -> dict:
    """A group of cases: the wider of Wilson (runs) and the cluster bootstrap (cases)."""
    rate = _rate(sum(p for p, _ in per_case), sum(r for _, r in per_case))
    boot_low, boot_high = cluster_bootstrap_interval(per_case)
    rate["cases"] = len(per_case)
    rate["wilson"] = [rate["low"], rate["high"]]
    rate["bootstrap"] = [round(boot_low, 3), round(boot_high, 3)]
    rate["low"] = min(rate["low"], rate["bootstrap"][0])
    rate["high"] = max(rate["high"], rate["bootstrap"][1])
    return rate


def summarize(results: list[dict]) -> dict:
    """Groups the results of every run by case, by category, and for all cases."""
    by_case: dict[str, list[bool]] = defaultdict(list)
    category_of: dict[str, str] = {}
    failed_checks: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for result in results:
        by_case[result["case_id"]].append(result["passed"])
        category_of[result["case_id"]] = result["category"]
        for check in result["checks"]:
            if not check["passed"]:
                failed_checks[result["case_id"]][check["check"]] += 1

    cases = {}
    for case_id, outcomes in sorted(by_case.items()):
        cases[case_id] = {
            "category": category_of[case_id],
            **_rate(sum(outcomes), len(outcomes)),
            "failed_checks": dict(failed_checks[case_id]),
        }

    by_category: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for case_id, outcomes in by_case.items():
        by_category[category_of[case_id]].append((sum(outcomes), len(outcomes)))
    categories = {name: _group_rate(per_case) for name, per_case in sorted(by_category.items())}

    every = [(sum(outcomes), len(outcomes)) for outcomes in by_case.values()]
    return {
        "overall": _group_rate(every),
        "categories": categories,
        "cases": cases,
        # Sometimes passes, sometimes fails: the cases that one run cannot judge.
        "flaky": [c for c, s in cases.items() if 0 < s["passes"] < s["runs"]],
        "always_failing": [c for c, s in cases.items() if s["passes"] == 0],
    }
