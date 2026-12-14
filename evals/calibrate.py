"""Calibration: how far can we trust each grader? Measured against the human labels.

    python -m evals.calibrate results/<run folder>

Three graders are compared with the human:
  checks          the deterministic checks (stage 2)
  judge           the LLM judge (judge.py)
  checks+judge    a run passes only when both pass

For each grader:
- AGREEMENT: how often it gives the same verdict as the human.
- COHEN'S KAPPA: agreement after removing the agreement you get by luck. When 95% of runs pass, a
  grader that always says "pass" agrees 95% of the time and knows nothing; its kappa is 0.
  Rough reading: < 0.4 weak, 0.4-0.6 moderate, 0.6-0.8 good, > 0.8 very good.
- MISSED FAILURES (the human says fail, the grader says pass): the dangerous error, a bug that
  ships. FALSE ALARMS (the grader says fail, the human says pass): costs time, not users.
- The runs where they differ, with the reasons, so you can see WHY: a wrong label, a wrong check,
  or a wrong judge.

Without labels it still compares the judge with the checks: their disagreements are the best runs
to label first.
"""

import argparse
import json
import sys
from pathlib import Path

from evals.statistics import wilson_interval


def cohen_kappa(first: list[str], second: list[str]) -> float | None:
    """Agreement beyond chance between two graders of the same items. None when undefined."""
    if not first or len(first) != len(second):
        return None
    total = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / total
    expected = sum(
        (first.count(value) / total) * (second.count(value) / total) for value in set(first) | set(second)
    )
    if expected == 1:  # both graders gave one and the same verdict to everything: nothing to measure
        return None
    return (observed - expected) / (1 - expected)


def compare(grader: list[str], truth: list[str]) -> dict:
    """Grader against truth, with 'fail' as the thing we want to catch."""
    pairs = list(zip(grader, truth))
    agree = sum(g == t for g, t in pairs)
    low, high = wilson_interval(agree, len(pairs))
    return {
        "n": len(pairs),
        "agreement": agree / len(pairs) if pairs else 0.0,
        "agreement_range": [low, high],
        "kappa": cohen_kappa(grader, truth),
        "caught_failures": sum(g == "fail" and t == "fail" for g, t in pairs),
        "missed_failures": sum(g == "pass" and t == "fail" for g, t in pairs),
        "false_alarms": sum(g == "fail" and t == "pass" for g, t in pairs),
        "true_passes": sum(g == "pass" and t == "pass" for g, t in pairs),
    }


# Kappa from few human "fail" labels is unstable: with 1 fail in 96, changing ONE label moves kappa
# from about 0 to about 0.6. Below this many fails the table carries a warning.
MINIMUM_FAILS_FOR_KAPPA = 10


def read_rows(path: Path) -> dict:
    """A .jsonl file of rows with case_id and run, keyed by (case_id, run). Empty if missing."""
    if not path.exists():
        return {}
    return {(row["case_id"], row["run"]): row for row in map(json.loads, path.open(encoding="utf-8"))}


_read = read_rows


def disagreements(runs: dict, labels: dict, judgments: dict) -> list[tuple]:
    """The labelled runs where the checks or the judge differ from the blind human label."""
    keys = []
    for key in sorted(labels):
        if key not in runs:
            continue
        verdicts = graders(runs[key], judgments.get(key))
        if verdicts["checks"] != labels[key]["verdict"] or verdicts.get("judge", labels[key]["verdict"]) != labels[key]["verdict"]:
            keys.append(key)
    return keys


def against_human(runs: dict, judgments: dict, labels: dict) -> dict:
    """Every grader against one set of human labels ({key: {"verdict": ...}})."""
    labelled = [key for key in labels if key in runs]
    with_judge = [key for key in labelled if key in judgments]
    rows = {}
    for name, keys in {"checks": labelled, "judge": with_judge, "checks+judge": with_judge}.items():
        if keys:
            rows[name] = compare(
                [graders(runs[k], judgments.get(k))[name] for k in keys], [labels[k]["verdict"] for k in keys]
            )
    return rows


def graders(run: dict, judgment: dict | None) -> dict[str, str]:
    checks = "pass" if run["passed"] else "fail"
    verdicts = {"checks": checks}
    if judgment:
        verdicts["judge"] = judgment["verdict"]
        verdicts["checks+judge"] = "pass" if checks == "pass" and judgment["verdict"] == "pass" else "fail"
    return verdicts


def _why(run: dict, judgment: dict | None, label: dict | None) -> str:
    failed_checks = [c["check"] for c in run["checks"] if not c["passed"]]
    parts = [f"checks failed: {failed_checks or '-'}"]
    if judgment:
        parts.append(f"judge failed: {judgment['failed_criteria'] or '-'}; {judgment['summary']}")
    if label:
        parts.append(f"human failed: {label['failed_criteria'] or '-'}; {label['note'] or '-'}")
    return "\n      ".join(parts)


def _print_table(title: str, rows: dict[str, dict]) -> None:
    print(f"\n{title}")
    print(f"  {'grader':<14}{'n':>4}  {'agreement':>18}  {'kappa':>6}  {'caught':>6}  {'missed':>6}  {'false alarm':>11}")
    for name, s in rows.items():
        kappa = "-" if s["kappa"] is None else f"{s['kappa']:.2f}"
        span = f"{s['agreement']:.0%} [{s['agreement_range'][0]:.0%}-{s['agreement_range'][1]:.0%}]"
        print(
            f"  {name:<14}{s['n']:>4}  {span:>18}  {kappa:>6}  {s['caught_failures']:>6}"
            f"  {s['missed_failures']:>6}  {s['false_alarms']:>11}"
        )


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    arguments = parser.parse_args()

    runs = _read(arguments.folder / "runs.jsonl")
    judgments = _read(arguments.folder / "judgments.jsonl")
    labels = _read(arguments.folder / "labels.jsonl")
    report: dict = {}

    both = [key for key in runs if key in judgments]
    if both:
        checks = [graders(runs[k], judgments[k])["checks"] for k in both]
        judge = [graders(runs[k], judgments[k])["judge"] for k in both]
        report["judge_vs_checks"] = compare(judge, checks)
        _print_table("JUDGE vs CHECKS (no human; checks taken as the reference)", {"judge": report["judge_vs_checks"]})
        differ = [k for k in both if graders(runs[k], judgments[k])["checks"] != graders(runs[k], judgments[k])["judge"]]
        print(f"\n  {len(differ)} runs where they differ (label these first):")
        for key in sorted(differ):
            g = graders(runs[key], judgments[key])
            print(f"   {key[0]} run {key[1]}: checks {g['checks']}, judge {g['judge']}")
            print(f"      {_why(runs[key], judgments[key], labels.get(key))}")

    adjudications = _read(arguments.folder / "adjudications.jsonl")
    labelled = [key for key in labels if key in runs]
    if not labelled:
        print("\nNo human labels yet: python -m evals.label " + str(arguments.folder))
    else:
        # The blind labels, and the labels after review: a reviewed run takes its final verdict.
        reviewed = {k: ({"verdict": adjudications[k]["verdict"]} if k in adjudications else labels[k]) for k in labels}
        for title, key, truth in (("BLIND LABELS", "against_blind_labels", labels),
                                  ("LABELS AFTER REVIEW", "against_reviewed_labels", reviewed)):
            if key == "against_reviewed_labels" and not adjudications:
                continue
            fails = sum(truth[k]["verdict"] == "fail" for k in labelled)
            report[key] = {"human_fails": fails, "graders": against_human(runs, judgments, truth)}
            _print_table(f"AGAINST THE HUMAN, {title} ({len(labelled)} runs, human says fail on {fails})",
                         report[key]["graders"])
            if fails < MINIMUM_FAILS_FOR_KAPPA:
                print(f"  ! only {fails} human 'fail' labels: kappa is unstable here (one label can move it a lot)."
                      "\n    Label a run with more failures, for example another model, before trusting kappa.")

        if adjudications:
            changed = [row for row in adjudications.values() if row["changed"]]
            report["review"] = {"reviewed": len(adjudications), "changed": len(changed)}
            print(f"\n  Review: {len(adjudications)} runs looked at again, {len(changed)} labels changed"
                  " (the review is not blind, so the numbers after it flatter the graders a little).")
            for row in changed:
                print(f"   {row['case_id']} run {row['run']}: {row['blind']} -> {row['verdict']}: {row['reason']}")

        todo = [k for k in disagreements(runs, labels, judgments) if k not in adjudications]
        if todo:
            print(f"\n  {len(todo)} runs where a grader and your blind label differ, not reviewed yet:")
            for key in todo:
                verdicts = graders(runs[key], judgments.get(key))
                print(f"   {key[0]} run {key[1]}: you {labels[key]['verdict']}; "
                      + ", ".join(f"{name} {verdict}" for name, verdict in verdicts.items()))
            print(f"  -> python -m evals.label {arguments.folder} --review")

    (arguments.folder / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
