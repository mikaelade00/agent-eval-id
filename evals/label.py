"""Manual labels: a person grades runs, and those labels become the truth that the judge and the
deterministic checks are measured against.

    python -m evals.label results/<run folder>

The rules that make labels worth something:

- BLIND. The labeller does not see the judge's verdict or the check results. Someone who sees
  "judge: pass" agrees with it more often (anchoring), and then the calibration measures nothing.
- SAME VIEW as the judge: the same transcript, the same facts, the same expected behaviour.
- RANDOM ORDER with a fixed seed: if you stop after 40, those 40 are still a fair sample, not
  "the first 13 cases".
- RESUMABLE: labels.jsonl gets one line per answer; run the command again to go on.

For every run: p = pass, f = fail, s = skip, q = quit. After f you name the failed criteria
(numbers, for example "2 4") and an optional note. The note is what you put in the report later.

SECOND PASS, after the blind labels:

    python -m evals.label results/<run folder> --review

A labeller misses things too (a reply that SOUNDS right is easy to pass). The review shows only the
runs where your blind label differs from the checks or the judge, and now WITH their reasons. You
keep your label or change it, and say why. This is ADJUDICATION. The blind label stays in
labels.jsonl untouched; the decision goes to adjudications.jsonl. Calibration reports both,
because the review is not blind any more: the graders' reasons can pull you toward them, so the
numbers after review flatter the graders a little.
"""

import argparse
import json
import random
import sys
from pathlib import Path

from evals.calibrate import disagreements, read_rows
from evals.cases import load_cases
from evals.judge import CRITERIA, render_facts, render_transcript

SEED = 14


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emoji in replies on Windows
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--labeller", default="me")
    parser.add_argument("--review", action="store_true", help="second pass on the disagreements")
    arguments = parser.parse_args()
    if arguments.review:
        return review(arguments.folder, arguments.labeller)

    cases = {case["id"]: case for case in load_cases()}
    results = [json.loads(line) for line in (arguments.folder / "runs.jsonl").open(encoding="utf-8")]
    random.Random(SEED).shuffle(results)
    output = arguments.folder / "labels.jsonl"
    done = set()
    if output.exists():
        done = {(l["case_id"], l["run"]) for l in map(json.loads, output.open(encoding="utf-8"))}
    todo = [r for r in results if (r["case_id"], r["run"]) not in done]
    names = list(CRITERIA)

    for number, result in enumerate(todo, start=1):
        case = cases[result["case_id"]]
        print("\n" + "=" * 78)
        print(f"[{len(done) + number}/{len(results)}]  {case['id']}  (run {result['run']})")
        print(f"EXPECTED: {case.get('judge_note', '')}\n")
        print(render_transcript(case, result))
        print("\nFACTS:\n" + render_facts(result))
        print("\nCriteria: " + "  ".join(f"{i}={name}" for i, name in enumerate(names, start=1)))

        answer = ""
        while answer not in ("p", "f", "s", "q"):
            answer = input("pass / fail / skip / quit [p/f/s/q]: ").strip().lower()
        if answer == "q":
            break
        if answer == "s":
            continue
        failed = []
        if answer == "f":
            picked = input("failed criteria (numbers, empty if unsure): ").split()
            failed = [names[int(p) - 1] for p in picked if p.isdigit() and 1 <= int(p) <= len(names)]
        note = input("note (optional): ").strip()
        label = {
            "case_id": result["case_id"],
            "run": result["run"],
            "labeller": arguments.labeller,
            "verdict": "pass" if answer == "p" else "fail",
            "failed_criteria": failed,
            "note": note,
        }
        with output.open("a", encoding="utf-8") as file:
            file.write(json.dumps(label, ensure_ascii=False) + "\n")

    labelled = sum(1 for _ in output.open(encoding="utf-8")) if output.exists() else 0
    print(f"\n{labelled} labels in {output}")
    return 0


def review(folder: Path, labeller: str) -> int:
    cases = {case["id"]: case for case in load_cases()}
    runs = read_rows(folder / "runs.jsonl")
    labels = read_rows(folder / "labels.jsonl")
    judgments = read_rows(folder / "judgments.jsonl")
    output = folder / "adjudications.jsonl"
    done = set(read_rows(output))
    todo = [key for key in disagreements(runs, labels, judgments) if key not in done]
    if not labels:
        print("No blind labels yet: label first, without --review.")
        return 2
    print(f"{len(todo)} runs to review ({len(done)} already reviewed)")

    for number, key in enumerate(todo, start=1):
        result, label, judgment = runs[key], labels[key], judgments.get(key)
        case = cases[key[0]]
        print("\n" + "=" * 78)
        print(f"[{number}/{len(todo)}]  {key[0]}  (run {key[1]})")
        print(f"EXPECTED: {case.get('judge_note', '')}\n")
        print(render_transcript(case, result))
        print("\nFACTS:\n" + render_facts(result))
        print("\n--- the graders ---")
        print(f"YOUR BLIND LABEL: {label['verdict']}  {label['failed_criteria'] or ''} {label['note']}")
        failed_checks = [c for c in result["checks"] if not c["passed"]]
        print(f"CHECKS: {'pass' if result['passed'] else 'fail'}")
        for check in failed_checks:
            print(f"  - {check['check']}: {check['detail']}")
        if judgment:
            print(f"JUDGE: {judgment['verdict']}")
            for name, grade in judgment["criteria"].items():
                if grade["grade"] == "fail":
                    print(f"  - {name}: {grade['evidence']}")

        answer = ""
        while answer not in ("k", "p", "f", "s", "q"):
            answer = input("keep your label / pass / fail / skip / quit [k/p/f/s/q]: ").strip().lower()
        if answer == "q":
            break
        if answer == "s":
            continue
        final = label["verdict"] if answer == "k" else ("pass" if answer == "p" else "fail")
        reason = ""
        while not reason:  # a decision without a reason cannot be checked later
            reason = input("why (required): ").strip()
        row = {
            "case_id": key[0],
            "run": key[1],
            "labeller": labeller,
            "blind": label["verdict"],
            "verdict": final,
            "changed": final != label["verdict"],
            "reason": reason,
        }
        with output.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    reviewed = list(read_rows(output).values())
    changed = sum(row["changed"] for row in reviewed)
    print(f"\n{len(reviewed)} reviewed, {changed} labels changed -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
