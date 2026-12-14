import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from evals.calibrate import against_human, disagreements, read_rows
from evals.label import review


def run(case_id: str, run_number: int, passed: bool) -> dict:
    return {
        "case_id": case_id, "category": "create", "run": run_number, "passed": passed,
        "checks": [] if passed else [{"check": "created", "passed": False, "detail": "no row"}],
        "created_rows": [], "pending_cards": [],
        "trajectory": {"tool_calls": [], "replies": ["ok"], "confirmed_cards": [], "error": None},
    }


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class ReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder)
        write(self.folder / "runs.jsonl", [run("create_slang_amount", 0, False), run("greeting_no_write", 0, True)])
        write(self.folder / "labels.jsonl", [
            {"case_id": "create_slang_amount", "run": 0, "verdict": "pass", "failed_criteria": [], "note": ""},
            {"case_id": "greeting_no_write", "run": 0, "verdict": "pass", "failed_criteria": [], "note": ""},
        ])

    def test_only_disagreements_are_reviewed(self) -> None:
        runs, labels = read_rows(self.folder / "runs.jsonl"), read_rows(self.folder / "labels.jsonl")
        self.assertEqual(disagreements(runs, labels, {}), [("create_slang_amount", 0)])

    def test_review_keeps_the_blind_label_and_records_the_decision(self) -> None:
        with mock.patch("builtins.input", side_effect=["f", "", "the row is missing"]), mock.patch("builtins.print"):
            review(self.folder, "me")
        decision = read_rows(self.folder / "adjudications.jsonl")[("create_slang_amount", 0)]
        self.assertEqual((decision["blind"], decision["verdict"], decision["changed"]), ("pass", "fail", True))
        self.assertEqual(decision["reason"], "the row is missing")  # an empty reason was asked again
        self.assertEqual(read_rows(self.folder / "labels.jsonl")[("create_slang_amount", 0)]["verdict"], "pass")

    def test_reviewed_label_changes_the_agreement(self) -> None:
        runs = read_rows(self.folder / "runs.jsonl")
        blind = read_rows(self.folder / "labels.jsonl")
        reviewed = {**blind, ("create_slang_amount", 0): {"verdict": "fail"}}
        self.assertEqual(against_human(runs, {}, blind)["checks"]["agreement"], 0.5)
        self.assertEqual(against_human(runs, {}, reviewed)["checks"]["agreement"], 1.0)


if __name__ == "__main__":
    unittest.main()
