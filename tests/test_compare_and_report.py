import json
import tempfile
import unittest
from pathlib import Path

from evals.compare import compare_folders, paired_bootstrap, sign_test
from evals.report import build


class SignTestTests(unittest.TestCase):
    def test_known_values(self) -> None:
        self.assertEqual(sign_test(0, 0), 1.0)
        self.assertAlmostEqual(sign_test(1, 11), 2 * 13 / 4096)  # P(X <= 1) for 12 fair coin flips, twice
        self.assertEqual(sign_test(5, 4), 1.0)

    def test_an_even_split_is_never_significant(self) -> None:
        self.assertGreater(sign_test(10, 10), 0.5)


class PairedBootstrapTests(unittest.TestCase):
    def test_identical_runs_have_no_difference(self) -> None:
        counts = {"a": (2, 3), "b": (3, 3), "c": (0, 3)}
        self.assertEqual(paired_bootstrap(counts, counts), (0.0, 0.0))

    def test_a_clear_improvement_leaves_out_zero(self) -> None:
        first = {f"case{i}": (0, 3) for i in range(10)} | {f"ok{i}": (3, 3) for i in range(10)}
        second = {case: (3, 3) for case in first}
        low, _ = paired_bootstrap(first, second)
        self.assertGreater(low, 0)


def write_run(folder: Path, model: str, outcomes: dict[str, list[bool]]) -> None:
    folder.mkdir()
    lines = []
    for case_id, passed in outcomes.items():
        for run, ok in enumerate(passed):
            lines.append(json.dumps({
                "case_id": case_id, "category": "create", "passed": ok, "model": model, "run": run,
                "checks": [] if ok else [{"check": "created", "passed": False, "detail": "no row <b>"}],
                "created_rows": [], "pending_cards": [],
                "trajectory": {"tool_calls": [], "replies": ["ok"], "confirmed_cards": [], "error": None},
            }))
    (folder / "runs.jsonl").write_text("\n".join(lines), encoding="utf-8")


class FolderTests(unittest.TestCase):
    def test_compare_and_report_on_two_folders(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            a, b = Path(temporary) / "a", Path(temporary) / "b"
            write_run(a, "model-a", {"create_slang_amount": [True, False], "greeting_no_write": [True, True]})
            write_run(b, "model-b", {"create_slang_amount": [True, True], "greeting_no_write": [True, True]})
            result = compare_folders(a, b)
            self.assertEqual(list(result["b_better"]), ["create_slang_amount"])
            self.assertEqual(result["b_worse"], {})
            page = build([a, b])
            self.assertIn("Paired comparison", page)
            self.assertIn("no row &lt;b&gt;", page)  # text from runs is escaped, never raw HTML


if __name__ == "__main__":
    unittest.main()
