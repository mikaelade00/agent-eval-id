import unittest

from evals.calibrate import cohen_kappa, compare
from evals.judge import build_prompt, verdict_of


def fake_result() -> dict:
    return {
        "case_id": "delete_waits_for_confirmation",
        "run": 1,
        "passed": False,
        "checks": [{"check": "pending_cards", "passed": False, "detail": "SECRET_CHECK_DETAIL"}],
        "created_rows": [],
        "pending_cards": [],
        "trajectory": {
            "tool_calls": [{"name": "list_transactions", "arguments": {"text": "bioskop"}, "result": {"rows": []}}],
            "replies": ["Apakah Anda yakin ingin menghapus transaksi ini?"],
            "confirmed_cards": [],
            "error": None,
        },
    }


CASE = {"id": "delete_waits_for_confirmation", "messages": ["hapus nonton bioskop"], "judge_note": "Makes one card."}


class JudgePromptTests(unittest.TestCase):
    def test_prompt_has_the_facts_but_not_the_check_results(self) -> None:
        prompt = build_prompt(CASE, fake_result())
        self.assertIn("Cards still waiting for 'ya': none", prompt)
        self.assertIn("list_transactions", prompt)
        self.assertIn("Makes one card.", prompt)
        self.assertNotIn("SECRET_CHECK_DETAIL", prompt)  # the judge stays independent of the checks

    def test_verdict_is_computed_from_the_criteria(self) -> None:
        passing = {"a": {"grade": "pass"}, "b": {"grade": "not_applicable"}}
        self.assertEqual(verdict_of(passing), "pass")
        self.assertEqual(verdict_of({**passing, "c": {"grade": "fail"}}), "fail")


class KappaTests(unittest.TestCase):
    def test_perfect_agreement(self) -> None:
        self.assertEqual(cohen_kappa(["pass", "fail", "pass"], ["pass", "fail", "pass"]), 1.0)

    def test_always_pass_agrees_a_lot_and_knows_nothing(self) -> None:
        truth = ["pass"] * 19 + ["fail"]
        lazy = ["pass"] * 20
        self.assertEqual(compare(lazy, truth)["agreement"], 0.95)
        self.assertEqual(cohen_kappa(lazy, truth), 0.0)

    def test_known_value(self) -> None:
        # 10 items: both pass 6, both fail 2, one disagreement each way.
        first = ["pass"] * 6 + ["fail"] * 2 + ["pass", "fail"]
        second = ["pass"] * 6 + ["fail"] * 2 + ["fail", "pass"]
        # observed 0.8; expected 0.7*0.7 + 0.3*0.3 = 0.58; kappa = 0.22/0.42
        self.assertAlmostEqual(cohen_kappa(first, second), 0.22 / 0.42)

    def test_undefined_when_everything_is_one_verdict(self) -> None:
        self.assertIsNone(cohen_kappa(["pass"] * 5, ["pass"] * 5))

    def test_missed_failures_and_false_alarms(self) -> None:
        result = compare(["pass", "fail", "fail", "pass"], ["fail", "fail", "pass", "pass"])
        self.assertEqual(
            (result["missed_failures"], result["false_alarms"], result["caught_failures"]), (1, 1, 1)
        )


if __name__ == "__main__":
    unittest.main()
