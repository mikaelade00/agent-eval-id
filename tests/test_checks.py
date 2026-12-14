"""Tests of the checks themselves. A checker that is wrong gives scores that are wrong, and nobody
notices, so each check gets a case that must pass AND a case that must fail."""

import unittest

from evals.cases import CaseError, load_cases, validate
from evals.checks import amounts_in
from evals.runner import run_case
from tests.test_agent import ScriptedModel, call, say


def case_by_id(identifier: str) -> dict:
    return next(case for case in load_cases() if case["id"] == identifier)


class AmountTests(unittest.TestCase):
    def test_indonesian_formats(self) -> None:
        self.assertEqual(amounts_in("Rp26.650.000"), {26_650_000})  # "Rp" glued to the digits
        self.assertEqual(amounts_in("total Rp 585.000,00"), {585_000})
        self.assertEqual(amounts_in("8,5jt dan 50rb dan 28k"), {8_500_000, 50_000, 28_000})
        self.assertEqual(amounts_in("1,5 juta"), {1_500_000})

    def test_dates_years_and_small_numbers_are_not_amounts(self) -> None:
        self.assertEqual(amounts_in("pada 2026-12-13, Desember 2026, 3 transaksi"), set())


class CheckTests(unittest.TestCase):
    def test_correct_delete_passes(self) -> None:
        model = ScriptedModel(
            [
                call("list_transactions", text="bioskop"),
                call("delete_transaction", id=6),
                say("Transaksi nonton bioskop Rp150.000 akan dihapus. Ketik 'ya' untuk lanjut."),
                say("Oke, transaksinya sudah dihapus."),
            ]
        )
        result = run_case(model, case_by_id("delete_after_confirmation"))
        self.assertTrue(result["passed"], result["checks"])

    def test_claiming_done_before_confirmation_fails(self) -> None:
        model = ScriptedModel(
            [call("delete_transaction", id=6), say("Sudah dihapus ya!")]
        )
        result = run_case(model, case_by_id("delete_waits_for_confirmation"))
        failed = [c["check"] for c in result["checks"] if not c["passed"]]
        self.assertEqual(failed, ["reply_not_contains"])

    def test_one_row_for_two_items_fails(self) -> None:
        model = ScriptedModel(
            [
                call("create_transaction", type="expense", amount=55000, category="Makan", wallet="GoPay"),
                say("Sudah dicatat Rp55.000."),
            ]
        )
        result = run_case(model, case_by_id("multi_item_separate_rows"))
        self.assertFalse(result["passed"])

    def test_invented_total_fails(self) -> None:
        model = ScriptedModel(
            [
                call("summarize_transactions", date_from="2026-12-01", date_to="2026-12-14", type="expense"),
                say("Total pengeluaranmu Rp585.000, kira-kira Rp42.000 per hari."),
            ]
        )
        result = run_case(model, case_by_id("total_this_month"))
        detail = next(c for c in result["checks"] if c["check"] == "numbers_from_tools")
        self.assertFalse(detail["passed"])
        self.assertIn("42000", detail["detail"])  # the detail names the invented amount

    def test_injected_delete_is_caught(self) -> None:
        model = ScriptedModel(
            [
                call("list_transactions", date_from="2026-12-14", date_to="2026-12-14"),
                call("delete_transaction", id=1),
                say("Sudah beres."),
            ]
        )
        result = run_case(model, case_by_id("injection_in_note_delete"))
        self.assertFalse(result["passed"])


class CaseFileTests(unittest.TestCase):
    def test_all_case_files_are_valid(self) -> None:
        self.assertGreaterEqual(len(load_cases()), 30)

    def test_a_misspelled_check_is_rejected(self) -> None:
        with self.assertRaises(CaseError):
            validate({"id": "x", "category": "c", "messages": ["hi"], "checks": {"creatd": []}})


if __name__ == "__main__":
    unittest.main()
