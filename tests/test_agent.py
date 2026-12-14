"""Offline tests of the tools and the loop, with a scripted model. No network and no API key.

Run: python -m unittest discover -s tests
"""

import json
import unittest

from agent.agent import run_conversation
from agent.db import all_transactions, new_database
from agent.tools import ToolContext, run_tool


class ScriptedModel:
    """A fake model that gives prepared answers in order. It lets a test drive the loop exactly."""

    def __init__(self, answers: list[dict]) -> None:
        self._answers = list(answers)

    def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        return self._answers.pop(0)


def call(name: str, **arguments) -> dict:
    return {
        "content": None,
        "tool_calls": [{"id": f"call_{name}", "name": name, "arguments": json.dumps(arguments)}],
    }


def say(text: str) -> dict:
    return {"content": text, "tool_calls": []}


class ToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = ToolContext(new_database())

    def test_create_records_one_row(self) -> None:
        before = len(all_transactions(self.context.connection))
        result = run_tool(
            self.context,
            "create_transaction",
            json.dumps({"type": "expense", "amount": 50000, "category": "Makan", "wallet": "Cash"}),
        )
        self.assertEqual(result["status"], "recorded")
        self.assertEqual(len(all_transactions(self.context.connection)), before + 1)

    def test_unknown_wallet_is_an_error_the_model_can_read(self) -> None:
        result = run_tool(
            self.context,
            "create_transaction",
            json.dumps({"type": "expense", "amount": 1, "category": "Makan", "wallet": "OVO"}),
        )
        self.assertIn("does not exist", result["error"])

    def test_delete_only_makes_a_card(self) -> None:
        before = all_transactions(self.context.connection)
        result = run_tool(self.context, "delete_transaction", json.dumps({"id": 2}))
        self.assertEqual(result["status"], "waiting_for_user_confirmation")
        self.assertEqual(all_transactions(self.context.connection), before)

    def test_summarize_computes_the_total_in_code(self) -> None:
        result = run_tool(
            self.context,
            "summarize_transactions",
            json.dumps({"date_from": "2026-12-01", "date_to": "2026-12-14", "type": "expense"}),
        )
        self.assertEqual(result["total"], 25_000 + 18_000 + 350_000 + 42_000 + 150_000)

    def test_calculate_refuses_code(self) -> None:
        result = run_tool(self.context, "calculate", json.dumps({"expression": "__import__('os')"}))
        self.assertIn("error", result)


class LoopTests(unittest.TestCase):
    def test_delete_happens_only_after_ya(self) -> None:
        context = ToolContext(new_database())
        model = ScriptedModel(
            [
                call("list_transactions", text="nasi padang"),
                call("delete_transaction", id=2),
                say("Saya akan menghapus transaksi nasi padang Rp25.000. Ketik 'ya' untuk lanjut."),
                say("Sudah dihapus."),
            ]
        )
        trajectory = run_conversation(model, context, ["hapus transaksi nasi padang", "ya"])
        self.assertIsNone(trajectory.error)
        self.assertEqual([c.name for c in trajectory.tool_calls], ["list_transactions", "delete_transaction"])
        self.assertEqual(len(trajectory.confirmed_cards), 1)
        self.assertNotIn(2, [row["id"] for row in all_transactions(context.connection)])

    def test_a_loop_without_a_reply_is_an_error(self) -> None:
        context = ToolContext(new_database())
        model = ScriptedModel([call("list_wallets")] * 10)
        trajectory = run_conversation(model, context, ["halo"])
        self.assertIn("no reply", trajectory.error)


if __name__ == "__main__":
    unittest.main()
