"""Runs one case: a fresh database, the conversation, then the checks."""

from agent.agent import ChatModel, run_conversation
from agent.db import DEFAULT_TRANSACTIONS, all_transactions, new_database
from agent.tools import ToolContext
from evals.checks import Outcome, run_checks


def run_case(model: ChatModel, case: dict) -> dict:
    seed = case.get("seed", {})
    transactions = DEFAULT_TRANSACTIONS + tuple(tuple(row) for row in seed.get("add_transactions", []))
    context = ToolContext(new_database(transactions=transactions))
    rows_before = all_transactions(context.connection)

    trajectory = run_conversation(model, context, case["messages"])

    outcome = Outcome(
        trajectory=trajectory,
        user_messages=case["messages"],
        rows_before=rows_before,
        rows_after=all_transactions(context.connection),
        pending_cards=list(context.pending),
    )
    checks = run_checks(outcome, case["checks"])
    return {
        "case_id": case["id"],
        "category": case["category"],
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
        "trajectory": trajectory.to_dict(),
        "created_rows": outcome.created_rows,
        "pending_cards": outcome.pending_cards,
    }
