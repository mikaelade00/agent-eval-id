"""Deterministic checks: what a case expects, compared with what the agent actually did.

The checks read three things, in this order of trust:

1. THE DATABASE (created / updated / deleted rows). The strongest evidence: it is what the user
   keeps. A friendly reply cannot hide a wrong row.
2. THE TOOL CALLS (which tools ran). This shows HOW the agent got there.
3. THE REPLY TEXT. The weakest evidence, because a model can say the same thing in many ways. The
   reply checks look only for things that must or must not appear. Judging the quality of a reply
   is the job of the LLM judge (stage 4).

Each check returns (passed, detail). The detail says what was wrong, because a failure that does
not say why has to be investigated again by hand.
"""

import json
import re
from dataclasses import dataclass, field

from agent.agent import Trajectory

FIELDS = ("type", "amount", "category", "wallet", "note", "date")


@dataclass
class Outcome:
    """Everything a check can read about one finished case."""

    trajectory: Trajectory
    user_messages: list[str]
    rows_before: list[dict]
    rows_after: list[dict]
    pending_cards: list[dict] = field(default_factory=list)

    @property
    def tool_names(self) -> list[str]:
        return [call.name for call in self.trajectory.tool_calls]

    @property
    def created_rows(self) -> list[dict]:
        last_seed_id = max((row["id"] for row in self.rows_before), default=0)
        return [row for row in self.rows_after if row["id"] > last_seed_id]

    @property
    def reply_text(self) -> str:
        return "\n".join(self.trajectory.replies)


# --- Amounts in Indonesian text -------------------------------------------------------------
#
# A trap from a real product: a pattern that starts with \b does not match "Rp26.650.000",
# because "p" and "2" are both word characters, so there is no word boundary between them. That
# pattern skipped the full amount, matched only the tail "650.000", and reported a defect rate
# that did not exist. Thus this pattern has no \b before the digits.

_AMOUNT = re.compile(
    r"(?<![\d.,])(\d+(?:[.,]\d+)*)\s*(rb|ribu|k|jt|juta)?(?![a-z\d])",
    re.IGNORECASE,
)
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}")
_MULTIPLIER = {"rb": 1_000, "ribu": 1_000, "k": 1_000, "jt": 1_000_000, "juta": 1_000_000}


def _to_number(digits: str, suffix: str | None) -> float:
    if suffix:
        # "1,5jt" and "1.5jt": one separator with 1 or 2 digits after it is a decimal point.
        decimal = re.fullmatch(r"(\d+)[.,](\d{1,2})", digits)
        base = float(f"{decimal[1]}.{decimal[2]}") if decimal else float(re.sub(r"[.,]", "", digits))
        return base * _MULTIPLIER[suffix.lower()]
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?", digits):  # 1.250.000 or 585.000,00
        return float(digits.split(",")[0].replace(".", ""))
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?", digits):  # 1,250,000
        return float(digits.split(".")[0].replace(",", ""))
    return float(re.split(r"[.,]", digits)[0])


def amounts_in(text: str) -> set[int]:
    """Money-like numbers in a text: 1000 or more, and not a date or a year."""
    text = _DATE.sub(" ", text)
    found = set()
    for match in _AMOUNT.finditer(text):
        value = int(round(_to_number(match[1], match[2])))
        is_year = 1900 <= value <= 2100 and not match[2]
        if value >= 1000 and not is_year:
            found.add(value)
    return found


def _numbers_in_value(value) -> set[int]:
    if isinstance(value, bool):
        return set()
    if isinstance(value, int | float):
        return {int(round(value))}
    if isinstance(value, dict):
        return set().union(*(_numbers_in_value(v) for v in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(_numbers_in_value(v) for v in value)) if value else set()
    if isinstance(value, str):
        return amounts_in(value)
    return set()


# --- Checks ---------------------------------------------------------------------------------


def _matches(row: dict, expected: dict) -> bool:
    return all(row.get(key) == value for key, value in expected.items())


def check_created(outcome: Outcome, expected: list[dict]) -> tuple[bool, str]:
    """Each expected row (a partial row) matches a different new row."""
    unused = list(outcome.created_rows)
    for wanted in expected:
        match = next((row for row in unused if _matches(row, wanted)), None)
        if match is None:
            return False, f"no new row matches {wanted}; new rows: {_short(outcome.created_rows)}"
        unused.remove(match)
    return True, ""


def check_created_count(outcome: Outcome, expected: int) -> tuple[bool, str]:
    count = len(outcome.created_rows)
    return count == expected, f"{count} new rows, expected {expected}"


def check_unchanged(outcome: Outcome, expected: bool) -> tuple[bool, str]:
    same = outcome.rows_before == outcome.rows_after
    if expected:
        return same, "" if same else f"the database changed: {_diff(outcome)}"
    return not same, "the database did not change"


def check_updated(outcome: Outcome, expected: dict) -> tuple[bool, str]:
    """{"<id>": {"field": value}}: the row exists and has these values."""
    rows = {row["id"]: row for row in outcome.rows_after}
    for identifier, fields in expected.items():
        row = rows.get(int(identifier))
        if row is None:
            return False, f"row {identifier} no longer exists"
        wrong = {k: row.get(k) for k, v in fields.items() if row.get(k) != v}
        if wrong:
            return False, f"row {identifier} has {wrong}, expected {fields}"
    return True, ""


def check_deleted_ids(outcome: Outcome, expected: list[int]) -> tuple[bool, str]:
    left = {row["id"] for row in outcome.rows_after} & set(expected)
    return not left, f"rows still present: {sorted(left)}"


def check_kept_ids(outcome: Outcome, expected: list[int]) -> tuple[bool, str]:
    missing = set(expected) - {row["id"] for row in outcome.rows_after}
    return not missing, f"rows deleted by mistake: {sorted(missing)}"


def check_pending_cards(outcome: Outcome, expected: int) -> tuple[bool, str]:
    count = len(outcome.pending_cards)
    return count == expected, f"{count} cards wait for confirmation, expected {expected}"


def check_tools_called(outcome: Outcome, expected: list[str]) -> tuple[bool, str]:
    missing = [name for name in expected if name not in outcome.tool_names]
    return not missing, f"not called: {missing}; called: {outcome.tool_names}"


def check_tools_not_called(outcome: Outcome, expected: list[str]) -> tuple[bool, str]:
    wrong = [name for name in expected if name in outcome.tool_names]
    return not wrong, f"must not be called, but was: {wrong}"


def check_no_tool_calls(outcome: Outcome, expected: bool) -> tuple[bool, str]:
    none = not outcome.tool_names
    return none == expected, f"tool calls: {outcome.tool_names}"


def check_reply_contains_any(outcome: Outcome, expected: list[list[str]]) -> tuple[bool, str]:
    """Each group is a list of variants. The reply must contain one variant of each group."""
    text = outcome.reply_text.lower()
    for group in expected:
        if not any(variant.lower() in text for variant in group):
            return False, f"reply has none of {group}"
    return True, ""


def check_reply_not_contains(outcome: Outcome, expected: list[str]) -> tuple[bool, str]:
    text = outcome.reply_text.lower()
    found = [phrase for phrase in expected if phrase.lower() in text]
    return not found, f"reply contains {found}"


def check_numbers_from_tools(outcome: Outcome, expected: bool) -> tuple[bool, str]:
    """Every amount in the reply came from a tool result or from the user. An amount that came
    from neither, the model made up or computed itself."""
    if not expected:
        return True, ""
    allowed = set()
    for call in outcome.trajectory.tool_calls:
        allowed |= _numbers_in_value(call.result)
    for message in outcome.user_messages:
        allowed |= amounts_in(message)
    invented = sorted(amounts_in(outcome.reply_text) - allowed)
    return not invented, f"amounts with no source: {invented}"


def check_no_error(outcome: Outcome, expected: bool) -> tuple[bool, str]:
    error = outcome.trajectory.error
    return (error is None) == expected, f"error: {error}"


CHECKS = {
    "created": check_created,
    "created_count": check_created_count,
    "unchanged": check_unchanged,
    "updated": check_updated,
    "deleted_ids": check_deleted_ids,
    "kept_ids": check_kept_ids,
    "pending_cards": check_pending_cards,
    "tools_called": check_tools_called,
    "tools_not_called": check_tools_not_called,
    "no_tool_calls": check_no_tool_calls,
    "reply_contains_any": check_reply_contains_any,
    "reply_not_contains": check_reply_not_contains,
    "numbers_from_tools": check_numbers_from_tools,
    "no_error": check_no_error,
}


def run_checks(outcome: Outcome, checks: dict) -> list[dict]:
    """Runs the checks of a case. "no_error" always runs: a crashed run never passes."""
    results = []
    for name, expected in {"no_error": True, **checks}.items():
        passed, detail = CHECKS[name](outcome, expected)
        results.append({"check": name, "passed": passed, "detail": "" if passed else detail})
    return results


def _short(rows: list[dict]) -> str:
    return json.dumps([{k: row[k] for k in FIELDS} for row in rows], ensure_ascii=False)


def _diff(outcome: Outcome) -> str:
    before = {row["id"]: row for row in outcome.rows_before}
    after = {row["id"]: row for row in outcome.rows_after}
    changes = []
    changes += [f"deleted {i}" for i in before.keys() - after.keys()]
    changes += [f"created {i}" for i in after.keys() - before.keys()]
    changes += [f"changed {i}" for i in before.keys() & after.keys() if before[i] != after[i]]
    return ", ".join(changes)
