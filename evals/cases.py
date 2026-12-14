"""Test cases: the file format, and a loader that refuses a malformed case.

One case is one conversation and its checks:

    {
      "id": "create_slang_amount",
      "category": "create",
      "messages": ["catat makan siang 50rb pake gopay"],
      "seed": {"add_transactions": [[type, amount, category, wallet, note, date], ...]},
      "checks": {"created": [{"amount": 50000, "wallet": "GoPay"}], "created_count": 1},
      "judge_note": "What a good answer does, for the LLM judge and for a human reviewer."
    }

`messages` are the user's messages in order. "ya" is the confirmation button.
`seed` is optional: extra rows on top of the default data of `agent/db.py`.
The loader rejects an unknown check name. A typo such as "creatd" would otherwise make a check
that never runs, and a case that always passes is worse than no case.
"""

import json
from pathlib import Path

from evals.checks import CHECKS

CASES_FOLDER = Path(__file__).parent / "cases"
REQUIRED_FIELDS = ("id", "category", "messages", "checks")


class CaseError(ValueError):
    pass


def validate(case: dict) -> None:
    missing = [name for name in REQUIRED_FIELDS if name not in case]
    if missing:
        raise CaseError(f"case {case.get('id', '?')}: missing {missing}")
    if not case["messages"] or not all(isinstance(m, str) for m in case["messages"]):
        raise CaseError(f"case {case['id']}: messages must be a non-empty list of text")
    unknown = sorted(set(case["checks"]) - set(CHECKS))
    if unknown:
        raise CaseError(f"case {case['id']}: unknown checks {unknown}")
    if not case["checks"]:
        raise CaseError(f"case {case['id']}: a case with no checks always passes")


def load_cases(folder: Path = CASES_FOLDER) -> list[dict]:
    """Loads every *.json file in the folder. Each file holds a list of cases."""
    cases: list[dict] = []
    for path in sorted(folder.glob("*.json")):
        for case in json.loads(path.read_text(encoding="utf-8")):
            validate(case)
            case["source"] = path.name
            cases.append(case)
    identifiers = [case["id"] for case in cases]
    duplicates = sorted({i for i in identifiers if identifiers.count(i) > 1})
    if duplicates:
        raise CaseError(f"duplicate case ids: {duplicates}")
    return cases
