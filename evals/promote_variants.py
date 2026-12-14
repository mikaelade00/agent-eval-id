"""Moves the variants that a person approved into the case set (evals/cases/generated.json).

    python -m evals.promote_variants evals/generated/variants-<time>.json

Only "approved": true moves. A variant that is already in the case set is skipped, so the command
can run again on the same file. A variant that does not pass the case validation stops the command
before anything is written.
"""

import json
import sys
from pathlib import Path

from evals.cases import CASES_FOLDER, validate

TARGET = CASES_FOLDER / "generated.json"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    variants = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    approved = [v for v in variants if v.get("approved") is True]

    existing = json.loads(TARGET.read_text(encoding="utf-8")) if TARGET.exists() else []
    known = {case["id"] for case in existing}
    added = []
    for variant in approved:
        if variant["id"] in known:
            continue
        case = {key: value for key, value in variant.items() if key != "approved"}
        validate(case)
        added.append(case)

    TARGET.write_text(json.dumps(existing + added, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(approved)} approved of {len(variants)}; {len(added)} added to {TARGET.name}")
    print(f"{TARGET.name} now has {len(existing) + len(added)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
