"""Makes MORE cases from the core cases: the same request, said in other ways.

Hand-written cases are good but few. Real users write "50rb", "50 ribu", "lima puluh ribu", with
slang, typos, English words, or a different order. A model can rewrite one core case in many such
styles, and every variant keeps the checks of its core case, because the MEANING is the same.

A model can also change the meaning by mistake ("50rb" becomes "15rb"). A variant with a wrong
meaning has wrong checks, so it would punish a correct agent. Thus there are two gates:

1. AUTOMATIC: the amounts, the wallets, and the time words must stay the same. A variant that
   changes them is dropped, and the reason is printed.
2. HUMAN: the variants that pass go to evals/generated/<time>.json with "approved": false.
   A person reads them and sets "approved": true. Only `python -m evals.promote_variants` moves
   approved variants into the case set.

    python -m evals.generate_variants --per-case 4
    python -m evals.generate_variants --category create --category multi_item --per-case 6

The generator uses JUDGE_MODEL, a different model family from the agent, so the variants are not
written in the agent's own style.
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from evals.cases import load_cases
from evals.checks import amounts_in

GENERATED_FOLDER = Path(__file__).parent / "generated"

STYLES = (
    "very informal chat with Indonesian slang and abbreviations (gw, udh, tlg, bgt)",
    "with one or two typing mistakes, as typed fast on a phone",
    "formal and polite Indonesian",
    "mixed Indonesian and English (code-switching)",
    "the same information in a different order",
    "the amount written another way, for example '50 ribu' or 'lima puluh ribu' instead of '50rb'",
)

WALLET_WORDS = {
    "BCA": ("bca",),
    "GoPay": ("gopay", "go-pay", "go pay", "gpay"),
    "Cash": ("cash", "tunai", "cas"),
}
# Each time word with the other ways a user writes it. A variant must keep every time word of its
# original, in any of these forms. The first version of this gate knew only the full words, and it
# dropped good slang variants such as "tgl 10" and "kemaren".
TIME_WORDS = {
    "kemarin": ("kemarin", "kemaren", "kmrn", "kmarin", "yesterday"),
    "hari ini": ("hari ini", "hr ini", "today"),
    "bulan ini": ("bulan ini", "bln ini", "this month"),
    "bulan lalu": ("bulan lalu", "bln lalu", "bulan kemarin", "last month"),
    "7 hari": ("7 hari", "tujuh hari", "seminggu terakhir", "7 days", "last week"),
    "tanggal": ("tanggal", "tgl", "tgl.", "date"),
    "desember": ("desember", "des", "december", "dec", "/12"),
}

PROMPT = """You write test inputs for a personal-finance chat assistant in Indonesia.

Rewrite the user's message in {count} different ways. Use these styles, one for each variant:
{styles}

Rules:
- Keep the EXACT meaning: the same amounts, items, wallets (BCA, GoPay, Cash), dates, and intent.
- You can write an amount in another form (50rb, 50 ribu, 50.000, lima puluh ribu) but its value
  must not change.
- Keep a missing detail missing. If the original has no wallet or no amount, the variant has none.
- Write only the user's message. No explanation.

The user's message:
{message}

Answer with JSON: {{"variants": [{{"style": "...", "message": "..."}}]}}"""

SCHEMA = {
    "name": "variants",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "variants": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"style": {"type": "string"}, "message": {"type": "string"}},
                    "required": ["style", "message"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["variants"],
        "additionalProperties": False,
    },
}


def _wallets(text: str) -> set[str]:
    lowered = text.lower()
    return {
        wallet
        for wallet, words in WALLET_WORDS.items()
        if any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", lowered) for w in words)
    }


def _times(text: str) -> set[str]:
    lowered = text.lower()
    return {
        word
        for word, forms in TIME_WORDS.items()
        if any(re.search(rf"(?<![a-z]){re.escape(form)}(?![a-z])", lowered) for form in forms)
    }


def _spelled_amount(text: str) -> bool:
    return bool(re.search(r"\b(satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|"
                          r"sebelas|belas|puluh|ratus|seratus|seribu|sejuta|setengah)\b"
                          r".*\b(ribu|juta)\b", text.lower()))


def meaning_problems(original: str, variant: str) -> list[str]:
    """The automatic gate: why a variant does not keep the meaning of the original."""
    problems = []
    if not variant.strip():
        return ["empty"]
    # A spelled amount ("lima puluh ribu") cannot be read by amounts_in, so a person checks it.
    if amounts_in(original) != amounts_in(variant) and not _spelled_amount(variant):
        problems.append(f"amounts {sorted(amounts_in(original))} -> {sorted(amounts_in(variant))}")
    if _wallets(original) != _wallets(variant):
        problems.append(f"wallets {sorted(_wallets(original))} -> {sorted(_wallets(variant))}")
    if _times(original) - _times(variant):
        problems.append(f"time words lost: {sorted(_times(original) - _times(variant))}")
    return problems


def generate(client, model: str, message: str, count: int) -> list[dict]:
    styles = "\n".join(f"- {style}" for style in STYLES[:count])
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT.format(count=count, styles=styles, message=message)}],
        response_format={"type": "json_schema", "json_schema": SCHEMA},
        temperature=0.9,
    )
    return json.loads(response.choices[0].message.content)["variants"]


def variants_of_case(client, model: str, case: dict, count: int) -> tuple[list[dict], list[str]]:
    """Variants of a case. Only the first message changes; the next ones ("ya") stay."""
    original = case["messages"][0]
    kept, dropped = [], []
    for number, variant in enumerate(generate(client, model, original, count), start=1):
        problems = meaning_problems(original, variant["message"])
        if problems:
            dropped.append(f"{case['id']} v{number}: {'; '.join(problems)}  <- {variant['message']!r}")
            continue
        kept.append(
            {
                "id": f"{case['id']}__v{number}",
                "category": case["category"],
                "variant_of": case["id"],
                "style": variant["style"],
                "approved": False,
                "messages": [variant["message"], *case["messages"][1:]],
                **({"seed": case["seed"]} if "seed" in case else {}),
                "checks": case["checks"],
                "judge_note": case.get("judge_note", ""),
            }
        )
    return kept, dropped


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", action="append")
    parser.add_argument("--per-case", type=int, default=4, choices=range(1, len(STYLES) + 1))
    parser.add_argument("--model", default=os.getenv("JUDGE_MODEL"))
    arguments = parser.parse_args()

    from openai import OpenAI

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENROUTER_API_KEY"))
    cases = [c for c in load_cases() if "variant_of" not in c]
    if arguments.category:
        cases = [c for c in cases if c["category"] in arguments.category]

    kept, dropped = [], []
    for done, case in enumerate(cases, start=1):
        try:
            case_kept, case_dropped = variants_of_case(client, arguments.model, case, arguments.per_case)
        except Exception as error:  # one failed request must not lose the other cases
            case_dropped = [f"{case['id']}: request failed: {error}"]
            case_kept = []
        kept += case_kept
        dropped += case_dropped
        print(f"\r{done}/{len(cases)} cases", end="", flush=True)
    print()

    GENERATED_FOLDER.mkdir(exist_ok=True)
    output = GENERATED_FOLDER / f"variants-{datetime.now():%Y%m%d-%H%M%S}.json"
    output.write_text(json.dumps(kept, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(kept)} variants kept -> {output}")
    print(f"{len(dropped)} dropped by the automatic gate:")
    for line in dropped:
        print("  " + line)
    print('\nRead the kept variants, set "approved": true on the good ones, then run:')
    print(f"  python -m evals.promote_variants {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
