"""One self-contained HTML report from one or two run folders (no internet, no libraries).

    python -m evals.report results/<folder A>
    python -m evals.report results/<folder A> results/<folder B>     # with the paired comparison

Writes reports/report-<folder>.html. The report shows: the overall rate with its range, every
category as a dot (the rate) with a line (the 95% range), the paired comparison, the table of
cases, and every failed run with its failed checks, the judge's opinion, and the transcript.
"""

import argparse
import html
import json
import sys
from pathlib import Path

from evals.calibrate import cohen_kappa
from evals.cases import load_cases
from evals.compare import compare_folders
from evals.judge import render_facts, render_transcript
from evals.statistics import summarize

REPORTS_FOLDER = Path(__file__).parent.parent / "reports"
SHAPES = ("circle", "square")  # the second channel next to colour, for colour-blind readers

CSS = """
:root { --surface:#ffffff; --page:#f9f9f9; --ink:#191919; --ink-2:#666666; --grid:#e7e7e7;
  --axis:#c2c2c2; --s1:#257de0; --s2:#f47230; --bad:#dc3c3d; --good:#0aac23; }
@media (prefers-color-scheme: dark) {
  :root { --surface:#191919; --page:#0b0b0b; --ink:#efefef; --ink-2:#9c9c9c; --grid:#303030;
    --axis:#474747; --s1:#338ced; --s2:#e76624; --bad:#eb6263; --good:#0aac23; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink);
  font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 32px 20px 80px; }
h1 { font-size: 26px; margin: 0 0 4px; } h2 { font-size: 19px; margin: 40px 0 10px; }
.sub { color: var(--ink-2); margin: 0 0 24px; }
.card { background: var(--surface); border: 1px solid var(--grid); border-radius: 10px; padding: 18px 20px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
.tile .label { color: var(--ink-2); font-size: 13px; }
.tile .value { font-size: 34px; font-weight: 650; line-height: 1.2; }
.tile .range { color: var(--ink-2); font-size: 13px; }
.swatch { display:inline-block; width:10px; height:10px; margin-right:6px; vertical-align:middle; }
.swatch.circle { border-radius: 50%; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--grid); vertical-align: top; }
th { color: var(--ink-2); font-weight: 600; }
td.num { font-variant-numeric: tabular-nums; white-space: nowrap; }
.fail { color: var(--bad); font-weight: 600; } .pass { color: var(--good); font-weight: 600; }
details { border-bottom: 1px solid var(--grid); padding: 8px 0; }
summary { cursor: pointer; }
pre { white-space: pre-wrap; word-break: break-word; background: var(--page); border: 1px solid var(--grid);
  border-radius: 8px; padding: 10px 12px; font-size: 13px; }
.legend { color: var(--ink-2); font-size: 13px; margin-bottom: 6px; }
.legend span { margin-right: 16px; }
svg text { fill: var(--ink-2); font-size: 12px; }
svg .value { fill: var(--ink); }
.note { color: var(--ink-2); font-size: 13px; }
"""


def _e(text) -> str:
    return html.escape(str(text))


def _read(folder: Path) -> dict:
    runs = [json.loads(line) for line in (folder / "runs.jsonl").open(encoding="utf-8")]
    judgments_file = folder / "judgments.jsonl"
    judgments = {}
    if judgments_file.exists():
        judgments = {(j["case_id"], j["run"]): j for j in map(json.loads, judgments_file.open(encoding="utf-8"))}
    return {
        "folder": folder,
        "model": runs[0].get("model", folder.name) if runs else folder.name,
        "runs": runs,
        "summary": summarize(runs),
        "judgments": judgments,
    }


def _marker(shape: str, x: float, y: float, colour: str, title: str) -> str:
    if shape == "circle":
        mark = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colour}" stroke="var(--surface)" stroke-width="2"/>'
    else:
        mark = (f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" fill="{colour}"'
                f' stroke="var(--surface)" stroke-width="2"/>')
    # The wide transparent hit area makes the tooltip easy to reach.
    return f'<g><title>{_e(title)}</title><rect x="{x - 14:.1f}" y="{y - 9:.1f}" width="28" height="18" fill="transparent"/>{mark}</g>'


def category_chart(datasets: list[dict]) -> str:
    """A dot (rate) and a line (95% range) per category and model, on one 0-100% axis."""
    names = sorted({name for d in datasets for name in d["summary"]["categories"]})
    left, right, row = 130, 70, 22 * len(datasets) + 12
    width, top = 900, 24
    height = top + row * len(names) + 10
    plot = width - left - right
    x = lambda rate: left + rate * plot  # noqa: E731
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Pass rate per category">']
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top - 6}" y2="{height - 6}" stroke="var(--grid)"/>')
        parts.append(f'<text x="{x(tick):.1f}" y="{top - 10}" text-anchor="middle">{tick:.0%}</text>')
    for index, name in enumerate(names):
        y0 = top + index * row + 12
        parts.append(f'<text x="{left - 12}" y="{y0 + 11 * (len(datasets) - 1) + 4:.1f}" text-anchor="end">{_e(name)}</text>')
        for number, data in enumerate(datasets):
            stats = data["summary"]["categories"].get(name)
            if not stats:
                continue
            y = y0 + number * 22
            colour = f"var(--s{number + 1})"
            parts.append(f'<line x1="{x(stats["low"]):.1f}" x2="{x(stats["high"]):.1f}" y1="{y}" y2="{y}"'
                         f' stroke="{colour}" stroke-width="2" stroke-linecap="round"/>')
            title = (f'{data["model"]} - {name}: {stats["passes"]}/{stats["runs"]} = {stats["rate"]:.0%},'
                     f' 95% range {stats["low"]:.0%}-{stats["high"]:.0%}')
            parts.append(_marker(SHAPES[number], x(stats["rate"]), y, colour, title))
            parts.append(f'<text class="value" x="{width - right + 10}" y="{y + 4}">{stats["passes"]}/{stats["runs"]}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def legend(datasets: list[dict]) -> str:
    if len(datasets) < 2:
        return ""
    items = "".join(
        f'<span><i class="swatch {SHAPES[n]}" style="background:var(--s{n + 1})"></i>{_e(d["model"])}</span>'
        for n, d in enumerate(datasets)
    )
    return f'<div class="legend">{items}</div>'


def tiles(datasets: list[dict]) -> str:
    out = []
    for number, data in enumerate(datasets):
        overall = data["summary"]["overall"]
        swatch = f'<i class="swatch {SHAPES[number]}" style="background:var(--s{number + 1})"></i>' if len(datasets) > 1 else ""
        out.append(
            f'<div class="card tile"><div class="label">{swatch}{_e(data["model"])}</div>'
            f'<div class="value">{overall["rate"]:.0%}</div>'
            f'<div class="range">{overall["passes"]}/{overall["runs"]} runs on {overall["cases"]} cases &middot; '
            f'95% range {overall["low"]:.0%}&ndash;{overall["high"]:.0%}</div>'
            f'<div class="range">flaky {len(data["summary"]["flaky"])} &middot; always failing '
            f'{len(data["summary"]["always_failing"])}</div></div>'
        )
    return f'<div class="tiles">{"".join(out)}</div>'


def comparison_section(first: dict, second: dict) -> str:
    result = compare_folders(first["folder"], second["folder"])
    low, high = result["difference_range"]
    real = (low > 0 or high < 0) and result["sign_test_p"] < 0.05
    rows = []
    for key, word in (("b_better", "better"), ("b_worse", "worse")):
        for case, (a, b) in result[key].items():
            rows.append(f'<tr><td>{_e(case)}</td><td>{_e(result["categories"][case])}</td>'
                        f'<td class="num">{a[0]}/{a[1]}</td><td class="num">{b[0]}/{b[1]}</td><td>{word}</td></tr>')
    return f"""
<h2>Paired comparison</h2>
<div class="card">
<p><b>{_e(second['model'])}</b> minus <b>{_e(first['model'])}</b> on the same {result['shared_cases']} cases:
<b>{result['difference']:+.1%}</b> (95% range {low:+.1%} to {high:+.1%}, paired cluster bootstrap).<br>
Better on {len(result['b_better'])} cases, worse on {len(result['b_worse'])}; exact sign test p = {result['sign_test_p']:.3f}.<br>
<b>{"A real difference." if real else "Not shown: this may be luck."}</b></p>
<p class="note">Only the cases where the two differ say which one is better. Cases that both pass or both fail
carry no information about the difference, so they are left out of the test.</p>
<table><tr><th>case</th><th>category</th><th>{_e(first['model'])}</th><th>{_e(second['model'])}</th><th></th></tr>
{''.join(rows) or '<tr><td colspan="5">No case differs.</td></tr>'}</table>
</div>"""


def case_table(datasets: list[dict]) -> str:
    cases = sorted({c for d in datasets for c in d["summary"]["cases"]})
    head = "".join(f"<th>{_e(d['model'])}</th>" for d in datasets)
    rows = []
    for case in cases:
        cells, category = [], ""
        for data in datasets:
            stats = data["summary"]["cases"].get(case)
            if not stats:
                cells.append("<td></td>")
                continue
            category = stats["category"]
            css = "pass" if stats["passes"] == stats["runs"] else "fail"
            checks = ", ".join(f"{n} x{c}" for n, c in stats["failed_checks"].items())
            cells.append(f'<td class="num"><span class="{css}">{stats["passes"]}/{stats["runs"]}</span>'
                         f' <span class="note">{stats["low"]:.0%}&ndash;{stats["high"]:.0%}</span>'
                         f'{"<br><span class=note>" + _e(checks) + "</span>" if checks else ""}</td>')
        rows.append(f"<tr><td>{_e(case)}</td><td>{_e(category)}</td>{''.join(cells)}</tr>")
    return f'<table><tr><th>case</th><th>category</th>{head}</tr>{"".join(rows)}</table>'


def judge_section(data: dict) -> str:
    if not data["judgments"]:
        return ""
    keys = [(r["case_id"], r["run"]) for r in data["runs"] if (r["case_id"], r["run"]) in data["judgments"]]
    by_key = {(r["case_id"], r["run"]): r for r in data["runs"]}
    checks = ["pass" if by_key[k]["passed"] else "fail" for k in keys]
    judge = [data["judgments"][k]["verdict"] for k in keys]
    agree = sum(a == b for a, b in zip(checks, judge))
    kappa = cohen_kappa(judge, checks)
    version = data["judgments"][keys[0]].get("judge_version", 1) if keys else "?"
    return (f'<p class="note">LLM judge (rubric v{_e(version)}) on {len(keys)} runs of {_e(data["model"])}: agrees with the'
            f' checks on {agree}/{len(keys)}, kappa {"-" if kappa is None else f"{kappa:.2f}"}. Where they differ, the'
            f' failed runs below show both.</p>')


def failures(data: dict, cases: dict) -> str:
    out = []
    for result in sorted(data["runs"], key=lambda r: (r["case_id"], r["run"])):
        judgment = data["judgments"].get((result["case_id"], result["run"]))
        judge_failed = judgment and judgment["verdict"] == "fail"
        if result["passed"] and not judge_failed:
            continue
        case = cases.get(result["case_id"])
        failed_checks = [c for c in result["checks"] if not c["passed"]]
        tags = []
        if failed_checks:
            tags.append("checks: " + ", ".join(c["check"] for c in failed_checks))
        if judge_failed:
            tags.append("judge: " + ", ".join(judgment["failed_criteria"]))
        body = "".join(f"<li><b>{_e(c['check'])}</b>: {_e(c['detail'])}</li>" for c in failed_checks)
        if judgment:
            body += f"<li><b>judge ({_e(judgment['verdict'])})</b>: {_e(judgment['summary'])}</li>"
        transcript = render_transcript(case, result) + "\n\nFACTS\n" + render_facts(result) if case else ""
        out.append(
            f'<details><summary><b>{_e(result["case_id"])}</b> run {result["run"]} &middot; '
            f'<span class="fail">{_e(" | ".join(tags))}</span></summary>'
            f'<p class="note">Expected: {_e(case.get("judge_note", "") if case else "")}</p>'
            f'<ul>{body}</ul><pre>{_e(transcript)}</pre></details>'
        )
    return "".join(out) or '<p class="note">No failed run.</p>'


def build(folders: list[Path]) -> str:
    datasets = [_read(folder) for folder in folders]
    cases = {case["id"]: case for case in load_cases()}
    title = " vs ".join(d["model"] for d in datasets)
    sections = [
        f"<h1>Agent eval: {_e(title)}</h1>",
        '<p class="sub">Bahasa Indonesia personal-finance agent with tool calling. Every case runs several times in a'
        " fresh database; a run passes when every deterministic check passes. Ranges are 95%: Wilson per case, the"
        " wider of Wilson and cluster bootstrap per category and overall.</p>",
        tiles(datasets),
        "<h2>Pass rate per category</h2>",
        f'<div class="card">{legend(datasets)}{category_chart(datasets)}'
        '<p class="note">Dot: pass rate. Line: 95% range. Few runs give a long line: 3/3 does not prove 100%.</p></div>',
    ]
    if len(datasets) == 2:
        sections.append(comparison_section(datasets[0], datasets[1]))
    sections += ["<h2>Every case</h2>", f'<div class="card">{case_table(datasets)}</div>']
    for data in datasets:
        sections += [f"<h2>Failed runs: {_e(data['model'])}</h2>",
                     f'<div class="card">{judge_section(data)}{failures(data, cases)}</div>']
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{_e(title)}</title><style>{CSS}</style></head><body><main>{''.join(sections)}</main></body></html>")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    arguments = parser.parse_args()
    if len(arguments.folders) > 2:
        print("one or two folders")
        return 2
    REPORTS_FOLDER.mkdir(exist_ok=True)
    output = REPORTS_FOLDER / f"report-{arguments.folders[-1].name}.html"
    output.write_text(build(arguments.folders), encoding="utf-8")
    print(f"-> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
