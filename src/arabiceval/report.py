"""Self-contained HTML reports. No scripts are loaded from the network; all text is escaped."""

from __future__ import annotations

from html import escape
from typing import Any

from arabiceval.schema import CATEGORIES

_CSS = """
:root{color-scheme:light dark;--bg:#f7f4ec;--card:#fffdf8;--ink:#1d2a24;--dim:#5c6a62;--line:#ddd6c6;--mark:#0f7a55;
--soft:#0f7a5526;--bad:#a63d2f}
@media(prefers-color-scheme:dark){:root{--bg:#10201a;--card:#172a22;--ink:#eef3ea;--dim:#a3b5aa;--line:#2b4237;
--mark:#3fae83;--soft:#3fae8333;--bad:#f0907f}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.6 "Segoe UI","Noto Naskh Arabic",Tahoma,sans-serif}
main{max-width:1040px;margin:auto;padding:40px 20px}h1{font-size:30px;margin:0;line-height:1.25}
h2{font-size:20px;margin:36px 0 12px}
.sub{color:var(--dim);margin:6px 0 24px;overflow-wrap:anywhere}.card{background:var(--card);border:1px solid var(--line);
border-radius:12px;padding:20px;overflow-x:auto}.stats{display:flex;flex-wrap:wrap;gap:36px}
.stats b{display:block;font-size:30px;
line-height:1.2}.stats span{color:var(--dim);font-size:14px}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:start;vertical-align:top}
th{color:var(--dim);font-weight:600}
td.n,th.n{text-align:end;font-variant-numeric:tabular-nums;white-space:nowrap}td.t{white-space:pre-wrap;overflow-wrap:anywhere}
.fail{color:var(--bad)}svg text{fill:var(--ink);font-size:13px}svg .dim{fill:var(--dim)}
label{color:var(--dim);font-size:14px;margin-inline-end:16px}select{font:inherit;padding:4px 8px;background:var(--card);
color:var(--ink);border:1px solid var(--line);border-radius:8px}
"""
_FILTER = """
const c=document.getElementById('cat'),v=document.getElementById('verdict');
function apply(){for(const r of document.querySelectorAll('#items tbody tr'))
r.hidden=(c.value&&r.dataset.cat!==c.value)||(v.value&&r.dataset.verdict!==v.value)}
c.onchange=v.onchange=apply;
"""


def _page(title: str, body: str, script: str = "") -> str:
    code = f"<script>{script}</script>" if script else ""
    policy = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'"
    return (
        f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>{escape(title)}</title>'
        f'<meta name="viewport" content="width=device-width"><meta http-equiv="Content-Security-Policy" '
        f'content="{policy}"><style>{_CSS}</style></head><body><main>{body}</main>{code}</body></html>\n'
    )


def pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def _interval_chart(blocks: dict[str, dict[str, Any]]) -> str:
    """Dot-and-interval plot: with few items per category the interval matters more than the point."""
    left, width, row = 190, 560, 34
    height = row * len(blocks) + 34

    def x(value: float) -> float:
        return left + value * width

    parts = [
        f'<svg viewBox="0 0 {left + width + 90} {height}" role="img" width="100%" style="min-width:640px" '
        f'aria-label="Score with 95% interval by category">'
    ]
    for tick in (0, 0.25, 0.5, 0.75, 1):
        parts.append(
            f'<line x1="{x(tick)}" x2="{x(tick)}" y1="6" y2="{height - 26}" stroke="var(--line)"/>'
            f'<text class="dim" x="{x(tick)}" y="{height - 8}" text-anchor="middle">{tick * 100:.0f}%</text>'
        )
    for index, (key, block) in enumerate(blocks.items()):
        y = row * index + 22
        name = CATEGORIES.get(key, key)
        tip = f"{name}: {pct(block['score'])} (95% CI {pct(block['score_low'])} to {pct(block['score_high'])})"
        parts.append(
            f'<g><title>{escape(tip)}</title><rect x="0" y="{y - row / 2}" width="{left + width + 90}" height="{row}" '
            f'fill="transparent"/><text x="{left - 14}" y="{y + 4}" text-anchor="end">{escape(name)}</text>'
            f'<line x1="{x(block["score_low"]):.1f}" x2="{x(block["score_high"]):.1f}" y1="{y}" y2="{y}" '
            f'stroke="var(--mark)" stroke-width="2" stroke-linecap="round"/><circle cx="{x(block["score"]):.1f}" cy="{y}" '
            f'r="5" fill="var(--mark)" stroke="var(--card)" stroke-width="2"/>'
            f'<text x="{left + width + 14}" y="{y + 4}">{pct(block["score"])}</text></g>'
        )
    return "".join(parts) + "</svg>"


def run_report(run: dict[str, Any]) -> str:
    summary = run["summary"]
    overall = summary["overall"]
    model = escape(str(run["model"]))
    body = [
        f"<h1>{model}</h1><p class=sub>{escape(run['split'])} split · dataset {escape(run['dataset'][:12])} · "
        f"{escape(run['created'])} · ArabicEval {escape(run['version'])}</p>"
    ]
    if overall:
        stats = [
            ("Macro score", pct(summary["macro_score"])),
            ("Pass rate", pct(overall["pass_rate"])),
            ("Pass rate, 95% interval", f"{pct(overall['pass_low'])} – {pct(overall['pass_high'])}"),
            ("Items scored", str(overall["items"])),
            ("Provider errors", str(summary["errors"])),
        ]
        if overall["consistency"] is not None:
            stats.append(("Consistency", pct(overall["consistency"])))
        body.append('<div class="card stats">' + "".join(f"<div><b>{v}</b><span>{k}</span></div>" for k, v in stats))
        body.append(f'</div><h2>Score by category</h2><div class="card">{_interval_chart(summary["categories"])}</div>')
    else:
        body.append('<div class="card">No item could be scored: every request failed.</div>')
    present = sorted({r["category"] for r in run["results"]})
    options = "".join(f'<option value="{escape(c)}">{escape(CATEGORIES.get(c, c))}</option>' for c in present)
    body.append(
        f'<h2>Items</h2><p><label>Category <select id="cat"><option value="">All</option>{options}</select></label>'
        '<label>Result <select id="verdict"><option value="">All</option><option value="pass">Passed</option>'
        '<option value="fail">Failed</option><option value="error">Error</option></select></label></p>'
        '<div class="card"><table id="items"><thead><tr><th>Item</th><th>Response</th><th class=n>Score</th>'
        "<th>Result</th></tr></thead><tbody>"
    )
    for r in run["results"]:
        verdict = "error" if "error" in r else "pass" if r["passed"] else "fail"
        note = str(r.get("error") or r.get("detail", ""))
        text = r["responses"][0] if r["responses"] else ""
        shown = text if len(text) <= 600 else text[:600] + "…"
        mark = {"pass": "✓ passed", "fail": "✗ failed", "error": "! error"}[verdict]
        body.append(
            f'<tr data-cat="{escape(r["category"])}" data-verdict="{verdict}"><td>{escape(r["id"])}</td>'
            f"<td class=t dir=auto>{escape(shown)}</td><td class=n>{pct(r.get('score'))}</td>"
            f'<td class="{"" if verdict == "pass" else "fail"}">{mark}<br><small>{escape(note)}</small></td></tr>'
        )
    body.append("</tbody></table></div>")
    return _page(f"ArabicEval: {run['model']}", "".join(body), _FILTER)


def compare_report(result: dict[str, Any]) -> str:
    rows = [("All items", result["overall"], result["overall"]["p_value"])]
    rows += [(CATEGORIES[c], b, b["p_adjusted"]) for c, b in result["categories"].items()]
    cells = "".join(
        f"<tr><td>{escape(n)}</td><td class=n>{b['items']}</td><td class=n>{pct(b['a'])}</td><td class=n>{pct(b['b'])}</td>"
        f"<td class=n>{b['difference'] * 100:+.1f}</td><td class=n>{p:.4f}</td></tr>"
        for n, b, p in rows
    )

    def listing(title: str, ids: list[str]) -> str:
        return f"<h2>{title} ({len(ids)})</h2><div class=card>{escape(', '.join(ids)) or 'None'}</div>"

    body = (
        f"<h1>{escape(result['a'])} vs {escape(result['b'])}</h1><p class=sub>A is the first model, B the second. "
        f"{result['excluded']} items excluded because a provider failed.</p><div class=card><table><thead><tr><th>Category</th>"
        "<th class=n>Items</th><th class=n>A</th><th class=n>B</th><th class=n>B − A (points)</th><th class=n>p-value</th></tr>"
        f"</thead><tbody>{cells}</tbody></table></div><p class=sub>Paired permutation test. Category p-values are "
        f"Holm-adjusted.</p>{listing('Regressions', result['regressions'])}{listing('Improvements', result['improvements'])}"
    )
    return _page(f"{result['a']} vs {result['b']}", body)


def leaderboard_table(rows: list[dict[str, Any]]) -> tuple[list[str], list[list[str]]]:
    categories = [c for c in CATEGORIES if any(c in r["categories"] for r in rows)]
    header = ["Rank", "Model", "Macro score", "Pass rate", "95% interval", "p vs first"]
    header += [CATEGORIES[c] for c in categories]
    table = []
    for r in rows:
        o = r["overall"]
        table.append(
            [
                str(r["rank"]),
                r["model"],
                pct(r["macro_score"]),
                pct(o["pass_rate"]),
                f"{pct(o['pass_low'])} – {pct(o['pass_high'])}",
                "–" if r["p_vs_first"] is None else f"{r['p_vs_first']:.4f}",
                *(pct(r["categories"].get(c, {}).get("score")) for c in categories),
            ]
        )
    return header, table


def leaderboard_markdown(rows: list[dict[str, Any]]) -> str:
    header, table = leaderboard_table(rows)
    lines = [header, ["---"] * len(header), *([c.replace("|", "\\|") for c in row] for row in table)]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def leaderboard_html(rows: list[dict[str, Any]]) -> str:
    header, table = leaderboard_table(rows)
    head = "".join(f"<th>{escape(h)}</th>" for h in header)
    cells = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in row) + "</tr>" for row in table)
    return _page(
        "ArabicEval leaderboard",
        "<h1>Leaderboard</h1><p class=sub>Test split, ranked by the mean of category "
        f"scores.</p><div class=card><table><thead><tr>{head}</tr></thead><tbody>{cells}</tbody></table></div>",
    )
