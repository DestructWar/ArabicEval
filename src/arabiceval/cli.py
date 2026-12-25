"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from io import TextIOWrapper
from pathlib import Path
from typing import Any

from arabiceval import __version__
from arabiceval.compare import compare, leaderboard
from arabiceval.datasets import builtin_paths, fingerprint, load
from arabiceval.human import Session, make_server, read_ratings, summarize_ratings
from arabiceval.judges import panel
from arabiceval.pipeline import RunError, Settings, evaluate, load_run, save_run, write_text
from arabiceval.providers import ProviderError, create
from arabiceval.report import compare_report, leaderboard_html, leaderboard_markdown, pct, run_report
from arabiceval.schema import CATEGORIES, SPLITS, DatasetError


def _items(args: argparse.Namespace) -> list[Any]:
    return load(args.dataset or builtin_paths())


def _print_table(rows: list[list[str]]) -> None:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for row in rows:
        cells = (c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths, strict=True)))
        print("  ".join(cells).rstrip())


def _write_new(path: Path, text: str, force: bool) -> None:
    if path.exists() and not force:
        raise RunError(f"{path} already exists (use --force to replace it)")
    write_text(path, text)
    print(f"Wrote {path}")


def cmd_run(args: argparse.Namespace) -> int:
    if args.out.exists() and not args.force:
        raise RunError(f"{args.out} already exists (use --force to replace it)")
    items = _items(args)
    provider = create(args.model, base_url=args.base_url, timeout=args.timeout)
    settings = Settings(args.split, args.repeats, args.temperature, args.seed, args.workers)

    def progress(done: int, total: int) -> None:
        if sys.stderr.isatty():
            print(f"\r{done}/{total}", end="" if done < total else "\n", file=sys.stderr)

    run = evaluate(items, provider, settings, progress)
    if args.judge:
        judges = [create(j, base_url=args.base_url, timeout=args.timeout) for j in args.judge]
        by_id = {i.id: i for i in items}
        run["judges"] = {
            r["id"]: panel(by_id[r["id"]], r["responses"][0], judges, provider.label) for r in run["results"] if r["responses"]
        }
    save_run(run, args.out)
    summary = run["summary"]
    print(f"{run['model']} on the {args.split} split")
    if summary["overall"]:
        rows = [["Category", "Items", "Score", "95% interval", "Passed"]]
        for key, block in [*summary["categories"].items(), ("", summary["overall"])]:
            rows.append(
                [
                    CATEGORIES.get(key, "All items"),
                    str(block["items"]),
                    pct(block["score"]),
                    f"{pct(block['score_low'])} - {pct(block['score_high'])}",
                    pct(block["pass_rate"]),
                ]
            )
        _print_table(rows)
        print(f"Macro score {pct(summary['macro_score'])}")
    print(f"Wrote {args.out}")
    if summary["errors"]:
        first = next(r["error"] for r in run["results"] if "error" in r)
        print(f"{summary['errors']} items failed and were not scored: {first}", file=sys.stderr)
        return 1
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    result = compare(load_run(args.a), load_run(args.b))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        rows = [["Category", "Items", "A", "B", "Difference", "p"]]
        for key, b in [*result["categories"].items(), ("", result["overall"])]:
            rows.append(
                [
                    CATEGORIES.get(key, "All items"),
                    str(b["items"]),
                    pct(b["a"]),
                    pct(b["b"]),
                    f"{b['difference'] * 100:+.1f}",
                    f"{b.get('p_adjusted', b['p_value']):.4f}",
                ]
            )
        print(f"A = {result['a']}\nB = {result['b']}")
        _print_table(rows)
        print(f"{len(result['regressions'])} regressions, {len(result['improvements'])} improvements")
    if args.html:
        _write_new(args.html, compare_report(result), args.force)
    if args.fail_on_regression and result["overall"]["difference"] < 0 and result["overall"]["p_value"] < 0.05:
        return 1
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    _write_new(args.out, run_report(load_run(args.run)), args.force)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    items = _items(args)
    counts = Counter((i.category, i.split) for i in items)
    rows = [["Category", *SPLITS]]
    rows += [[CATEGORIES[c], *(str(counts[c, s]) for s in SPLITS)] for c in CATEGORIES if any(counts[c, s] for s in SPLITS)]
    _print_table(rows)
    print(f"{len(items)} valid items, sha256 {fingerprint(items)}")
    return 0


def cmd_leaderboard(args: argparse.Namespace) -> int:
    rows = leaderboard([load_run(p) for p in args.runs])
    markdown = leaderboard_markdown(rows)
    if args.out is None:
        print(markdown, end="")
    else:
        _write_new(args.out, leaderboard_html(rows) if args.out.suffix.lower() == ".html" else markdown, args.force)
    return 0


def cmd_annotate(args: argparse.Namespace) -> int:
    if args.summary:
        print(json.dumps(summarize_ratings(read_ratings(args.out)), ensure_ascii=False, indent=2))
        return 0
    if not args.rater or not args.runs:
        raise RunError("annotate needs --rater and at least one run")
    session = Session(_items(args), [load_run(p) for p in args.runs], args.rater, args.out)
    server = make_server(session, args.port)
    print(f"{len(session.queue)} responses to rate at http://127.0.0.1:{server.server_address[1]} (Ctrl+C stops)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arabiceval", description="Evaluate language models on Arabic tasks.")
    parser.add_argument("--version", action="version", version=f"arabiceval {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    def add(name: str, help_text: str, handler: Any) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=help_text, description=help_text)
        command.set_defaults(handler=handler)
        return command

    def dataset(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--dataset",
            type=Path,
            action="append",
            metavar="FILE",
            help="JSONL, JSON or CSV file; repeatable (default: the bundled dataset)",
        )

    run = add("run", "Evaluate a model and save the run.", cmd_run)
    run.add_argument("--model", required=True, help="baseline:NAME, replay:FILE, ollama:NAME or openai:NAME")
    run.add_argument("--out", required=True, type=Path)
    dataset(run)
    run.add_argument("--split", choices=SPLITS, default="dev", help="use 'test' only for final results")
    run.add_argument("--repeats", type=int, default=1, help="responses per item; above 1 measures consistency")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--timeout", type=float, default=60.0)
    run.add_argument("--base-url", help="server address for ollama: and openai: models")
    run.add_argument("--judge", action="append", metavar="MODEL", help="judge model; give at least two different ones")
    run.add_argument("--force", action="store_true", help="replace an existing output file")

    cmp = add("compare", "Compare two runs item by item.", cmd_compare)
    cmp.add_argument("a", type=Path)
    cmp.add_argument("b", type=Path)
    cmp.add_argument("--json", action="store_true")
    cmp.add_argument("--html", type=Path)
    cmp.add_argument("--fail-on-regression", action="store_true", help="exit 1 when B is significantly worse (p < 0.05)")
    cmp.add_argument("--force", action="store_true")

    rep = add("report", "Write an HTML report for a run.", cmd_report)
    rep.add_argument("run", type=Path)
    rep.add_argument("--out", required=True, type=Path)
    rep.add_argument("--force", action="store_true")

    dataset(add("validate", "Check a dataset and print its contents.", cmd_validate))

    board = add("leaderboard", "Rank test-split runs.", cmd_leaderboard)
    board.add_argument("runs", nargs="+", type=Path)
    board.add_argument("--out", type=Path, help=".md or .html file (default: print Markdown)")
    board.add_argument("--force", action="store_true")

    human = add("annotate", "Rate responses in a local browser page, without seeing model names.", cmd_annotate)
    human.add_argument("runs", nargs="*", type=Path)
    human.add_argument("--rater", help="your rater name")
    human.add_argument("--out", type=Path, default=Path("ratings.jsonl"))
    human.add_argument("--port", type=int, default=8765)
    human.add_argument("--summary", action="store_true", help="print mean ratings and rater agreement")
    dataset(human)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except (DatasetError, RunError, ProviderError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
