"""Blind human evaluation in a browser page served only to this computer."""

from __future__ import annotations

import json
import random
import secrets
import threading
from collections.abc import Sequence
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

from arabiceval.pipeline import render_prompt
from arabiceval.schema import Item
from arabiceval.stats import mean, weighted_kappa

CRITERIA = {"accuracy": "الصحة", "fluency": "سلامة اللغة", "adequacy": "ملاءمة اللهجة والسياق"}
MAX_BODY = 16 * 1024
_CSS = """body{margin:0;background:#f7f4ec;color:#1d2a24;font:18px/1.8 "Segoe UI",Tahoma,sans-serif}
main{max-width:760px;margin:auto;padding:32px 20px}.b{background:#fffdf8;border:1px solid #ddd6c6;border-radius:12px;
padding:18px;white-space:pre-wrap;margin:8px 0 22px;overflow-wrap:anywhere}fieldset{border:0;padding:0;margin:0 0 14px}
legend{font-weight:600}label{margin-inline-end:18px}button{font:inherit;background:#0f7a55;color:#fff;border:0;border-radius:8px;
padding:8px 26px;cursor:pointer}small{color:#5c6a62}"""


class Session:
    """Pending responses in a shuffled order. Model names are never shown to the rater."""

    def __init__(self, items: Sequence[Item], runs: Sequence[dict[str, Any]], rater: str, output: Path) -> None:
        by_id = {i.id: i for i in items}
        self.rater, self.output, self.token = rater, output, secrets.token_urlsafe(24)
        self._lock = threading.Lock()
        done = {(r["id"], r["model"]) for r in read_ratings(output) if r["rater"] == rater}
        self.queue = [
            (by_id[row["id"]], run["model"], row["responses"][0])
            for run in runs
            for row in run["results"]
            if row["responses"] and row["id"] in by_id and (row["id"], run["model"]) not in done
        ]
        random.Random(rater).shuffle(self.queue)

    def page(self) -> str:
        if not self.queue:
            body = "<h1>اكتمل التقييم</h1><p>يمكنك إغلاق الصفحة.</p>"
        else:
            item, _, response = self.queue[0]
            scales = "".join(
                f"<fieldset><legend>{label}</legend>"
                + "".join(f"<label><input type=radio name={key} value={n} required> {n}</label>" for n in range(1, 6))
                + "</fieldset>"
                for key, label in CRITERIA.items()
            )
            body = (
                f"<small>المتبقي: {len(self.queue)}</small><h2>السؤال</h2><div class=b dir=auto>"
                f"{escape(render_prompt(item))}</div><h2>الإجابة</h2><div class=b dir=auto>{escape(response)}</div>"
                f"<form method=post><input type=hidden name=token value={self.token}>"
                f"<input type=hidden name=remaining value={len(self.queue)}>{scales}<small>1 ضعيف، 5 ممتاز</small>"
                "<p><button>حفظ والتالي</button></p></form>"
            )
        return (
            f'<!DOCTYPE html><html lang=ar dir=rtl><meta charset=utf-8><meta name=viewport content="width=device-width">'
            f"<title>ArabicEval</title><style>{_CSS}</style><main>{body}</main></html>"
        )

    def submit(self, form: dict[str, str]) -> bool:
        """Record one rating. Rejects bad tokens, bad values and double submissions."""
        with self._lock:
            if not secrets.compare_digest(form.get("token", ""), self.token) or not self.queue:
                return False
            if form.get("remaining") != str(len(self.queue)):
                return False
            values = {k: form.get(k, "") for k in CRITERIA}
            if any(v not in {"1", "2", "3", "4", "5"} for v in values.values()):
                return False
            item, model, _ = self.queue[0]
            row = {"id": item.id, "model": model, "rater": self.rater, **{k: int(v) for k, v in values.items()}}
            self.output.parent.mkdir(parents=True, exist_ok=True)
            with self.output.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.queue.pop(0)
            return True


def make_server(session: Session, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, body: str = "", location: str = "") -> None:
            data = body.encode()
            self.send_response(status)
            if location:
                self.send_header("Location", location)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'",
            )
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _local(self) -> bool:
            # Checking Host stops DNS-rebinding pages from reading the session.
            bound = self.connection.getsockname()[1]
            return self.headers.get("Host") in {f"127.0.0.1:{bound}", f"localhost:{bound}"}

        def do_GET(self) -> None:
            if not self._local() or self.path != "/":
                return self._reply(404)
            self._reply(200, session.page())

        def do_POST(self) -> None:
            length = self.headers.get("Content-Length", "")
            if not self._local() or not length.isdigit() or int(length) > MAX_BODY:
                return self._reply(400)
            form = {k: v[0] for k, v in parse_qs(self.rfile.read(int(length)).decode("utf-8", "replace")).items()}
            if session.submit(form):
                self._reply(303, location="/")
            else:
                self._reply(400, "rejected")

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def read_ratings(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_ratings(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Mean rating per model, plus agreement for every pair of raters with shared responses."""
    models = {
        m: {k: mean([r[k] for r in rows if r["model"] == m]) for k in CRITERIA} for m in sorted({r["model"] for r in rows})
    }
    raters = sorted({r["rater"] for r in rows})
    table = {(r["rater"], r["id"], r["model"]): r for r in rows}
    pairs = []
    for i, a in enumerate(raters):
        for b in raters[i + 1 :]:
            shared = [(x, table[(b, *key[1:])]) for key, x in table.items() if key[0] == a and (b, *key[1:]) in table]
            if shared:
                pairs.append(
                    {
                        "raters": [a, b],
                        "responses": len(shared),
                        "kappa": {
                            k: weighted_kappa([x[k] for x, _ in shared], [y[k] for _, y in shared], categories=5)
                            for k in CRITERIA
                        },
                    }
                )
    return {"ratings": len(rows), "models": models, "agreement": pairs}
