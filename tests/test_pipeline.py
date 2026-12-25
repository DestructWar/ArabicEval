import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from arabiceval.cli import main
from arabiceval.compare import compare, leaderboard
from arabiceval.datasets import builtin_paths, load
from arabiceval.human import Session, make_server, read_ratings, summarize_ratings
from arabiceval.judges import panel
from arabiceval.pipeline import RunError, Settings, evaluate, load_run, save_run
from arabiceval.providers import ProviderError, create
from arabiceval.providers.http import KEY_VARIABLE, check_url
from arabiceval.report import run_report

ITEMS = load(builtin_paths())


class Fake:
    def __init__(self, label, answer):
        self.label, self.answer = label, answer

    def complete(self, item, prompt, *, temperature, seed):
        return self.answer(item, seed) if callable(self.answer) else self.answer


def run(label="m", answer="أ", split="dev", **kwargs):
    return evaluate(ITEMS, Fake(label, answer), Settings(split=split, **kwargs))


def test_only_the_requested_split_is_used():
    assert {r["id"].split("-")[1] for r in run()["results"]} == {"dev"}


def test_provider_errors_are_not_scored():
    def answer(item, seed):
        if item.category == "msa":
            raise ProviderError("down")
        return "أ"

    result = run(answer=answer)
    assert result["summary"]["errors"] == 3
    assert "msa" not in result["summary"]["categories"]
    with pytest.raises(RunError, match="incomplete"):
        leaderboard([run(answer=answer, split="test")])


def test_consistency():
    assert run(answer="أ", repeats=3)["summary"]["overall"]["consistency"] == 1.0
    varied = run(answer=lambda item, seed: ["أ", "ب"][seed % 2], repeats=2)
    assert varied["summary"]["overall"]["consistency"] == 0.0


def test_uniform_binary_scores_still_have_an_interval():
    block = run(answer="لا أعرف", split="test")["summary"]["categories"]["hallucination"]
    assert block["score"] == 1.0
    assert block["score_low"] < 0.7


def test_comparison_and_leaderboard():
    weak, strong = run("weak", "أ", "test"), run("strong", "لا أعرف", "test")
    result = compare(weak, strong)
    assert result["overall"]["items"] == 77
    assert result["categories"]["hallucination"]["b"] == 1.0
    rows = leaderboard([weak, strong])
    assert [r["rank"] for r in rows] == [1, 2]
    assert rows[0]["macro_score"] >= rows[1]["macro_score"]
    with pytest.raises(RunError, match="test split"):
        leaderboard([run()])
    with pytest.raises(RunError, match="different datasets"):
        compare(weak, run())


def test_saved_summary_is_recomputed(tmp_path):
    original = run()
    path = tmp_path / "r.json"
    save_run({**original, "summary": {"macro_score": 1.0}}, path)
    assert load_run(path)["summary"] == original["summary"]


def test_report_escapes_model_output():
    html = run_report(run(answer="<script>alert(1)</script>"))
    assert "<script>alert" not in html
    assert "&lt;script&gt;alert" in html


def test_judges_need_independent_models():
    item = ITEMS[0]
    a, b, c = Fake("a", "4"), Fake("b", "التقييم: ٢"), Fake("c", "4 أو 5")
    result = panel(item, "x", [a, b], "m")
    assert result["median"] == 3
    assert result["needs_human"]
    assert panel(item, "x", [a, c], "m")["median"] is None
    for judges, evaluated in [([a], "m"), ([a, a], "m"), ([a, b], "a")]:
        with pytest.raises(ProviderError):
            panel(item, "x", judges, evaluated)


@pytest.fixture
def server():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers.get("Authorization"), body))
            if len(seen) == 1:
                self.send_response(503)
                self.end_headers()
                return
            reply = {"choices": [{"message": {"content": "ب"}}]} if "chat" in self.path else {"response": "ج"}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", seen
    httpd.shutdown()


def test_http_providers_retry_and_keep_the_key_out_of_runs(server, monkeypatch):
    url, seen = server
    monkeypatch.setenv(KEY_VARIABLE, "not-a-real-key")
    provider = create("openai:m", base_url=url + "/v1")
    assert provider.complete(ITEMS[0], "p", temperature=0, seed=1) == "ب"
    assert [s[1] for s in seen] == ["Bearer not-a-real-key"] * 2
    assert create("ollama:m", base_url=url).complete(ITEMS[0], "p", temperature=0, seed=1) == "ج"
    assert seen[-1][1] is None
    assert "not-a-real-key" not in json.dumps(evaluate(ITEMS, provider, Settings()))


@pytest.mark.parametrize("url", ["file:///etc/passwd", "http://example.com", "https://u:p@example.com", "nope"])
def test_unsafe_urls(url):
    with pytest.raises(ProviderError):
        check_url(url)


def test_human_rating_flow(tmp_path):
    out = tmp_path / "ratings.jsonl"
    session = Session(ITEMS, [run("secret-model")], "r1", out)
    total = len(session.queue)
    httpd = make_server(session, 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    try:
        page = urllib.request.urlopen(url).read().decode()
        assert "secret-model" not in page
        good = {"token": session.token, "remaining": str(total), "accuracy": "5", "fluency": "4", "adequacy": "3"}
        for bad in ({**good, "token": "x"}, {**good, "accuracy": "9"}):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(url, urllib.parse.urlencode(bad).encode())
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(urllib.request.Request(url, headers={"Host": "evil.example"}))
        urllib.request.urlopen(url, urllib.parse.urlencode(good).encode()).read()
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(url, urllib.parse.urlencode(good).encode())
    finally:
        httpd.shutdown()
    rows = read_ratings(out)
    assert len(rows) == 1
    assert len(Session(ITEMS, [run("secret-model")], "r1", out).queue) == total - 1
    summary = summarize_ratings([*rows, {**rows[0], "rater": "r2"}])
    assert summary["agreement"][0]["responses"] == 1


def test_cli_end_to_end(tmp_path, capsys):
    paths = []
    for name in ("first-choice", "refuse"):
        path = tmp_path / f"{name}.json"
        assert main(["run", "--model", f"baseline:{name}", "--split", "test", "--out", str(path)]) == 0
        paths.append(str(path))
    assert main(["run", "--model", "baseline:echo", "--out", paths[0]]) == 2
    assert main(["compare", *paths, "--html", str(tmp_path / "c.html")]) == 0
    assert main(["report", paths[0], "--out", str(tmp_path / "r.html")]) == 0
    assert main(["leaderboard", *paths, "--out", str(tmp_path / "l.html")]) == 0
    capsys.readouterr()
    assert main(["leaderboard", *paths]) == 0
    assert "| 1 | baseline:" in capsys.readouterr().out
    assert main(["validate"]) == 0
    assert "110 valid items" in capsys.readouterr().out


def test_cli_reports_partial_failures(tmp_path):
    recorded = tmp_path / "r.jsonl"
    recorded.write_text(json.dumps({"id": "msa-dev-01", "response": "ب"}) + "\n", encoding="utf-8")
    out = tmp_path / "o.json"
    assert main(["run", "--model", f"replay:{recorded}", "--out", str(out)]) == 1
    assert load_run(out)["summary"]["overall"]["items"] == 1
