"""The local page: one real server, driven over HTTP."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

import app
from simulation import BAR_MINUTES

ASK = {"ticker": "sim-gbm", "timeframe": "5m" if BAR_MINUTES == 5 else "10m", "cost": "0.02",
       "strategy": {"side": "buy", "entry": [{"type": "change", "op": "falls", "pct": 0.5, "n": 30,
                                              "unit": "minutes"}],
                    "exit": {"hold": {"n": 1, "unit": "hours"}, "end_of_day": True}}}


@pytest.fixture
def call(tmp_path):
    tester = app.Tester(tmp_path / "log" / "tests.json", n_paths=50)
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.handler(tester))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(path, body=None, **headers):
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", headers=headers,
                                     data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as err:
            return err.code, err.read()

    call.tester = tester
    yield call
    server.shutdown()
    server.server_close()


def test_page_test_and_history(call):
    code, page = call("/")
    assert code == 200 and b"Does your strategy work?" in page
    code, body = call("/api/test", ASK)
    r = json.loads(body, parse_constant=lambda c: pytest.fail(f"{c} is not valid JSON"))
    assert code == 200 and r["stock"] == "SIM-GBM" and r["verdict"]["tries"] == 1
    call("/api/test", {**ASK, "cost": "0.05"})  # the same strategy again is not a new try
    other = {**ASK, "strategy": {**ASK["strategy"], "side": "short"}}
    assert json.loads(call("/api/test", other)[1])["verdict"]["tries"] == 2
    history = json.loads(call("/api/history")[1])
    assert [h["strategy"]["side"] for h in history] == ["short", "buy"]
    assert app.Attempts(call.tester.attempts.path).items == call.tester.attempts.items


@pytest.mark.parametrize("change, words", [
    ({"ticker": "../etc"}, "stock symbol"), ({"timeframe": "1m"}, "bar size"),
    ({"cost": "free"}, "Trading cost"), ({"strategy": None}, "not readable")])
def test_mistakes_get_a_readable_answer(call, change, words):
    code, body = call("/api/test", {**ASK, **change})
    assert code == 400 and words in json.loads(body)["error"]


def test_unknown_stock_is_explained(call):
    def missing(ticker, tf):
        raise urllib.error.HTTPError("u", 404, "no", {}, None)
    call.tester.load = missing
    code, body = call("/api/test", ASK)
    assert code == 400 and "does not know" in json.loads(body)["error"]


def test_other_web_sites_cannot_use_it(call):
    assert call("/api/test", ASK, Origin="https://evil.example")[0] == 403
    assert call("/api/history", Host="evil.example")[0] == 403
