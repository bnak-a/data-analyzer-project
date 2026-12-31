"""The local page: one real server, driven over HTTP."""

import json
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer

import pandas as pd
import pytest

import app
from analysis.verdict import load_stock
from simulation import BAR_MINUTES

ASK = {"ticker": "sim-gbm", "timeframe": "5m" if BAR_MINUTES == 5 else "10m", "cost": "0.02",
       "strategy": {"side": "buy", "entry": [{"type": "change", "op": "falls", "pct": 0.5, "n": 30,
                                              "unit": "minutes"}],
                    "exit": {"hold": {"n": 1, "unit": "hours"}, "end_of_day": True}}}


@pytest.fixture
def call(tmp_path):
    tester = app.Tester(tmp_path / "log" / "tests.json", n_paths=50)
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.handler(tester, app.Desk(tmp_path / "options")))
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


EASY = {**ASK, "ticker": "TEST", "strategy": {**ASK["strategy"], "entry": [
    {"type": "change", "op": "falls", "pct": 0.1, "n": 10, "unit": "minutes"}]}}


@pytest.fixture
def real(call):
    """The page with a stock that is not a SIM- one, so its final test can be used up."""
    call.tester.load = lambda ticker, tf: replace(load_stock("SIM-GBM", tf), name=ticker)
    return call


def ask(call, **change):
    code, body = call("/api/test", {**EASY, **change})
    return code, json.loads(body)


def test_final_test_is_taken_once_and_reopens_with_new_days(real):
    code, r = ask(real)
    assert code == 200 and r["stage"] == "practice" and r["final"]["open"]
    assert r["end"][:10] < r["final"]["start"] and r["final"]["days"] == 18
    code, f = ask(real, final=True)
    assert code == 200 and f["stage"] == "final" and f["start"][:10] == r["final"]["start"]
    assert ask(real, final=True)[0] == 400
    # Another strategy, or 5- against 10-minute bars, cannot get around it.
    short = {**EASY["strategy"], "side": "short"}
    code, no = ask(real, final=True, strategy=short)
    assert code == 400 and "already taken" in no["error"]
    code, no = ask(real, final=True, timeframe="10m")
    assert code == 400 and "already taken" in no["error"]
    # The used days are now practice days, and the log keeps both tests.
    after = ask(real)[1]
    assert after["end"] == f["end"] and not after["final"]["open"]
    assert [h["stage"] for h in json.loads(real("/api/history")[1])] == ["practice", "final"]
    # Twenty new trading days later there is something unseen again.
    now = real.tester.load
    def later(ticker, tf):
        s = now(ticker, tf)
        return replace(s, index=s.index + pd.offsets.BDay(20))
    real.tester.load = later
    real.tester.cache.clear()
    code, again = ask(real, final=True)
    assert code == 200 and again["start"] > f["end"]


def test_final_test_counts_strategies_that_saw_the_locked_days(real):
    old = {"when": "2030-01-01 10:00", "stock": "TEST", "timeframe": "1d", "strategy": {"old": 1}}
    real.tester.attempts.items = [old, {**old, "strategy": {"old": 2}}, {**old, "stock": "X"}]
    r = ask(real)[1]
    assert r["final"]["others"] == 2
    assert ask(real, strategy={**EASY["strategy"], "side": "short"})[1]["final"]["others"] == 2
    f = ask(real, final=True)[1]["verdict"]  # practice at this price history does not count
    assert f["tries"] == 3 and f["alpha"] == pytest.approx(0.05 / 3)


def test_final_test_with_too_few_trades_is_not_used_up(real):
    rare = {**EASY["strategy"], "entry": [{**EASY["strategy"]["entry"][0], "pct": 5}]}
    code, r = ask(real, final=True, strategy=rare)
    assert code == 400 and "was not used" in r["error"]
    assert ask(real, final=True)[0] == 200


def test_searched_variations_count_as_tries(real):
    s = {**EASY["strategy"], "entry": [{**EASY["strategy"]["entry"][0], "pct": 0.9}]}
    r = ask(real, strategy=s)[1]
    found = r["improve"]
    assert found["strategy"] and found["tried"] > 10
    assert r["final"]["others"] == 0
    after = ask(real, strategy=found["strategy"])[1]
    assert after["verdict"]["tries"] == 2 + found["tried"]
    assert after["final"]["others"] == 0  # the search never saw the locked days
    other = ask(real, strategy={**EASY["strategy"], "side": "short"})[1]
    assert other["verdict"]["tries"] == 3 + found["tried"]  # and they are not forgotten
    assert "improve" not in ask(real, final=True)[1]


def test_compares_with_the_sp500_over_the_same_days(real):
    r = ask(real)[1]  # every stock here has the same prices, so holding either is the same
    assert r["money"]["sp500"] == pytest.approx(r["money"]["hold"])
    assert len(r["charts"]["sp500"]) == len(r["charts"]["times"])
    assert "sp500" in r["money"] and "no_sp500" not in r


def test_a_missing_sp500_does_not_stop_the_test(real, call):
    load = real.tester.load
    def no_spy(ticker, tf):
        if ticker == "SPY":
            raise urllib.error.URLError("down")
        return load(ticker, tf)
    real.tester.load = no_spy
    code, r = ask(real)
    assert code == 200 and r["money"]["sp500"] is None and "missing" in r["no_sp500"]
    r = json.loads(call("/api/test", ASK)[1])
    assert "made up" in r["no_sp500"] and r["improve"]["longer"] is None


def test_many_stocks_at_once_and_their_final_tests(real):
    code, r = ask(real, ticker="aaa, bbb CCC,aaa")
    assert code == 200 and r["stock"] == "3 stocks" and r["stocks"] == ["AAA", "BBB", "CCC"]
    assert len(r["by_stock"]) == 3 and r["left_out"] == []
    assert ask(real, ticker="BBB")[1]["verdict"]["tries"] == 2  # the group test looked at BBB too
    assert ask(real, ticker="DDD")[1]["verdict"]["tries"] == 1
    assert ask(real, ticker="AAA,BBB", final=True)[0] == 200
    code, no = ask(real, ticker="BBB", final=True)  # used up for each stock in the group
    assert code == 400 and "BBB" in no["error"] and "already taken" in no["error"]
    code, no = ask(real, ticker="CCC, BBB", final=True)
    assert code == 400 and "BBB" in no["error"]
    # Practice on CCC and BBB still may not show the days that are locked for CCC.
    r = ask(real, ticker="CCC, BBB")[1]
    assert not r["final"]["open"] and r["end"] == ask(real, ticker="CCC")[1]["end"]
    assert ask(real, ticker="CCC", final=True)[0] == 200


@pytest.mark.parametrize("ticker, words", [
    ("AAA, SIM-GBM", "one at a time"), ("AAA, ../x", "stock symbol"),
    (",".join(f"A{i}" for i in range(31)), "at most 30")])
def test_group_mistakes_are_explained(real, ticker, words):
    code, r = ask(real, ticker=ticker)
    assert code == 400 and words in r["error"]


def test_nasdaq_strategies_are_offered_and_graded_against_the_nasdaq(real):
    n = json.loads(real("/api/nasdaq")[1])
    assert n["fund"] == "QQQ" and len(n["presets"]) == 5 and len(n["largest"]) <= app.MOST
    r = ask(real, market="nasdaq")[1]
    assert r["market"] == "nasdaq" and r["verdict"]["tries"] == 1
    assert ask(real)[1]["verdict"]["tries"] == 2  # the other market is a second chance to pass
    assert [h["market"] for h in json.loads(real("/api/history")[1])] == ["sp500", "nasdaq"]
    code, no = ask(real, market="dow")
    assert code == 400 and "market" in no["error"]


def test_a_missing_nasdaq_fund_is_not_replaced_by_another_market(real):
    load = real.tester.load
    def no_qqq(ticker, tf):
        if ticker == "QQQ":
            raise urllib.error.URLError("down")
        return load(ticker, tf)
    real.tester.load = no_qqq
    assert ask(real, market="nasdaq")[0] == 400


def test_options_routes(call):
    code, body = call("/api/options")
    assert code == 200 and json.loads(body)["positions"] == []
    code, body = call("/api/options/confirm", {"id": "nothing"})
    assert code == 400 and b"Look for trades again" in body
    assert call("/api/options/close", {"id": "nothing"})[0] == 400
    assert call("/api/options/confirm", {"id": "x"}, Origin="http://evil.example")[0] == 403
