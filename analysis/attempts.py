"""Remembers every strategy tried, in a JSON file on this computer.

The more strategies are tried on one stock, the likelier one looks good by luck, so the verdict
needs to know how many there have been. It also remembers which days each one saw, so a final test
is only taken once on the same days.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from trading.rules import TIMEFRAMES


class Attempts:
    def __init__(self, path):
        self.path = Path(path)
        self.items: list[dict] = json.loads(self.path.read_text()) if self.path.exists() else []

    @staticmethod
    def _key(item: dict) -> str:
        """Grading the same strategy against another market is a second chance to pass, so it is
        another try. Tests from before there was a choice used the S&P 500."""
        market = [item["market"]] if item.get("market", "sp500") != "sp500" else []
        return json.dumps([sorted(Attempts._stocks(item)), item["timeframe"], item["strategy"], *market],
                          sort_keys=True)

    @staticmethod
    def _stocks(item: dict) -> list[str]:
        """The stocks a test used. Tests from before groups existed only say which one."""
        return item.get("stocks") or [item["stock"]]

    def _on(self, stocks: list[str]) -> list[dict]:
        """Tests that used any of these stocks, alone or in a group."""
        return [i for i in self.items if set(self._stocks(i)) & set(stocks)]

    def tries(self, stocks: list[str], timeframe: str, strategy: dict,
              market: str = "sp500") -> int:
        """Different strategies tried on any of these stocks, counting this one. Testing the same one
        again, or with another trading cost, is not a new try."""
        new = self._key({"stocks": stocks, "timeframe": timeframe, "strategy": strategy,
                         "market": market})
        return self._count(new, stocks, strategy, "")

    def _searched(self, stocks: list[str], strategy: dict, since: str) -> int:
        """How many variations were searched to arrive at this strategy, if the tool found it."""
        return max((i["search"]["tried"] for i in self._on(stocks) if i.get("search")
                    and i["search"]["strategy"] == strategy
                    and self._seen_to(i) >= since), default=0)

    def _count(self, new: str, stocks: list[str], strategy: dict, since: str) -> int:
        """Different strategies that saw days from `since` on, with `new`. One that came out of a
        search brings along every variation it was picked from."""
        extra = {new: self._searched(stocks, strategy, since)}
        for i in self._on(stocks):
            if self._seen_to(i) >= since:
                key = self._key(i)
                extra[key] = max(extra.get(key, 0), i.get("searched", 0))
        return len(extra) + sum(extra.values())

    @staticmethod
    def _seen_to(item: dict) -> str:
        """Last day a test saw. Tests from before the final test existed saw every day."""
        return item.get("seen_to") or item["when"][:10]

    def last_final(self, stock: str, timeframe: str) -> str | None:
        """Last day seen by a final test on this stock's price history, or None. 5- and 10-minute
        bars are the same history, so they share one final test."""
        span = TIMEFRAMES[timeframe].span
        return max((self._seen_to(i) for i in self._on([stock]) if i.get("stage") == "final"
                    and TIMEFRAMES[i["timeframe"]].span == span), default=None)

    def looks(self, stocks: list[str], timeframe: str, strategy: dict, since: str,
              market: str = "sp500") -> int:
        """Different strategies that have seen any of these stocks on or after the day `since`, counting
        this one. Practice stops before the locked days, but a test at another bar size, or one
        from before the final test existed, may have seen them."""
        new = self._key({"stocks": stocks, "timeframe": timeframe, "strategy": strategy,
                         "market": market})
        return self._count(new, stocks, strategy, since)

    def add(self, result: dict) -> None:
        item = {"when": datetime.now().isoformat(" ", "minutes"),
                **{k: result[k] for k in ("stock", "stocks", "timeframe", "strategy", "text", "cost", "stage",
                                          "seen_to")},
                "label": result["verdict"]["label"], "title": result["verdict"]["title"],
                "n": result["trades"]["n"], "net": result["trades"]["net"],
                "market": result.get("market", "sp500")}
        found = self._searched(item["stocks"], item["strategy"], "")
        if found and item["stage"] == "practice":
            item["searched"] = found
        better = result.get("improve")
        if better and better["strategy"]:
            item["search"] = {"strategy": better["strategy"], "tried": better["tried"]}
        self.items = [i for i in self.items if self._key(i) != self._key(item)
                      or i.get("stage") != item["stage"]] + [item]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.items, indent=1))
        tmp.replace(self.path)
