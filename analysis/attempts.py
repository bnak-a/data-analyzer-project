"""Remembers every strategy tried, in a JSON file on this computer.

The more strategies are tried on one stock, the likelier one looks good by luck, so the verdict
needs to know how many there have been.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


class Attempts:
    def __init__(self, path):
        self.path = Path(path)
        self.items: list[dict] = json.loads(self.path.read_text()) if self.path.exists() else []

    @staticmethod
    def _key(item: dict) -> str:
        return json.dumps([item["stock"], item["timeframe"], item["strategy"]], sort_keys=True)

    def tries(self, stock: str, timeframe: str, strategy: dict) -> int:
        """Different strategies tried on this stock, counting this one. Testing the same one
        again, or with another trading cost, is not a new try."""
        new = self._key({"stock": stock, "timeframe": timeframe, "strategy": strategy})
        return len({self._key(i) for i in self.items if i["stock"] == stock} | {new})

    def add(self, result: dict) -> None:
        item = {"when": datetime.now().isoformat(" ", "minutes"),
                **{k: result[k] for k in ("stock", "timeframe", "strategy", "text", "cost")},
                "label": result["verdict"]["label"], "title": result["verdict"]["title"],
                "n": result["trades"]["n"], "net": result["trades"]["net"]}
        self.items = [i for i in self.items if self._key(i) != self._key(item)] + [item]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.items, indent=1))
        tmp.replace(self.path)
