"""Feature expressions: turn strings like "log(ad_spend)" or "ad_spend*promo" into columns of A.

Grammar (no eval; only these pieces are allowed):

    expr  := power ('*' power)*                 interaction / product
    power := atom ('^' INT)?                    integer power, e.g. x^2
    atom  := FUNC '(' expr (',' NUMBER)? ')'    log, sqrt, exp, sin, cos, center
           | COLUMN | '(' expr ')'

    sin(t, P) / cos(t, P) mean sin(2*pi*t / P): a Fourier term with period P.
    center(e) subtracts the mean of e *on the training data*. That mean is stored, so
    predictions on new data are centered the same way.

An expression that exactly equals a column name is always that column, so names with
odd characters (spaces, colons) still work as plain inputs.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

_TOKEN = re.compile(r"\s*(?:(?P<num>\d+(?:\.\d*)?|\.\d+)|(?P<name>[A-Za-z_][A-Za-z0-9_.]*)|(?P<op>[()*^,]))")
_FUNCS = {"log", "sqrt", "exp", "sin", "cos", "center"}


# ---- expression tree ---------------------------------------------------------
@dataclass(frozen=True)
class Col:
    name: str

    def eval(self, data, centers):
        return np.asarray(data[self.name], dtype=float)

    def __str__(self):
        return self.name


@dataclass(frozen=True)
class Func:
    fn: str
    arg: object
    period: float | None = None

    def eval(self, data, centers):
        v = self.arg.eval(data, centers)
        if self.fn == "center":
            key = str(self.arg)
            if key not in centers:  # only happens while fitting on training data
                centers[key] = float(v.mean())
            return v - centers[key]
        if self.fn == "log" and np.any(v <= 0):
            raise ValueError(f"log({self.arg}) needs positive values; min is {v.min():g}")
        if self.fn == "sqrt" and np.any(v < 0):
            raise ValueError(f"sqrt({self.arg}) needs non-negative values; min is {v.min():g}")
        if self.period is not None:
            v = 2.0 * np.pi * v / self.period
        return getattr(np, self.fn)(v)

    def __str__(self):
        p = f", {self.period:g}" if self.period is not None else ""
        return f"{self.fn}({self.arg}{p})"


@dataclass(frozen=True)
class Pow:
    base: object
    k: int

    def eval(self, data, centers):
        return self.base.eval(data, centers) ** self.k

    def __str__(self):
        b = str(self.base)
        return f"({b})^{self.k}" if isinstance(self.base, Mul) else f"{b}^{self.k}"


@dataclass(frozen=True)
class Mul:
    left: object
    right: object

    def eval(self, data, centers):
        return self.left.eval(data, centers) * self.right.eval(data, centers)

    def __str__(self):
        return f"{self.left}*{self.right}"


def _columns(node, out: list[str]) -> list[str]:
    if isinstance(node, Col):
        if node.name not in out:
            out.append(node.name)
    elif isinstance(node, Func):
        _columns(node.arg, out)
    elif isinstance(node, Pow):
        _columns(node.base, out)
    elif isinstance(node, Mul):
        _columns(node.left, out)
        _columns(node.right, out)
    return out


# ---- parser ------------------------------------------------------------------
class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.toks: list[tuple[str, str]] = []
        pos = 0
        while text[pos:].strip():
            m = _TOKEN.match(text, pos)
            if not m:
                bad = text[pos:].lstrip()[0]
                raise ValueError(f"unexpected character {bad!r} in {text!r}")
            kind = m.lastgroup
            self.toks.append((kind, m.group(kind)))
            pos = m.end()
        self.i = 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else (None, None)

    def take(self, value=None):
        kind, val = self.peek()
        if kind is None or (value is not None and val != value):
            want = repr(value) if value else "more input"
            raise ValueError(f"expected {want} in {self.text!r}")
        self.i += 1
        return kind, val

    def parse(self):
        node = self.expr()
        if self.peek()[0] is not None:
            raise ValueError(f"unexpected {self.peek()[1]!r} in {self.text!r}")
        return node

    def expr(self):
        node = self.power()
        while self.peek()[1] == "*":
            self.take("*")
            node = Mul(node, self.power())
        return node

    def power(self):
        node = self.atom()
        if self.peek()[1] == "^":
            self.take("^")
            kind, val = self.take()
            if kind != "num" or not val.isdigit() or int(val) < 1:
                raise ValueError(f"power must be a positive integer, got {val!r} in {self.text!r}")
            node = Pow(node, int(val))
        return node

    def atom(self):
        kind, val = self.take()
        if val == "(":
            node = self.expr()
            self.take(")")
            return node
        if kind == "name" and self.peek()[1] == "(":
            if val not in _FUNCS:
                raise ValueError(f"unknown function {val!r}; allowed: {sorted(_FUNCS)}")
            self.take("(")
            arg = self.expr()
            period = None
            if self.peek()[1] == ",":
                self.take(",")
                pk, pv = self.take()
                if val not in ("sin", "cos") or pk != "num" or float(pv) <= 0:
                    raise ValueError(f"only sin/cos take a positive period, in {self.text!r}")
                period = float(pv)
            self.take(")")
            return Func(val, arg, period)
        if kind == "name":
            return Col(val)
        raise ValueError(f"unexpected {val!r} in {self.text!r}")


def parse(expr: str, available: Sequence[str] = ()):
    """Parse one feature expression into a tree. Exact column names win over parsing."""
    expr = expr.strip()
    if expr in available:
        return Col(expr)
    return _Parser(expr).parse()


def required_columns(exprs: Sequence[str], available: Sequence[str]) -> list[str]:
    """Raw data columns that a list of expressions reads, in order of first use."""
    out: list[str] = []
    for e in exprs:
        _columns(parse(e, available), out)
    return out


# ---- fitted feature map ------------------------------------------------------
@dataclass(frozen=True)
class Features:
    """Parsed expressions plus any statistics learned from the training data (centers)."""

    nodes: tuple
    names: tuple[str, ...]
    columns: tuple[str, ...]     # raw columns needed to build X
    centers: Mapping[str, float]  # training means used by center(...)

    @classmethod
    def fit(cls, exprs: Sequence[str], data: Mapping[str, np.ndarray]) -> Features:
        available = list(data.keys())
        nodes = tuple(parse(e, available) for e in exprs)
        names = tuple(str(nd) for nd in nodes)
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate features: {sorted(dupes)}")
        cols: list[str] = []
        for nd in nodes:
            _columns(nd, cols)
        missing = [c for c in cols if c not in data]
        if missing:
            raise KeyError(f"unknown column(s) {missing}; available: {available}")
        centers: dict[str, float] = {}
        for nd in nodes:
            nd.eval(data, centers)  # fills centers from the training data
        return cls(nodes, names, tuple(cols), MappingProxyType(centers))

    def transform(self, data: Mapping[str, np.ndarray]) -> np.ndarray:
        """Build the (n, k) input matrix. Reuses the training centers; never refits them."""
        missing = [c for c in self.columns if c not in data]
        if missing:
            raise KeyError(f"missing values for column(s): {missing}")
        cols = []
        for nd, name in zip(self.nodes, self.names):
            v = np.broadcast_to(nd.eval(data, dict(self.centers)), np.shape(data[self.columns[0]]))
            if not np.all(np.isfinite(v)):
                raise ValueError(f"feature {name!r} produced non-finite values")
            cols.append(v)
        return np.column_stack(cols).astype(float)
