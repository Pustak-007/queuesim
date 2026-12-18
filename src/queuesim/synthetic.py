"""Order books driven by the paper's own model (docs/replay-rule.md, section 3).

The price path is the Monte Carlo's own (same seed, same stream), so that a run on the engine can be
compared with `paper_mc.simulate` path by path in its prices and outcomes. The others' aggressive orders
carry the paper's fill intensities: within a step, sell orders arrive at rate `Lambda^b(t, p, c)` with a
limit `R` such that `P(R <= x) = Lambda^b(x) / Lambda^b(c)`, so a bid at `pi <= c` is met at rate
`Lambda^b(pi)`. Buy orders likewise. The stream does not depend on what the strategy does.

Two books are built from these orders:

- **no book** (`bare_events`): each order is one TRADE at its limit rounded to the tick, standing for the
  order that in the world without us met nobody; the engine fills a quote it reaches (rule T).
- **sweep book** (`sweep_events`): the others rest `D` on ten ticks each side of `p`, with churn; an order
  takes every level it reaches, and the levels are refilled one nanosecond later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from queuesim.model import Array, Params, intensity_ask, intensity_bid, varsigma
from queuesim.paper_mc import SEED
from queuesim.spec import ASK, BID, LEVEL, LOTS_PER_SHARE, ONE, SETTLE, TRADE

HOUR_NS = 3_600 * 10**9  # one model time unit (docs/replay-rule.md, section 3.1)
CAP = 0.05  # caps of the limits: p + CAP for sell orders, p - CAP for buy orders
STREAM_SEED = 20261219  # the others' orders; the prices and outcomes use paper_mc.SEED

Event = tuple[int, int, int, int, int]


@dataclass(frozen=True)
class Paths:
    """Prices at the start of each step (`p[n]`, n = 0..N; `p[N]` is p_T) and the outcomes."""

    p: Array  # shape (n_steps + 1, n_paths)
    y: Array  # 0.0 or 1.0 per path
    step_ns: int

    @property
    def n_steps(self) -> int:
        return self.p.shape[0] - 1

    @property
    def n_paths(self) -> int:
        return self.p.shape[1]


def price_paths(par: Params, n_paths: int, n_steps: int, seed: int = SEED, p0: float = 0.5) -> Paths:
    """The same prices and outcomes as `paper_mc.simulate(par, ..., n_paths, n_steps, seed)`.

    That function spawns its children from SeedSequence(seed) and uses child 0 for the prices and
    child 1 for the outcome; spawned children do not depend on how many are spawned, so two children
    suffice here.
    """
    children = np.random.SeedSequence(seed).spawn(2)
    prices = np.random.default_rng(children[0])
    outcome = np.random.default_rng(children[1])
    h = par.T / n_steps
    out = np.empty((n_steps + 1, n_paths))
    p = np.full(n_paths, p0)
    out[0] = p
    for n in range(n_steps):
        s = varsigma(par, n * h, p)
        p = np.clip(p + s * np.sqrt(h) * prices.standard_normal(n_paths), par.p_min, par.p_max)
        out[n + 1] = p
    y = (outcome.random(n_paths) < p).astype(np.float64)
    if HOUR_NS % n_steps:
        raise ValueError("the step must be a whole number of nanoseconds")
    return Paths(out, y, HOUR_NS // n_steps)


@dataclass
class Orders:
    """The others' aggressive orders on one path, in time order: aggressor side and limit price."""

    time: NDArray[np.int64]
    side: NDArray[np.int64]  # BID: a buyer (meets asks), ASK: a seller (meets bids)
    limit: Array  # dollars
    step: NDArray[np.int64]
    counts: dict[str, int] = field(default_factory=dict)


def _solve_increasing(f, target: Array, lo: Array, hi: Array, iterations: int = 60) -> Array:  # type: ignore[no-untyped-def]
    """x in [lo, hi] with f(x) = target for an increasing f, by bisection (vectorised)."""
    lo, hi = lo.copy(), hi.copy()
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        below = f(mid) < target
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5 * (lo + hi)


def aggressive_orders(
    par: Params,
    p: Array,
    step_ns: int,
    rng: np.random.Generator,
    caps: tuple[Array, Array] | None = None,
) -> Orders:
    """Sell and buy orders of one path whose limits follow the paper's intensities.

    `p` holds the prices of the steps (length n_steps; p[n] for step n). `caps` gives per step the
    highest limit of a sell order and the lowest of a buy order; by default p +- CAP.
    """
    n_steps = len(p)
    h = par.T / n_steps
    t: Array = np.arange(n_steps, dtype=np.float64) * h
    if caps is None:
        cap_b = np.minimum(p + CAP, par.p_max)
        cap_a = np.maximum(p - CAP, par.p_min)
    else:
        cap_b, cap_a = caps
    parts = []
    for side in (ASK, BID):  # sellers first, then buyers; sorted by time below
        # rate of sell orders reaching down to their cap, or of buy orders reaching up to theirs
        top = intensity_bid(par, t, p, cap_b) if side == ASK else intensity_ask(par, t, p, cap_a)
        top = np.where(np.isfinite(top) & (top > 0), top, 0.0)
        count = rng.poisson(top * h)
        step = np.repeat(np.arange(n_steps), count)
        u = rng.random(len(step))
        offset = rng.integers(1, step_ns - 1, len(step))  # strictly inside the step
        tt, pp = t[step], p[step]
        if side == ASK:
            goal = np.log(u) + np.log(top[step])

            def f(x: Array, tt: Array = tt, pp: Array = pp) -> Array:
                return np.log(intensity_bid(par, tt, pp, x))

            limit = _solve_increasing(f, goal, np.full(len(step), 1e-12), cap_b[step].copy())
        else:
            goal = -(np.log(u) + np.log(top[step]))

            def f(x: Array, tt: Array = tt, pp: Array = pp) -> Array:
                return -np.log(intensity_ask(par, tt, pp, x))

            limit = _solve_increasing(f, goal, cap_a[step].copy(), np.full(len(step), 1.0 - 1e-12))
        parts.append((step * step_ns + offset, np.full(len(step), side), limit, step))
    time = np.concatenate([x[0] for x in parts]).astype(np.int64)
    order = np.argsort(time, kind="stable")
    return Orders(
        time[order],
        np.concatenate([x[1] for x in parts]).astype(np.int64)[order],
        np.concatenate([x[2] for x in parts])[order],
        np.concatenate([x[3] for x in parts]).astype(np.int64)[order],
        {"sells": len(parts[0][2]), "buys": len(parts[1][2])},
    )


def to_tick(price: Array, tick: int, up: bool) -> NDArray[np.int64]:
    """Dollars to millionths on the tick grid, rounded up or down; kept inside (0, ONE).

    The small guard (1e-9 of a millionth) keeps a price that is on the grid up to float noise there.
    """
    x = np.asarray(price, dtype=np.float64) * ONE / tick
    k = np.ceil(x - 1e-9) if up else np.floor(x + 1e-9)
    ticks = np.clip(k.astype(np.int64), 1, ONE // tick - 1)
    return ticks * tick


def bare_events(orders: Orders, tick: int, size_lots: int, end_ns: int, outcome: int) -> list[Event]:
    """Each order as one TRADE at its limit on the tick grid (a seller's limit rounded up, a buyer's
    down: a quote on the grid is reached exactly when it is reached by the limit), then SETTLE."""
    sells = orders.side == ASK
    price = np.where(sells, to_tick(orders.limit, tick, True), to_tick(orders.limit, tick, False))
    events: list[Event] = [
        (int(t), TRADE, int(s), int(pr), size_lots)
        for t, s, pr in zip(orders.time, orders.side, price, strict=True)
    ]
    events.append((end_ns, SETTLE, 0, 0, outcome))
    return events


@dataclass(frozen=True)
class SweepBook:
    """The illustrative book of docs/replay-rule.md, section 3.3."""

    depth: int = 100 * LOTS_PER_SHARE  # D = 100 shares
    levels: int = 10
    churn: float = 0.2


def others_best(p: float, tick: int) -> tuple[int, int]:
    """The others' best bid (highest tick strictly below p) and best ask (lowest strictly above)."""
    x = p * ONE / tick
    below = int(np.ceil(x - 1e-9)) - 1
    above = int(np.floor(x + 1e-9)) + 1
    below = min(max(below, 1), ONE // tick - 1)
    above = min(max(above, 1), ONE // tick - 1)
    return below * tick, above * tick


def sweep_events(
    par: Params,
    p: Array,
    step_ns: int,
    tick: int,
    rng: np.random.Generator,
    outcome: int,
    book: SweepBook = SweepBook(),
) -> tuple[list[Event], dict[str, int]]:
    """Events of the sweep book on one path (prices of the steps in `p`, length n_steps)."""
    n_steps = len(p)
    bests = [others_best(float(x), tick) for x in p]
    cap_b = np.array([b for b, _ in bests], dtype=np.float64) / ONE
    cap_a = np.array([a for _, a in bests], dtype=np.float64) / ONE
    orders = aggressive_orders(par, p, step_ns, rng, (cap_b, cap_a))
    churn = rng.random((n_steps, 2 * book.levels))
    fresh = rng.random((n_steps, 2 * book.levels))
    events: list[Event] = []
    depth: dict[tuple[int, int], int] = {}
    counts = {"sweeps": 0, "swept_levels": 0, "churned": 0}
    k = 0  # next order
    top = ONE // tick - 1
    for n in range(n_steps):
        start = n * step_ns
        bid, ask = bests[n]
        want = {(BID, bid - j * tick) for j in range(book.levels) if bid - j * tick >= tick}
        want |= {(ASK, ask + j * tick) for j in range(book.levels) if ask + j * tick <= top * tick}
        for key in sorted(set(depth) - want):  # levels that left the window
            events.append((start, LEVEL, key[0], key[1], 0))
            del depth[key]
        for j, key in enumerate(sorted(want)):
            if key not in depth:
                depth[key] = book.depth
                events.append((start, LEVEL, key[0], key[1], book.depth))
            elif churn[n, j] < book.churn:
                size = max(1, round(book.depth * (0.5 + fresh[n, j])))
                if size != depth[key]:
                    depth[key] = size
                    events.append((start, LEVEL, key[0], key[1], size))
                    counts["churned"] += 1
        while k < len(orders.time) and orders.step[k] == n:
            t, aggressor, limit = int(orders.time[k]), int(orders.side[k]), float(orders.limit[k])
            k += 1
            if aggressor == ASK:  # a seller takes bids at or above its limit, best first
                reach = int(to_tick(np.array([limit]), tick, True)[0])
                hit = sorted((pr for (s, pr) in depth if s == BID and pr >= reach), reverse=True)
                passive = BID
            else:
                reach = int(to_tick(np.array([limit]), tick, False)[0])
                hit = sorted(pr for (s, pr) in depth if s == ASK and pr <= reach)
                passive = ASK
            if not hit:
                continue
            counts["sweeps"] += 1
            counts["swept_levels"] += len(hit)
            for pr in hit:
                events.append((t, TRADE, aggressor, pr, depth[(passive, pr)]))
            for pr in hit:
                events.append((t + 1, LEVEL, passive, pr, book.depth))
                depth[(passive, pr)] = book.depth
    events.sort(key=lambda e: e[0])  # stable: at equal times the order of making stays
    events.append((n_steps * step_ns, SETTLE, 0, 0, outcome))
    counts["orders"] = len(orders.time)
    return events, counts
