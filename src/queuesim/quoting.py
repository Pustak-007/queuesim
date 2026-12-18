"""From a policy's quotes to orders on the engine (docs/replay-rule.md, section 2).

`Quoter` keeps at most one order per side. A new target price or size cancels the resting order, and the
new order goes out only when the venue has confirmed the cancel or filled the order, so two orders never
rest on one side. A target that does not change leaves the order and its place in the queue alone. The
quoter keeps its own account from the venue's messages; the harnesses compare it with the engine's.

`targets` turns a policy's bid and ask (dollars, NaN = none) into prices on the tick grid, rounded away
from the middle, moved one tick inside the others' best when they would cross it, and sized.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from queuesim.hjb import Solution
from queuesim.model import Array, hamiltonian_ask, hamiltonian_bid
from queuesim.paper_mc import Policy, _interp_rows, avellaneda_stoikov, myopic
from queuesim.spec import (
    ASK,
    BID,
    CANCEL_REJECT,
    CANCELED,
    FILL,
    LOTS_PER_SHARE,
    MARKET,
    ONE,
    REJECT,
    SETTLE,
)

Target = tuple[int, int] | None  # (price, size in lots) or no order


def optimal_any_q(sol: Solution) -> Policy:
    """The optimal quotes of `paper_mc.optimal`, also for inventory between two levels of the grid:
    V linear in q there (as `hjb.quotes_at`), and a bid only if q + Delta <= Q (an ask if q - Delta >= -Q).
    On the grid the numbers are those of `paper_mc.optimal`, bit for bit."""
    par = sol.params
    grid = sol.quotes
    nq = len(sol.q)

    def v_at(m: float, p: Array, x: Array) -> Array:
        i = np.clip(np.floor(x + 1e-9).astype(np.int64), 0, nq - 1)
        w = np.clip(x - i, 0.0, 1.0)
        w = np.where(w < 1e-9, 0.0, w)
        out = _interp_rows(sol, m, p, i)
        frac = w > 0
        if frac.any():
            hi = np.minimum(i[frac] + 1, nq - 1)
            out[frac] = (1.0 - w[frac]) * out[frac] + w[frac] * _interp_rows(sol, m, p[frac], hi)
        return out

    def quote(n: float, t: float, p: Array, q: Array) -> tuple[Array, Array]:
        x = (q + par.Q) / par.Delta
        if np.any((x < -1e-9) | (x > nq - 1 + 1e-9)):
            raise ValueError("inventory beyond the bound")
        v = v_at(n, p, x)
        bid = np.full_like(p, np.nan)
        ask = np.full_like(p, np.nan)
        up = q + par.Delta <= par.Q + 1e-9
        down = q - par.Delta >= -par.Q - 1e-9
        if up.any():
            zb = (v[up] - v_at(n, p[up], x[up] + 1.0)) / par.Delta
            bid[up] = hamiltonian_bid(par, t, p[up], zb, grid)[1]
        if down.any():
            za = (v[down] - v_at(n, p[down], x[down] - 1.0)) / par.Delta
            ask[down] = hamiltonian_ask(par, t, p[down], za, grid)[1]
        return bid, ask

    return Policy("optimal", quote, bounded=True)


def policies(sol: Solution) -> list[Policy]:
    """The four policies of the rule, in its order."""
    par = sol.params
    unbounded = myopic(par, sol.quotes)
    bounded = myopic(par, sol.quotes, bounded=True)
    return [
        optimal_any_q(sol),
        Policy("myopic_unbounded", unbounded.quote, bounded=False),
        Policy("myopic_bounded", bounded.quote, bounded=True),
        avellaneda_stoikov(par),
    ]


@dataclass(frozen=True)
class Sizing:
    """`bridge`: the Monte Carlo's convention (one order of `room x Delta` per step, or `unbounded`
    lots); otherwise `Delta`-sized orders cut to the room."""

    delta_lots: int
    bound_lots: int
    bridge: bool = False
    unbounded_lots: int = 10**4 * 10 * LOTS_PER_SHARE


@dataclass
class Moves:
    """What `targets` had to change, counted."""

    inside: int = 0  # moved one tick inside the others' best
    no_room: int = 0


def targets(
    bid: float,
    ask: float,
    position: int,
    bounded: bool,
    tick: int,
    sizing: Sizing,
    best: tuple[int | None, int | None] = (None, None),
    away: bool = True,
    moves: Moves | None = None,
) -> tuple[Target, Target]:
    """Prices on the tick grid (bid down and ask up with `away`, else to the nearest tick), kept in
    [tick, 1 - tick], one tick inside the others' best when they would cross it; sizes by `sizing`.

    `best` is the others' (best bid, best ask) as the strategy sees them; None if unknown or empty.
    """
    out: list[Target] = [None, None]
    for side, quote in ((BID, bid), (ASK, ask)):
        if math.isnan(quote):
            continue
        x = quote * ONE / tick
        k = (math.floor(x + 1e-09) if side == BID else math.ceil(x - 1e-09)) if away else math.floor(x + 0.5)
        if side == BID and k < 1:
            continue  # a bid at zero buys nothing
        k = min(max(k, 1), ONE // tick - 1)
        price = k * tick
        other = best[ASK] if side == BID else best[BID]
        if other is not None and (price >= other if side == BID else price <= other):
            price = other - tick if side == BID else other + tick
            if not 0 < price < ONE:
                continue
            if moves is not None:
                moves.inside += 1
        if bounded:
            room = sizing.bound_lots - position if side == BID else sizing.bound_lots + position
            if room <= 0:
                if moves is not None:
                    moves.no_room += 1
                continue
            size = room if sizing.bridge else min(sizing.delta_lots, room)
        else:
            size = sizing.unbounded_lots if sizing.bridge else sizing.delta_lots
        out[side] = (price, size)
    return out[BID], out[ASK]


@dataclass
class _Side:
    order_id: int = 0  # 0: no order
    target: Target = None  # what the resting order was placed for
    remaining: int = 0
    cancelling: bool = False


@dataclass
class Fill:
    time: int  # when the strategy heard of it
    side: int
    price: int
    size: int
    net_fee: int  # cash units: fee paid, or minus the rebate
    maker: bool


@dataclass
class Quoter:
    """One order per side on one engine; its own account from the venue's messages.

    Cash in 1e-8 dollars (price x lots), position in lots. `settled_cash` adds the settlement payment.
    """

    engine: object
    post_only: bool = True
    sides: list[_Side] = field(default_factory=lambda: [_Side(), _Side()])
    wanted: list[Target] = field(default_factory=lambda: [None, None])
    next_id: int = 1
    position: int = 0
    cash: int = 0
    fills: list[Fill] = field(default_factory=list)
    counts: Counter[str] = field(default_factory=Counter)
    done: bool = False
    outcome: int | None = None
    position_at_settle: int = 0
    cash_before_settle: int = 0

    def want(self, side: int, target: Target) -> None:
        """Ask for `target` on `side`; acts at once if it can."""
        self.wanted[side] = None if self.done else target
        self._act(side)

    def _act(self, side: int) -> None:
        s = self.sides[side]
        target = self.wanted[side]
        if s.order_id:
            if not s.cancelling and target != s.target:
                self.engine.cancel(s.order_id)  # type: ignore[attr-defined]
                s.cancelling = True
                self.counts["cancels"] += 1
            return
        if target is None or self.done:
            return
        price, size = target
        self.engine.place(self.next_id, side, price, size, self.post_only)  # type: ignore[attr-defined]
        self.sides[side] = _Side(self.next_id, target, size)
        self.next_id += 1
        self.counts["orders"] += 1

    def _side_of(self, order_id: int) -> int | None:
        for side in (BID, ASK):
            if self.sides[side].order_id == order_id:
                return side
        return None

    def hear(self, m: tuple[int, ...]) -> bool:
        """Takes one message; True if the position changed (the caller may want new quotes)."""
        kind = m[1]
        if kind == MARKET:
            if m[2] == SETTLE:
                self.done = True
                self.wanted = [None, None]
                self.outcome = m[5]
                self.position_at_settle = self.position
                self.cash_before_settle = self.cash
                self.cash += self.position * m[5] * ONE
                self.position = 0
            return False
        if kind == FILL:
            side = self._side_of(m[2])
            if side is None:
                raise AssertionError(f"fill of an unknown order {m[2]}")
            price, size, net_fee, maker = m[3], m[4], m[5], bool(m[6])
            s = self.sides[side]
            s.remaining -= size
            if s.remaining < 0:
                raise AssertionError("filled more than the order's size")
            self.position += size if side == BID else -size
            self.cash += -price * size if side == BID else price * size
            self.cash -= net_fee
            self.fills.append(Fill(m[0], side, price, size, net_fee, maker))
            self.counts["fills"] += 1
            if s.remaining == 0:
                # The target was sized for the position before the fill: wait for new targets.
                self.sides[side] = _Side()
                self.wanted[side] = None
            return True
        if kind == CANCELED:
            side = self._side_of(m[2])
            if side is not None:
                self.sides[side] = _Side()
                self.counts[f"canceled_{m[4]}"] += 1
                self._act(side)
            return False
        if kind == REJECT:
            side = self._side_of(m[2])
            if side is not None:
                self.sides[side] = _Side()  # tried again at the next change of target or quotes
                self.counts[f"rejected_{m[3]}"] += 1
            return False
        if kind == CANCEL_REJECT:
            self.counts["cancel_rejects"] += 1  # the order was filled before the cancel reached it
        return False

    def retry(self) -> None:
        """Acts on both sides again (after a refusal the target may still be wanted)."""
        for side in (BID, ASK):
            self._act(side)
