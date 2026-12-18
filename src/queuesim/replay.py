"""One episode of the capture replay (docs/replay-rule.md, sections 4.3-4.6).

The strategy knows only its messages: the others' book as it hears of it (one feed latency late), its
fills and cancels, and timers (every second, at gap starts and ends, at T). `p` is the middle of its view
of the others' best bid and ask; with one side empty or a spread above 0.10 there is no `p` and it holds
no orders. It recomputes its quotes when `p` or its position changes and at every timer. In a gap it
cancels and waits. At T it cancels both orders and, once they are gone, unwinds with one order that
crosses the others' book as far as needed (taker, fees paid); what the book cannot take is valued at the
worst price.

The measures use the others' book at the venue (not the strategy's view): the middle just before a fill
for the spread term, the middle at T for the marked PnL, the middle at fill time plus h for markouts.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from queuesim.adapter import Episode
from queuesim.engine import Engine
from queuesim.hjb import Solution
from queuesim.paper_mc import Policy
from queuesim.quoting import Moves, Quoter, Sizing, targets
from queuesim.spec import (
    ASK,
    BID,
    CANCELED,
    CASH_PER_SHARE,
    FILL,
    LEVEL,
    LOTS_PER_SHARE,
    MARKET,
    ONE,
    TIMER,
    TRADE,
    Config,
    WhyCanceled,
)

SECOND = 1_000_000_000
MAX_SPREAD = 100_000  # 0.10 dollar in millionths
HORIZONS_S = (1, 10, 60, 300)
_GAP_START, _GAP_END, _END, _TICK = 0, 1, 2, 3  # kinds of timers (id = 4 * number + kind)


def mid_series(events: list[tuple[int, int, int, int, int]]) -> tuple[list[int], list[float]]:
    """The others' middle (dollars; NaN with one side empty) after all events of each distinct time."""
    book: dict[tuple[int, int], int] = {}
    times: list[int] = []
    mids: list[float] = []
    for i, (t, kind, side, price, size) in enumerate(events):
        if kind == LEVEL:
            if size:
                book[(side, price)] = size
                other = 1 - side  # the newer level removes the opposite levels it crosses (engine rule L)
                for s, p in [k for k in book if k[0] == other]:
                    if (side == BID and p <= price) or (side == ASK and p >= price):
                        del book[(s, p)]
            else:
                book.pop((side, price), None)
        elif kind == TRADE:
            passive = 1 - side
            left = book.get((passive, price), 0) - size
            if left > 0:
                book[(passive, price)] = left
            else:
                book.pop((passive, price), None)
        if i + 1 < len(events) and events[i + 1][0] == t:
            continue
        bids = [p for (s, p) in book if s == BID]
        asks = [p for (s, p) in book if s == ASK]
        mid = (max(bids) + min(asks)) / 2 / ONE if bids and asks else math.nan
        times.append(t)
        mids.append(mid)
    return times, mids


def mid_before(times: list[int], mids: list[float], t: int) -> float:
    i = bisect_left(times, t) - 1
    return mids[i] if i >= 0 else math.nan


def mid_at(times: list[int], mids: list[float], t: int) -> float:
    i = bisect_right(times, t) - 1
    return mids[i] if i >= 0 else math.nan


@dataclass
class EpisodeResult:
    executable: float  # dollars, after unwinding
    marked: float  # dollars, inventory at the middle at T
    spread: float
    inventory: float
    rebates: float
    unwinding: float
    fills: int  # maker fills before unwinding
    volume: float  # shares
    q_T: float  # shares, before unwinding
    left_over: float  # shares the book could not take when unwinding
    markouts: dict[int, list[tuple[float, float]]]  # horizon -> (per share, shares)
    counts: Counter[str] = field(default_factory=Counter)


@dataclass
class View:
    """The others' book as the strategy hears of it."""

    book: dict[tuple[int, int], int] = field(default_factory=dict)

    def apply(self, what: int, side: int, price: int, size: int) -> None:
        if what == LEVEL:
            if size:
                self.book[(side, price)] = size
                other = 1 - side
                for key in [k for k in self.book if k[0] == other]:
                    if (side == BID and key[1] <= price) or (side == ASK and key[1] >= price):
                        del self.book[key]
            else:
                self.book.pop((side, price), None)
        elif what == TRADE:
            passive = 1 - side
            left = self.book.get((passive, price), 0) - size
            if left > 0:
                self.book[(passive, price)] = left
            else:
                self.book.pop((passive, price), None)

    def best(self) -> tuple[int | None, int | None]:
        bids = [p for (s, p) in self.book if s == BID]
        asks = [p for (s, p) in self.book if s == ASK]
        return (max(bids) if bids else None, min(asks) if asks else None)


def run_episode(
    episode: Episode,
    policy: Policy,
    sol: Solution,
    config: Config,
    horizon_ns: int,
    away: bool = True,
) -> EpisodeResult:
    """One policy on one episode. `horizon_ns` is the real length of the model's [0, 1]."""
    par = sol.params
    n_t = len(sol.t) - 1
    if episode.end != horizon_ns:
        raise ValueError("the episode's length is not the horizon")
    engine = Engine(config, episode.events, readable_errors=False)
    quoter = Quoter(engine)
    sizing = Sizing(delta_lots=par.Delta * LOTS_PER_SHARE, bound_lots=par.Q * LOTS_PER_SHARE)
    moves = Moves()
    counts: Counter[str] = Counter()
    lat = config.feed_latency
    for k, (a, b) in enumerate(episode.gaps):
        engine.timer(a + lat, 4 * k + _GAP_START)
        engine.timer(min(b, episode.end) + lat, 4 * k + _GAP_END)
    for s in range(1, horizon_ns // SECOND):
        engine.timer(s * SECOND, 4 * s + _TICK)
    engine.timer(episode.end, _END)
    view = View()
    gaps_open = 0
    stopped = False
    unwind_id: int | None = None
    marked_at: tuple[int, int] | None = None  # cash and position when unwinding began
    left_over = 0
    last: tuple[float, int] | None = None

    def requote(now: int) -> None:
        nonlocal last
        best = view.best()
        b, a = best
        if gaps_open or b is None or a is None or a - b > MAX_SPREAD:
            quoter.want(BID, None)
            quoter.want(ASK, None)
            last = None
            counts["no_price"] += 1
            return
        mid = (b + a) / 2 / ONE
        p = min(max(mid, par.p_min), par.p_max)
        t = min(now / horizon_ns, 1.0)
        q = quoter.position / LOTS_PER_SHARE
        bid, ask = policy.quote(t * n_t, t, np.array([p]), np.array([q]))
        tb, ta = targets(
            float(bid[0]),
            float(ask[0]),
            quoter.position,
            policy.bounded,
            config.tick,
            sizing,
            best,
            away,
            moves,
        )
        quoter.want(BID, tb)
        quoter.want(ASK, ta)
        last = (mid, quoter.position)
        counts["quotes"] += 1

    while (m := engine.next()) is not None:
        kind = m[1]
        timer = False
        if kind == MARKET:
            view.apply(m[2], m[3], m[4], m[5])
        elif kind == TIMER:
            timer = True
            what = m[2] % 4
            if what == _GAP_START:
                gaps_open += 1
                counts["gaps"] += 1
            elif what == _GAP_END:
                gaps_open -= 1
            elif what == _END:
                stopped = True
                quoter.want(BID, None)
                quoter.want(ASK, None)
        else:
            if kind == FILL and m[2] == unwind_id:
                counts["unwind_fills"] += 1
            elif kind == FILL and gaps_open:
                counts["fills_in_gaps"] += 1
            if kind == CANCELED and m[2] == unwind_id and m[4] == WhyCanceled.TOOK:
                left_over = m[3]
            quoter.hear(m)
        if stopped:
            free = not quoter.sides[BID].order_id and not quoter.sides[ASK].order_id
            if free and marked_at is None:
                marked_at = (quoter.cash, quoter.position)
                if quoter.position:
                    side = ASK if quoter.position > 0 else BID
                    price = config.tick if side == ASK else ONE - config.tick
                    unwind_id = quoter.next_id
                    quoter.post_only = False
                    quoter.want(side, (price, abs(quoter.position)))
                    quoter.wanted[side] = None  # once only
            continue
        if timer or last is None or view_changed(view, last, quoter.position):
            requote(m[0])
    if marked_at is None:
        raise AssertionError("the episode ended before the strategy could stop")
    account = engine.account()
    if account[0] != quoter.cash or account[1] != quoter.position:
        raise AssertionError("the quoter's account differs from the engine's")
    return _measure(episode, quoter, marked_at, unwind_id, left_over, lat, counts, moves)


def view_changed(view: View, last: tuple[float, int], position: int) -> bool:
    b, a = view.best()
    if b is None or a is None:
        return True
    return (b + a) / 2 / ONE != last[0] or position != last[1]


def _measure(
    episode: Episode,
    quoter: Quoter,
    marked_at: tuple[int, int],
    unwind_id: int | None,
    left_over: int,
    lat: int,
    counts: Counter[str],
    moves: Moves,
) -> EpisodeResult:
    times, mids = mid_series(episode.events)
    mid_T = mid_at(times, mids, episode.end)
    cash_T, position_T = marked_at
    q_T = position_T / LOTS_PER_SHARE
    if position_T and math.isnan(mid_T):
        counts["no_middle_at_T"] += 1
    marked = cash_T / CASH_PER_SHARE + (q_T * mid_T if position_T else 0.0)
    left_shares = left_over / LOTS_PER_SHARE
    short = position_T < 0
    executable = quoter.cash / CASH_PER_SHARE - (left_shares if short else 0.0)
    spread = rebates = volume = 0.0
    fills = 0
    markouts: dict[int, list[tuple[float, float]]] = {h: [] for h in HORIZONS_S}
    for f in quoter.fills:
        if not f.maker:
            continue
        venue_t = f.time - lat
        shares = f.size / LOTS_PER_SHARE
        sign = 1.0 if f.side == BID else -1.0
        mid = mid_before(times, mids, venue_t)
        if math.isnan(mid):
            counts["fills_without_middle"] += 1
        else:
            spread += sign * (mid - f.price / ONE) * shares
        rebates += max(0, -f.net_fee) / CASH_PER_SHARE
        volume += shares
        fills += 1
        for h in HORIZONS_S:
            later = venue_t + h * SECOND
            if later > episode.last:
                counts[f"markout_{h}s_past_end"] += 1
                continue
            m = mid_at(times, mids, later)
            if math.isnan(m):
                counts[f"markout_{h}s_without_middle"] += 1
                continue
            markouts[h].append((sign * (m - f.price / ONE), shares))
    counts["left_over_lots"] += left_over
    counts["moved_inside"] += moves.inside
    counts.update({k: v for k, v in quoter.counts.items()})
    return EpisodeResult(
        executable=executable,
        marked=marked,
        spread=spread,
        inventory=marked - spread - rebates,
        rebates=rebates,
        unwinding=executable - marked,
        fills=fills,
        volume=volume,
        q_T=q_T,
        left_over=left_shares,
        markouts=markouts,
        counts=counts,
    )
