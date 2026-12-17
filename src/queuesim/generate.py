"""Random market streams and strategies for tests and benchmarks.

Random tests pass easily if they never reach the rules they are meant to test (most of a random
history can be dead time). So the streams stay on a few price levels around a slowly moving middle,
own orders are placed where the trades happen, and the tests count what the runs reached.
"""

from __future__ import annotations

import random
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from queuesim.spec import (
    ASK,
    BID,
    CANCEL_REJECT,
    CANCELED,
    FILL,
    LEVEL,
    MARKET,
    ONE,
    REJECT,
    SETTLE,
    TIMER,
    TRADE,
)

Event = tuple[int, int, int, int, int]
Message = tuple[int, int, int, int, int, int, int]


def market(
    rng: random.Random,
    n: int,
    tick: int = 10_000,
    width: int = 4,
    settle: bool = True,
    calm: bool = False,
) -> list[Event]:
    """`n` market events on a book of `width` levels a side around a middle that wanders.

    `calm` streams trade less and in smaller sizes, so that queues build up and cancels in them matter.

    Sometimes the middle jumps, and then the new levels cross the old ones (the newer message wins).
    Times advance in small random steps, often by zero, so that ties between events and arrivals occur.
    """
    events: list[Event] = []
    time = 0
    mid = rng.randrange(20, 80) * (ONE // 100)  # a whole cent, so on every tick that divides a cent
    mid -= mid % tick
    lowest, highest = 5 * tick, ONE - 5 * tick
    depth: dict[tuple[int, int], int] = {}
    for _ in range(n):
        time += rng.choice((0, 0, 1, 1, 2, 5, 10))
        r = rng.random()
        if r < 0.03:  # the middle jumps by a few ticks
            mid = min(highest, max(lowest, mid + rng.choice((-3, -2, 2, 3)) * tick))
        elif r < 0.10:
            mid = min(highest, max(lowest, mid + rng.choice((-1, 1)) * tick))
        bids = [p for (s, p) in depth if s == BID]
        asks = [p for (s, p) in depth if s == ASK]
        r = rng.random()
        if r < (0.12 if calm else 0.30) and (bids or asks):  # a trade at the best level of a side
            side = rng.choice([s for s, ps in ((ASK, bids), (BID, asks)) if ps])  # aggressor
            price = max(bids) if side == ASK else min(asks)
            passive = BID if side == ASK else ASK
            most = depth[(passive, price)] // 3 if calm else depth[(passive, price)] + rng.choice((0, 0, 5))
            size = rng.randint(1, max(1, most))
            events.append((time, TRADE, side, price, size))
            left = depth[(passive, price)] - size
            if left > 0:
                depth[(passive, price)] = left
            else:
                del depth[(passive, price)]
        else:  # a level near the middle grows, shrinks or empties
            side = rng.choice((BID, ASK))
            k = rng.randint(1, width)
            price = mid - k * tick if side == BID else mid + k * tick
            price = min(highest, max(lowest, price))
            old = depth.get((side, price), 0)
            choice = rng.random()
            if choice < 0.45:
                size = old + rng.randint(1, 30)
            elif choice < 0.85:
                size = max(0, old - rng.randint(1, 20))
            else:
                size = 0
            events.append((time, LEVEL, side, price, size))
            if size:
                depth[(side, price)] = size
                other = ASK if side == BID else BID
                for s, p in list(depth):
                    if s == other and (p <= price if side == BID else p >= price):
                        del depth[(s, p)]
            else:
                depth.pop((side, price), None)
    if settle:
        events.append((time + rng.choice((0, 1, 50)), SETTLE, 0, 0, rng.randint(0, 1)))
    return events


@dataclass(frozen=True)
class Action:
    time: int  # strategy time at which it is sent
    kind: str  # "place" or "cancel"
    order_id: int
    side: int = BID
    price: int = 0
    size: int = 0
    post_only: bool = False


def schedule(
    rng: random.Random,
    events: list[Event],
    n: int,
    tick: int = 10_000,
    split: int | None = None,
    bad: bool = True,
) -> list[Action]:
    """`n` actions that do not react to anything, near the prices of the stream at their time.

    With `split`, bids stay below and asks above that price, so no order can cross an own order.
    With `bad`, a few orders are malformed on purpose (price off the tick, size 0, ids used twice).
    """
    if not events:
        return []
    end = events[-1][0]
    levels = [(e[0], e[3]) for e in events if e[1] == LEVEL and e[4] > 0] or [(0, ONE // 2)]
    times = [t for t, _ in levels]
    actions: list[Action] = []
    placed: list[int] = []
    next_id = 1
    for _ in range(n):
        time = rng.randint(0, end + 5)
        if placed and rng.random() < 0.3:
            actions.append(Action(time, "cancel", rng.choice([*placed, 10000])))
            continue
        side = rng.choice((BID, ASK))
        # a price where the others were active shortly before
        recent = levels[max(0, bisect_right(times, time) - 8) : max(1, bisect_right(times, time))]
        price = rng.choice(recent)[1] + rng.choice((-1, 0, 0, 0, 0, 1)) * tick
        if split is not None:
            price = min(price, split - tick) if side == BID else max(price, split + tick)
        price = min(ONE - tick, max(tick, price))
        size = rng.randint(1, 40)
        order_id = next_id
        if bad and rng.random() < 0.05:
            price, size, order_id = rng.choice(
                ((price + 1, size, order_id), (price, 0, order_id), (price, size, max(1, next_id - 1)))
            )
        next_id += 1
        placed.append(order_id)
        actions.append(Action(time, "place", order_id, side, price, size, rng.random() < 0.5))
    actions.sort(key=lambda a: a.time)
    return actions


class EngineLike(Protocol):  # the interface both engines share
    now: int

    def next(self) -> Message | None: ...
    def place(self, order_id: int, side: int, price: int, size: int, post_only: bool = False) -> None: ...
    def cancel(self, order_id: int) -> None: ...
    def timer(self, at: int, timer_id: int) -> None: ...
    def orders(self) -> list[tuple[int, int, int, int, int]]: ...
    def account(self) -> tuple[int, int, int, int, int, int, int]: ...
    def depth(self, side: int, price: int) -> int: ...


def run_schedule(
    engine: EngineLike,
    actions: list[Action],
    watch: Callable[[EngineLike, Message], None] | None = None,
) -> list[Message]:
    """Drives an engine with fixed actions: a timer for each distinct time, the actions sent when it
    rings. `watch` sees the engine after every message (tests use it for invariants)."""
    by_time: dict[int, list[Action]] = {}
    for a in actions:
        by_time.setdefault(a.time, []).append(a)
    for k, time in enumerate(sorted(by_time)):
        engine.timer(time, k)
    times = sorted(by_time)
    out: list[Message] = []
    while (m := engine.next()) is not None:
        out.append(m)
        if watch is not None:
            watch(engine, m)
        if m[1] == TIMER:
            for a in by_time[times[m[2]]]:
                if a.kind == "place":
                    engine.place(a.order_id, a.side, a.price, a.size, a.post_only)
                else:
                    engine.cancel(a.order_id)
    return out


@dataclass
class Reacting:
    """A strategy that reacts to what it hears, with its own random numbers: it joins the best
    levels of its own view of the book, cancels, sometimes crosses, and sets timers. Given the same
    messages it does the same things, so two correct engines must stay in step with it."""

    seed: int
    tick: int = 10_000
    cap: int = 20  # at most this many orders it believes live; a quoting strategy keeps few
    rng: random.Random = field(init=False)
    view: dict[tuple[int, int], int] = field(default_factory=dict)
    live: set[int] = field(default_factory=set)
    next_id: int = 1

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def __call__(self, engine: EngineLike, m: Message) -> None:
        kind = m[1]
        if kind == MARKET:
            what, side, price, size = m[2], m[3], m[4], m[5]
            if what == LEVEL:
                if size:
                    self.view[(side, price)] = size
                else:
                    self.view.pop((side, price), None)
            elif what == TRADE:
                passive = BID if side == ASK else ASK
                left = self.view.get((passive, price), 0) - size
                if left > 0:
                    self.view[(passive, price)] = left
                else:
                    self.view.pop((passive, price), None)
        elif (kind in (FILL, CANCELED)) and (kind == CANCELED or self.rng.random() < 0.5):
            self.live.discard(m[2])
        r = self.rng.random()
        if r < 0.25 and len(self.live) >= self.cap:
            engine.cancel(min(self.live))
            self.live.discard(min(self.live))
        elif r < 0.25:
            side = self.rng.choice((BID, ASK))
            prices = [p for (s, p) in self.view if s == side]
            if not prices:
                return
            best = max(prices) if side == BID else min(prices)
            step = self.rng.choice((0, 0, 0, -1, 1, -2))  # mostly join, sometimes better or cross
            price = best + step * self.tick if side == ASK else best - step * self.tick
            price = min(ONE - self.tick, max(self.tick, price))
            engine.place(self.next_id, side, price, self.rng.randint(1, 30), self.rng.random() < 0.1)
            self.live.add(self.next_id)
            self.next_id += 1
        elif r < 0.35 and self.live:
            engine.cancel(self.rng.choice(sorted(self.live)))
        elif r < 0.37:
            engine.timer(engine.now + self.rng.choice((0, 1, 7)), 0)


def run_reacting(
    engine: EngineLike,
    strategy: Callable[[EngineLike, Message], None],
    watch: Callable[[EngineLike, Message], None] | None = None,
) -> list[Message]:
    out: list[Message] = []
    while (m := engine.next()) is not None:
        out.append(m)
        if watch is not None:
            watch(engine, m)
        strategy(engine, m)
    return out


def digest(messages: list[Message]) -> str:
    """sha256 of the messages as little-endian 64-bit integers: "same seed, same bytes"."""
    import hashlib
    import struct

    h = hashlib.sha256()
    for m in messages:
        h.update(struct.pack("<7q", *m))
    return h.hexdigest()


@dataclass
class QuoteAtTouch:
    """Twin of the C++ strategy in cpp/include/queuesim/quote.hpp, line for line: one post-only order
    a side at the best price of its own view, moved by cancel and replace when that price changes.
    It acts only on market data (so refusals cannot make it loop) and stops at settlement."""

    size: int = 10
    view: dict[tuple[int, int], int] = field(default_factory=dict)
    live: dict[int, list[int]] = field(default_factory=dict)  # side -> [id, price, remaining, cancelling]
    next_id: int = 1
    done: bool = False

    def _best(self, side: int) -> int:
        prices = [p for (s, p), size in self.view.items() if s == side and size > 0]
        if not prices:
            return 0
        return max(prices) if side == BID else min(prices)

    def __call__(self, engine: EngineLike, m: Message) -> None:
        kind = m[1]
        if kind == MARKET:
            what, side, price, size = m[2], m[3], m[4], m[5]
            if what == SETTLE:
                self.done = True
            elif what == LEVEL:
                self.view[(side, price)] = size
            else:
                passive = BID if side == ASK else ASK
                self.view[(passive, price)] = max(0, self.view.get((passive, price), 0) - size)
        elif kind in (FILL, CANCELED, REJECT, CANCEL_REJECT):
            for side, o in list(self.live.items()):
                if o[0] != m[2]:
                    continue
                if kind == FILL:
                    o[2] -= m[4]
                    if o[2] == 0:
                        del self.live[side]
                elif kind != CANCEL_REJECT:
                    del self.live[side]
        if kind != MARKET or self.done:
            return
        for side in (BID, ASK):
            target = self._best(side)
            if target == 0:
                continue
            mine = self.live.get(side)
            if mine is None:
                engine.place(self.next_id, side, target, self.size, True)
                self.live[side] = [self.next_id, target, self.size, 0]
                self.next_id += 1
            elif mine[1] != target and not mine[3]:
                engine.cancel(mine[0])
                mine[3] = 1
