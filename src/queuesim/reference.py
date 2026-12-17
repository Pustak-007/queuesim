"""The reference engine: the rules of docs/engine.md written as plainly as possible.

It is slow on purpose. Every step looks at everything again: the list of internal events is sorted
before each pop, the book is a dict that is scanned for the best price, own orders are a list that is
filtered and sorted for each use. The C++ engine must give the same messages, byte for byte.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from queuesim.spec import (
    ACK,
    ASK,
    BID,
    CANCEL_REJECT,
    CANCELED,
    FILL,
    LEVEL,
    MARKET,
    ONE,
    OPTIMISTIC,
    PESSIMISTIC,
    PRO_RATA,
    REJECT,
    SETTLE,
    TIMER,
    TRADE,
    Config,
    Reason,
    WhyCanceled,
    check_events,
    maker_rebate,
    taker_fee,
)

# Classes of internal events. At equal times the smaller class goes first: the venue handles market
# events, then arriving orders and cancels, then messages reach the strategy, then its timers ring.
_MARKET, _ARRIVAL, _DELIVERY, _TIMER = 0, 1, 2, 3

Message = tuple[int, int, int, int, int, int, int]  # (time, kind, five fields)


@dataclass
class _Order:
    id: int
    side: int
    price: int
    remaining: int
    ahead: int  # size of other traders' orders in front of this one at its price


def _other(side: int) -> int:
    return ASK if side == BID else BID


def _at_least_as_good(side: int, price: int, than: int) -> bool:
    """Is `price` at least as good as `than` for the one who rests an order on `side`?
    (Higher for a bid, lower for an ask.) A bid at `price` crosses an ask at `than` exactly then."""
    return price >= than if side == BID else price <= than


class ReferenceEngine:
    """Same interface as queuesim.Engine (the C++ one)."""

    def __init__(self, config: Config, events: Sequence[Sequence[int]]) -> None:
        check_events(config, events)
        self.config = config
        self.now = 0  # the strategy's clock: time of the last message it received
        self._clock = 0  # time of the last internal event
        self._depth: dict[tuple[int, int], int] = {}  # (side, price) -> size of other traders
        self._orders: list[_Order] = []  # resting own orders, in the order they arrived
        self._ids: set[int] = set()  # ids of all orders that reached the venue
        self._settled = False
        self._seq = 0
        # Accounts: ours, the other traders', the venue's. Cash in 1e-8 dollars, shares in lots.
        self.cash = self.position = self.fees = self.rebates = 0
        self.others_cash = self.others_position = self.venue_cash = 0
        # Internal events: (time, class, number, part, payload); the first four are unique.
        self._queue: list[tuple[int, int, int, int, tuple[int, ...]]] = [
            (e[0], _MARKET, i, 0, tuple(e)) for i, e in enumerate(events)
        ]

    # ---- what a strategy may do ----

    def next(self) -> Message | None:
        """Runs the venue until the next message reaches the strategy and returns it."""
        while self._queue:
            self._queue.sort()
            time, kind, number, _, payload = self._queue.pop(0)
            if time < self._clock:
                raise AssertionError("the clock went back")
            self._clock = time
            if kind == _MARKET:
                self._market(time, number, payload)
            elif kind == _ARRIVAL:
                self._arrival(time, number, payload)
            else:
                self.now = time
                return (time, *payload)  # type: ignore[return-value]
        return None

    def place(self, order_id: int, side: int, price: int, size: int, post_only: bool = False) -> None:
        """Sends an order; it reaches the venue one order latency after the strategy's clock."""
        self._seq += 1
        at = self.now + self.config.order_latency
        self._queue.append((at, _ARRIVAL, self._seq, 0, (0, order_id, side, price, size, int(post_only))))

    def cancel(self, order_id: int) -> None:
        self._seq += 1
        at = self.now + self.config.cancel_latency
        self._queue.append((at, _ARRIVAL, self._seq, 0, (1, order_id)))

    def timer(self, at: int, timer_id: int) -> None:
        """Asks for a TIMER message at time `at` (not before the strategy's clock)."""
        if at < self.now:
            raise ValueError("a timer in the past")
        self._seq += 1
        self._queue.append((at, _TIMER, self._seq, 0, (TIMER, timer_id, 0, 0, 0, 0)))

    # ---- for tests only: a strategy must not look at these ----

    def orders(self) -> list[tuple[int, int, int, int, int]]:
        return [(o.id, o.side, o.price, o.remaining, o.ahead) for o in self._orders]

    def depth(self, side: int, price: int) -> int:
        return self._depth.get((side, price), 0)

    def account(self) -> tuple[int, int, int, int, int, int, int]:
        return (
            self.cash,
            self.position,
            self.fees,
            self.rebates,
            self.others_cash,
            self.others_position,
            self.venue_cash,
        )

    # ---- the venue ----

    def _send(self, time: int, origin: int, part: int, message: tuple[int, ...]) -> int:
        """A message made at venue time `time` reaches the strategy one feed latency later. Messages
        of one moment keep the order in which the venue made them. Returns the next part number."""
        plain = tuple(int(x) for x in message)  # enum members become plain numbers
        self._queue.append((time + self.config.feed_latency, _DELIVERY, origin, part, plain))
        return part + 1

    def _best(self, side: int) -> int | None:
        prices = [p for (s, p) in self._depth if s == side]
        if not prices:
            return None
        return max(prices) if side == BID else min(prices)

    def _in_priority(self, side: int) -> list[_Order]:
        """Own resting orders of one side, best price first, then in the order they arrived."""
        numbered = [(n, o) for n, o in enumerate(self._orders) if o.side == side]
        numbered.sort(key=lambda item: (-item[1].price if side == BID else item[1].price, item[0]))
        return [o for _, o in numbered]

    def _set(self, side: int, price: int, size: int) -> None:
        """Others at a level now hold `size`. If that is less than before without a trade, someone
        cancelled, and the queue model says how much of it was in front of each own order."""
        old = self._depth.get((side, price), 0)
        if size < old:
            gone = old - size
            for o in self._orders:
                if o.side != side or o.price != price:
                    continue
                if self.config.queue_model == PESSIMISTIC:  # cancels come from behind first
                    o.ahead = min(o.ahead, size)
                elif self.config.queue_model == PRO_RATA:  # in proportion, rounded against us
                    o.ahead = min(o.ahead - o.ahead * gone // old, size)
                elif self.config.queue_model == OPTIMISTIC:  # cancels come from the front first
                    o.ahead = max(0, o.ahead - gone)
        if size == 0:
            self._depth.pop((side, price), None)
        else:
            self._depth[(side, price)] = size

    def _fill(self, time: int, origin: int, part: int, o: _Order, price: int, size: int, maker: bool) -> int:
        """Books one fill of an own order against the other traders and reports it."""
        paid = price * size if o.side == BID else -price * size  # cash we give for the shares
        got = size if o.side == BID else -size  # shares we get
        fee_of_taker = taker_fee(self.config.fee_rate, price, size)
        if maker:
            rebate = maker_rebate(self.config.fee_rate, self.config.rebate_rate, price, size)
            self.cash += rebate - paid
            self.rebates += rebate
            self.others_cash += paid - fee_of_taker
            self.venue_cash += fee_of_taker - rebate
            net_fee = -rebate
        else:
            self.cash -= paid + fee_of_taker
            self.fees += fee_of_taker
            self.others_cash += paid
            self.venue_cash += fee_of_taker
            net_fee = fee_of_taker
        self.position += got
        self.others_position -= got
        o.remaining -= size
        return self._send(time, origin, part, (FILL, o.id, price, size, net_fee, int(maker)))

    def _cross(self, time: int, origin: int, part: int) -> int:
        """Rule C: own resting orders that the others' book now crosses are filled from the crossing
        depth, best own order first, at their own price; what is left of them is cancelled."""
        for side in (BID, ASK):
            taken = 0
            for o in self._in_priority(side):
                crossing = sum(
                    size
                    for (s, p), size in self._depth.items()
                    if s == _other(side) and _at_least_as_good(side, o.price, p)
                )
                if crossing == 0:
                    continue
                size = min(o.remaining, max(0, crossing - taken))
                if size > 0:
                    part = self._fill(time, origin, part, o, o.price, size, maker=True)
                    taken += size
                if o.remaining > 0:
                    message = (CANCELED, o.id, o.remaining, WhyCanceled.CROSSED, 0, 0)
                    part = self._send(time, origin, part, message)
                    o.remaining = 0
            self._orders = [o for o in self._orders if o.remaining > 0]
        return part

    def _market(self, time: int, number: int, event: tuple[int, ...]) -> None:
        origin = _MARKET * 10**12 + number
        _, kind, side, price, size = event
        part = self._send(time, origin, 0, (MARKET, kind, side, price, size, 0))
        if kind == LEVEL:
            self._set(side, price, size)
            if size > 0:  # the newer message wins: opposite levels that it crosses are gone
                for s, p in sorted(self._depth):
                    if s == _other(side) and _at_least_as_good(side, price, p):
                        self._set(s, p, 0)
            self._cross(time, origin, part)
        elif kind == TRADE:
            passive = _other(side)  # `side` is the aggressor's
            left = self._depth.get((passive, price), 0) - size
            if left > 0:
                self._depth[(passive, price)] = left
            else:
                self._depth.pop((passive, price), None)
            taken = 0
            for o in self._in_priority(passive):
                if not _at_least_as_good(passive, o.price, price):
                    continue
                in_front = o.ahead if o.price == price else 0
                size_here = min(o.remaining, max(0, size - in_front - taken))
                if size_here > 0:
                    part = self._fill(time, origin, part, o, o.price, size_here, maker=True)
                    taken += size_here
            for o in self._orders:
                if o.side == passive and _at_least_as_good(passive, o.price, price):
                    o.ahead = max(0, o.ahead - size)
            self._orders = [o for o in self._orders if o.remaining > 0]
        elif kind == SETTLE:
            for o in self._orders:
                part = self._send(
                    time, origin, part, (CANCELED, o.id, o.remaining, WhyCanceled.SETTLED, 0, 0)
                )
            self._orders = []
            self.cash += self.position * size * ONE
            self.others_cash += self.others_position * size * ONE
            self.position = self.others_position = 0
            self._settled = True

    def _arrival(self, time: int, number: int, message: tuple[int, ...]) -> None:
        origin = _ARRIVAL * 10**12 + number
        if message[0] == 1:
            order_id = message[1]
            found = [o for o in self._orders if o.id == order_id]
            if found:
                o = found[0]
                self._send(time, origin, 0, (CANCELED, o.id, o.remaining, WhyCanceled.ASKED, 0, 0))
                self._orders.remove(o)
            else:
                self._send(time, origin, 0, (CANCEL_REJECT, order_id, 0, 0, 0, 0))
            return
        _, order_id, side, price, size, post_only = message
        reason = self._check(order_id, side, price, size, post_only)
        self._ids.add(order_id)
        if reason is not None:
            self._send(time, origin, 0, (REJECT, order_id, int(reason), 0, 0, 0))
            return
        part = self._send(time, origin, 0, (ACK, order_id, side, price, size, post_only))
        o = _Order(order_id, side, price, size, 0)
        best = self._best(_other(side))
        if best is not None and _at_least_as_good(side, price, best):
            # It crosses: it takes the others' levels, best first, up to its price, and does not rest.
            while o.remaining > 0 and best is not None and _at_least_as_good(side, price, best):
                take = min(o.remaining, self._depth[(_other(side), best)])
                self._depth[(_other(side), best)] -= take
                if self._depth[(_other(side), best)] == 0:
                    del self._depth[(_other(side), best)]
                part = self._fill(time, origin, part, o, best, take, maker=False)
                best = self._best(_other(side))
            if o.remaining > 0:
                self._send(time, origin, part, (CANCELED, o.id, o.remaining, WhyCanceled.TOOK, 0, 0))
            return
        o.ahead = self._depth.get((side, price), 0)  # it joins the back of the queue
        self._orders.append(o)

    def _check(self, order_id: int, side: int, price: int, size: int, post_only: int) -> Reason | None:
        if self._settled:
            return Reason.CLOSED
        if side not in (BID, ASK):
            return Reason.BAD_SIDE
        if not 0 < price < ONE or price % self.config.tick != 0:
            return Reason.BAD_PRICE
        if size <= 0:
            return Reason.BAD_SIZE
        if order_id in self._ids:
            return Reason.DUPLICATE_ID
        if any(o.side == _other(side) and _at_least_as_good(side, price, o.price) for o in self._orders):
            return Reason.SELF_CROSS
        best = self._best(_other(side))
        if post_only and best is not None and _at_least_as_good(side, price, best):
            return Reason.WOULD_TAKE
        return None
