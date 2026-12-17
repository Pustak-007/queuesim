"""What must hold after every message, in both engines (docs/engine.md, "Accounts")."""

from __future__ import annotations

import random

import pytest

from queuesim.generate import Reacting, market, run_reacting, run_schedule, schedule
from queuesim.spec import ACK, ASK, BID, FILL, MARKET, ONE, SETTLE, Config


class Watch:
    """Checks the invariants after each message and keeps its own books from the messages alone."""

    def __init__(self, config: Config, events, prices: list[int]) -> None:
        self.config = config
        self.events = events
        self.prices = prices
        self.ahead: dict[int, int] = {}
        self.remaining: dict[int, int] = {}
        self.sides: dict[int, int] = {}
        self.market_seen = 0
        self.last_time = 0
        self.cash = self.position = 0  # recomputed from FILL messages
        self.outcome: int | None = None
        self.checked = 0

    def __call__(self, engine, m) -> None:
        time, kind = m[0], m[1]
        assert time >= self.last_time, "the strategy's clock went back"
        self.last_time = time
        assert engine.now == time
        if kind == MARKET:
            # the k-th market message is the k-th event, one feed latency late, never earlier
            event = self.events[self.market_seen]
            assert time == event[0] + self.config.feed_latency
            assert m[2:6] == tuple(event[1:5])
            self.market_seen += 1
            if event[1] == SETTLE:
                self.outcome = event[4]
        elif kind == ACK:
            self.sides[m[2]] = m[3]
        elif kind == FILL:
            side, price, size, fee = self.sides[m[2]], m[3], m[4], m[5]
            self.cash += (-price * size if side == BID else price * size) - fee
            self.position += size if side == BID else -size
        cash, position, fees, rebates, others_cash, others_position, venue = engine.account()
        assert cash + others_cash + venue == 0
        assert position + others_position == 0
        assert fees >= 0 and rebates >= 0 and venue >= 0
        # the account follows from the reports, which arrive one feed latency late; compare at the end
        bids = [p for p in self.prices if engine.depth(BID, p) > 0]
        asks = [p for p in self.prices if engine.depth(ASK, p) > 0]
        if bids and asks:
            assert max(bids) < min(asks), "others' book crossed"
        for order_id, side, price, remaining, ahead in engine.orders():
            assert 0 <= ahead <= engine.depth(side, price)
            assert ahead <= self.ahead.get(order_id, ahead), "queue position grew"
            assert 0 < remaining <= self.remaining.get(order_id, remaining)
            self.ahead[order_id], self.remaining[order_id] = ahead, remaining
            if side == BID and asks:
                assert price < min(asks), "own bid crosses the others' asks"
            if side == ASK and bids:
                assert price > max(bids), "own ask crosses the others' bids"
        self.checked += 1

    def finish(self, engine) -> None:
        assert self.market_seen == len(self.events)
        cash, position = engine.account()[:2]
        if self.outcome is not None:
            assert position == 0
            assert cash == self.cash + self.position * self.outcome * ONE
        else:
            assert (cash, position) == (self.cash, self.position)


@pytest.mark.parametrize("seed", range(40))
def test_invariants_hold(engine_class, seed: int) -> None:
    rng = random.Random(1000 + seed)
    config = Config(
        tick=10_000,
        feed_latency=rng.choice((0, 2)),
        order_latency=rng.choice((0, 3)),
        cancel_latency=rng.choice((0, 1)),
        queue_model=seed % 3,
        fee_rate=rng.choice((0, 10_000)),
        rebate_rate=rng.choice((0, 250_000)),
    )
    events = market(rng, 300, settle=seed % 4 != 0)
    prices = list(range(config.tick, ONE, config.tick))
    watch = Watch(config, events, prices)
    engine = engine_class(config, events)
    if seed % 2:
        run_schedule(engine, schedule(rng, events, 40), watch)
    else:
        run_reacting(engine, Reacting(seed), watch)
    watch.finish(engine)
    assert watch.checked > len(events)
