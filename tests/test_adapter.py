"""The capture adapter on invented streams (docs/replay-rule.md, section 4.3)."""

from __future__ import annotations

import random

import pytest

from queuesim.adapter import MS, Adapter, Book, Change, Lost, Trade, cut_episode, to_lots
from queuesim.engine import Engine
from queuesim.reference import ReferenceEngine
from queuesim.spec import ASK, BID, LEVEL, TRADE, Config

TICK = 10_000
S = 1_000_000  # one share in millionths


def adapter_with_book(bids=((490_000, 100 * S),), asks=((510_000, 100 * S),)) -> Adapter:
    a = Adapter(TICK)
    a.feed(Book(1_000 * MS, tuple(bids), tuple(asks)))
    return a


def test_lots_round_to_nearest_and_never_to_zero() -> None:
    assert [to_lots(x) for x in (0, -5, 1, 4_999, 5_000, 14_999, 15_000, 10_000)] == [0, 0, 1, 1, 1, 1, 2, 1]


def test_trade_goes_before_the_change_it_explains_and_is_counted() -> None:
    a = adapter_with_book()
    # The venue's book change for the ask at 0.51 is received before the trade that caused it.
    a.feed(Change(2_000 * MS, 2_000, ASK, 510_000, 60 * S))
    a.feed(Trade(2_001 * MS, 2_000, BID, 510_000, 40 * S))
    a.feed(Change(2_002 * MS, 2_001, BID, 480_000, 5 * S))  # another time: the group goes out
    a.finish()
    kinds = [(e[1], e[3]) for e in a.events if e[0] == 2_000 * MS]
    assert kinds == [(TRADE, 510_000)]  # the level then equals the book after the trade: no LEVEL needed
    assert a.counts["trades_reordered"] == 1
    assert a.book[(ASK, 510_000)] == 6_000


def test_the_reordered_stream_does_not_take_the_queue_twice(engine_class) -> None:
    """Fed in the venue's order, the drop would count as a cancel and the trade would fill us again."""
    a = adapter_with_book()
    a.feed(Change(2_000 * MS, 2_000, ASK, 510_000, 60 * S))
    a.feed(Trade(2_001 * MS, 2_000, BID, 510_000, 40 * S))
    a.finish()
    events = [(t - 1_000 * MS, k, s, p, n) for t, k, s, p, n in a.events]
    eng = engine_class(Config(tick=TICK), events)
    eng.next()  # first level message: own order joins behind the 100 shares at 0.51
    eng.place(1, ASK, 510_000, 1_000, True)
    while eng.next() is not None:
        pass
    # 40 traded against 100 ahead: we are not reached; in the wrong order we would get nothing too,
    # so look at the queue: 100 - 40 = 60 ahead, not 100 - 40 - 40.
    assert eng.orders()[0][4] == 6_000


def test_late_trade_is_sent_at_once_and_counted() -> None:
    a = adapter_with_book()
    a.feed(Change(2_000 * MS, 2_000, ASK, 510_000, 60 * S))
    a.feed(Change(2_001 * MS, 2_001, BID, 480_000, 5 * S))  # releases the group of 2,000 ms
    a.feed(Trade(2_002 * MS, 2_000, BID, 510_000, 40 * S))
    a.finish()
    assert a.counts["trades_late"] == 1
    order = [(e[1], e[3]) for e in a.events if e[3] == 510_000 and e[0] >= 2_000 * MS]
    assert order == [(LEVEL, 510_000), (TRADE, 510_000)]  # could not be put back: stated as late
    times = [e[0] for e in a.events]
    assert times == sorted(times)


def test_trade_without_level_in_its_group_is_counted() -> None:
    a = adapter_with_book()
    a.feed(Trade(2_000 * MS, 2_000, ASK, 490_000, 10 * S))
    a.finish()
    assert a.counts["trades_without_level_in_group"] == 1
    assert a.book[(BID, 490_000)] == 9_000


def test_facts_before_the_first_book_are_ignored() -> None:
    a = Adapter(TICK)
    a.feed(Change(1, 1, BID, 490_000, S))
    a.feed(Trade(1, 1, BID, 510_000, S))
    a.finish()
    assert a.events == [] and a.counts["facts_without_book"] == 2


def test_off_tick_prices_are_dropped_and_counted() -> None:
    a = adapter_with_book()
    a.feed(Change(2_000 * MS, 2_000, BID, 495_000, S))
    a.finish()
    assert a.counts["price_off_tick"] == 1
    assert (BID, 495_000) not in a.book


def test_gap_from_loss_to_next_book_and_the_book_is_replaced_by_differences() -> None:
    a = adapter_with_book(bids=((490_000, 100 * S), (480_000, 3 * S)))
    a.feed(Lost(5_000 * MS))
    a.feed(Change(5_100 * MS, 5_100, BID, 470_000, S))  # not trusted: ignored
    a.feed(Book(6_000 * MS, ((490_000, 50 * S),), ((500_000, 7 * S),)))
    a.finish()
    assert a.gaps == [(5_000 * MS, 6_000 * MS)]
    assert a.book == {(BID, 490_000): 5_000, (ASK, 500_000): 700}
    at_snapshot = [e for e in a.events if e[0] == 6_000 * MS]
    removed = [e for e in at_snapshot if e[4] == 0]
    assert at_snapshot[: len(removed)] == removed  # removals first
    assert a.counts["facts_without_book"] == 1


def test_episode_opens_with_the_book_at_its_start() -> None:
    rng = random.Random(3)
    a = adapter_with_book()
    t = 2_000
    for _ in range(400):
        t += rng.choice((0, 1, 5))
        side = rng.choice((BID, ASK))
        price = rng.choice((470_000, 480_000, 490_000)) if side == BID else rng.choice((510_000, 520_000))
        if rng.random() < 0.2:
            a.feed(Trade(t * MS, t, 1 - side, price, rng.randint(1, 5) * S))
        a.feed(Change(t * MS, t, side, price, rng.randint(0, 50) * S))
    a.finish()
    start, end = 2_500 * MS, 2_800 * MS
    ep = cut_episode(a.events, [], start, end, 10 * MS)
    before = Adapter(TICK)  # the book at the start, by replaying only the events before it
    book: dict[tuple[int, int], int] = {}
    for tt, kind, side, price, size in a.events:
        if tt >= start:
            break
        key = (side, price) if kind == LEVEL else (1 - side, price)
        size = size if kind == LEVEL else book.get(key, 0) - size
        if size > 0:
            book[key] = size
        else:
            book.pop(key, None)
    opening = {(s, p): n for tt, k, s, p, n in ep.events if tt == 0 and k == LEVEL}
    assert opening == book and before.events == []
    assert all(0 <= e[0] <= end - start + 10 * MS for e in ep.events)
    assert ep.end == end - start


def test_gaps_are_clipped_to_the_episode_and_open_gaps_run_to_its_end() -> None:
    ep = cut_episode([], [(0, 50), (90, 120), (150, -1)], 100, 200, 10)
    assert ep.gaps == [(0, 20), (50, 111)]


@pytest.mark.parametrize("engine_class", [ReferenceEngine, Engine])
def test_adapter_output_is_accepted_by_both_engines(engine_class) -> None:
    rng = random.Random(9)
    a = adapter_with_book()
    t = 2_000
    for _ in range(300):
        t += rng.choice((0, 1, 2))
        side = rng.choice((BID, ASK))
        price = rng.randrange(40, 60) * TICK
        a.feed(Change(t * MS, t, side, price, rng.randint(0, 9) * S + rng.randint(0, S)))
        if rng.random() < 0.1:
            a.feed(Trade(t * MS, t, rng.choice((BID, ASK)), price, rng.randint(1, 3) * S))
        if rng.random() < 0.01:
            a.feed(Lost(t * MS))
            a.feed(Book((t + 1) * MS, ((480_000, S),), ((520_000, S),)))
    a.finish()
    ep = cut_episode(a.events, a.gaps, 2_000 * MS, t * MS, 0)
    eng = engine_class(Config(tick=TICK), ep.events)
    while eng.next() is not None:
        pass
    assert a.counts["level_sizes_rounded"] > 0 and a.counts["snapshots"] > 1  # the run reached these


def test_episode_keeps_its_tail_and_drops_what_follows() -> None:
    events = [(t, LEVEL, BID, 490_000, 100) for t in (50, 99, 100, 150, 199, 200, 205, 210, 211)]
    ep = cut_episode(events, [], 100, 200, 10)
    assert [e[0] for e in ep.events if e[0] > 0] == [50, 99, 100, 105, 110]
    assert ep.last == 110


def test_a_book_that_changes_nothing_does_not_move_the_clock() -> None:
    a = adapter_with_book()
    a.feed(Book(9_000 * MS, ((490_000, 100 * S),), ((510_000, 100 * S),)))  # received late, same book
    a.feed(Change(2_100 * MS, 2_000, BID, 490_000, 99 * S))
    a.finish()
    assert a.counts["time_raised"] == 0 and a.events[-1][0] == 2_000 * MS


def test_a_fact_received_before_the_last_venue_time_is_raised_and_counted() -> None:
    a = adapter_with_book()
    a.feed(Change(6_000 * MS, 5_000, BID, 490_000, 90 * S))
    a.feed(Lost(4_000 * MS))  # receipt time earlier than the venue time of the change before it
    a.feed(Book(4_500 * MS, ((480_000, 10 * S),), ((510_000, 100 * S),)))
    a.finish()
    times = [e[0] for e in a.events]
    assert times == sorted(times)
    assert a.counts["time_raised"] >= 2 and a.gaps == [(5_000 * MS, 5_000 * MS)]


def test_a_trade_before_the_start_takes_its_size_off_the_passive_side() -> None:
    events = [
        (0, LEVEL, BID, 490_000, 100),
        (0, LEVEL, ASK, 510_000, 100),
        (5, TRADE, ASK, 490_000, 30),  # a seller takes 30 lots of the bid, no change follows
        (6, TRADE, BID, 510_000, 100),  # a buyer takes the whole ask
    ]
    ep = cut_episode(events, [], 10, 100, 0)
    assert ep.events == [(0, LEVEL, BID, 490_000, 70)]
