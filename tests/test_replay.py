"""The replay harness on invented episodes (docs/replay-rule.md, sections 4.4-4.6)."""

from __future__ import annotations

import math

import pytest

from queuesim import model as M
from queuesim.adapter import Episode
from queuesim.hjb import Solution, solve
from queuesim.quoting import policies
from queuesim.replay import SECOND, mid_at, mid_before, mid_series, run_episode
from queuesim.spec import ASK, BID, LEVEL, PESSIMISTIC, TRADE, Config

SMALL = M.Params(A0=20.0, A1=30.0, Q=30, Delta=10)
H = 200 * SECOND
MS = 1_000_000
BIDS = (490_000, 480_000, 470_000, 460_000, 450_000)
ASKS = (510_000, 520_000, 530_000, 540_000, 550_000)
DEPTH = 5_000  # 50 shares


@pytest.fixture(scope="module")
def small() -> Solution:
    return solve(SMALL, 200, 80)


def opening() -> list[tuple[int, int, int, int, int]]:
    return [(0, LEVEL, BID, p, DEPTH) for p in BIDS] + [(0, LEVEL, ASK, p, DEPTH) for p in ASKS]


def sweeping(
    every_s: int = 7, until: int = H, thin_end: bool = False
) -> list[tuple[int, int, int, int, int]]:
    """Sweeps through all five levels of one side, alternating, refilled a millisecond later."""
    events = opening()
    for k, t in enumerate(range(every_s * SECOND, until, every_s * SECOND)):
        aggressor = ASK if k % 2 == 0 else BID  # a seller sweeps the bids, then a buyer the asks
        levels = BIDS if aggressor == ASK else ASKS
        passive = BID if aggressor == ASK else ASK
        events += [(t, TRADE, aggressor, p, DEPTH) for p in levels]
        events += [(t + MS, LEVEL, passive, p, DEPTH) for p in levels]
    if thin_end:  # just before T the bids thin out to one share each
        events += [(H - SECOND, LEVEL, BID, p, 100) for p in BIDS]
    return events


def episode(events, gaps=()) -> Episode:
    events = sorted(events, key=lambda e: e[0])
    return Episode(events, list(gaps), H, events[-1][0])


def test_middle_before_and_at_a_time() -> None:
    ev = [
        (0, LEVEL, BID, 490_000, 1),
        (0, LEVEL, ASK, 510_000, 1),
        (5, LEVEL, ASK, 530_000, 1),
        (5, LEVEL, ASK, 510_000, 0),
    ]
    times, mids = mid_series(ev)
    assert times == [0, 5] and mids == [0.5, 0.51]
    assert mid_before(times, mids, 5) == 0.5 and mid_at(times, mids, 5) == 0.51
    assert math.isnan(mid_before(times, mids, 0))


@pytest.mark.parametrize("which", [0, 1, 2, 3])
@pytest.mark.parametrize("queue", [PESSIMISTIC])
def test_measures_add_up_and_the_run_reaches_fills_and_unwinding(
    small: Solution, which: int, queue: int
) -> None:
    cfg = Config(
        tick=10_000,
        feed_latency=50 * MS,
        order_latency=50 * MS,
        cancel_latency=50 * MS,
        queue_model=queue,
        fee_rate=10_000,
        rebate_rate=250_000,
    )
    r = run_episode(episode(sweeping(thin_end=True)), policies(small)[which], small, cfg, H)
    assert r.fills > 5
    assert abs(r.executable - (r.marked + r.unwinding)) < 1e-9
    assert abs(r.marked - (r.spread + r.inventory + r.rebates)) < 1e-9
    assert r.rebates > 0
    assert r.spread > 0  # fills at 0.47 or better on the bid, 0.53 on the ask, the middle stays at 0.50
    assert r.markouts[1] and sum(v * w for v, w in r.markouts[1]) > 0  # refilled books: no adverse move
    assert r.counts["markout_300s_past_end"] == r.fills  # the episode is shorter than 300 s
    if r.q_T:
        assert r.counts["unwind_fills"] > 0 and r.unwinding < 0
    for h, rows in r.markouts.items():
        assert (
            len(rows) + r.counts[f"markout_{h}s_past_end"] + r.counts[f"markout_{h}s_without_middle"]
            == r.fills
        )


@pytest.mark.parametrize("aggressor", [ASK, BID])
def test_left_over_is_valued_at_the_worst_price(small: Solution, aggressor: int) -> None:
    """Only sellers (or only buyers) sweep: the policy ends long (or short); one share a level at T."""
    levels, passive = (BIDS, BID) if aggressor == ASK else (ASKS, ASK)
    events = opening()
    for t in range(5 * SECOND, H - 20 * SECOND, 5 * SECOND):
        events += [(t, TRADE, aggressor, p, DEPTH) for p in levels]
        events += [(t + MS, LEVEL, passive, p, DEPTH) for p in levels]
    events += [(H - 10 * SECOND, LEVEL, passive, p, 100) for p in levels]  # the side the unwinding meets
    r = run_episode(episode(events), policies(small)[1], small, Config(tick=10_000), H)  # unbounded myopic
    assert abs(r.q_T) > 5 and r.left_over == pytest.approx(abs(r.q_T) - 5.0)
    if aggressor == ASK:  # long: five shares sold at 0.49 at best, the rest worth nothing
        assert r.executable - r.marked + r.q_T * 0.5 <= 5 * 0.49 + 1e-9
    else:  # short: five shares bought back at 0.51 at least, the rest at 1 dollar each
        cash_at_T = r.marked - r.q_T * 0.5
        assert r.executable <= cash_at_T - 5 * 0.51 - r.left_over * 1.0 + 1e-9


def test_first_quotes_are_centred_on_the_middle(small: Solution, monkeypatch: pytest.MonkeyPatch) -> None:
    import queuesim.replay as replay
    from queuesim.engine import Engine

    placed: list[tuple[int, int]] = []

    class Recording(Engine):
        def place(self, order_id: int, side: int, price: int, size: int, post_only: bool = False) -> None:
            placed.append((side, price))
            super().place(order_id, side, price, size, post_only)

    monkeypatch.setattr(replay, "Engine", Recording)
    events = [(0, LEVEL, BID, 450_000, DEPTH), (0, LEVEL, ASK, 550_000, DEPTH), (H, LEVEL, BID, 440_000, 1)]
    run_episode(episode(events), policies(small)[1], small, Config(tick=1_000), H)  # myopic: symmetric at 1/2
    bid = next(p for s, p in placed if s == BID)
    ask = next(p for s, p in placed if s == ASK)
    assert bid + ask == 1_000_000 and bid < 500_000


def test_no_orders_and_no_fills_in_a_gap(small: Solution) -> None:
    events = sweeping(every_s=4)
    cfg = Config(tick=10_000, feed_latency=10 * MS, order_latency=10 * MS, cancel_latency=10 * MS)
    pol = policies(small)[2]
    gap = (60 * SECOND, 120 * SECOND)
    with_gap = run_episode(episode(events, [gap]), pol, small, cfg, H)
    without = run_episode(episode(events), pol, small, cfg, H)
    assert with_gap.counts["gaps"] == 1 and with_gap.fills < without.fills
    assert with_gap.counts["fills_in_gaps"] == 0  # the cancels reached the venue before the next sweep


def test_wide_or_one_sided_books_give_no_price(small: Solution) -> None:
    events = [(0, LEVEL, BID, 300_000, DEPTH), (0, LEVEL, ASK, 700_000, DEPTH), (H, LEVEL, BID, 300_000, 1)]
    r = run_episode(episode(events), policies(small)[0], small, Config(tick=10_000), H)
    assert r.fills == 0 and r.counts["quotes"] == 0 and r.counts["no_price"] > 0
    assert r.counts["orders"] == 0


def test_quotes_are_renewed_every_second_on_a_still_book(small: Solution) -> None:
    """The model's quotes depend on t: with nothing happening, the timer of each second renews them."""
    ep = episode(opening())
    r = run_episode(ep, policies(small)[0], small, Config(tick=10_000), H)
    assert r.counts["quotes"] >= H // SECOND - 1
