"""Synthetic books from the paper's model and the bridge to the Monte Carlo (replay rule, section 3)."""

from __future__ import annotations

import numpy as np
import pytest

from queuesim import model as M
from queuesim import paper_mc as mc
from queuesim.engine import Engine
from queuesim.hjb import Solution, solve
from queuesim.lockstep import Setup, run
from queuesim.quoting import policies
from queuesim.reference import ReferenceEngine
from queuesim.spec import ASK, BID, FILL, LEVEL, ONE, PESSIMISTIC, PRO_RATA, SETTLE, TRADE, Config
from queuesim.synthetic import (
    CAP,
    SweepBook,
    aggressive_orders,
    bare_events,
    others_best,
    price_paths,
    sweep_events,
    to_tick,
)

SMALL = M.Params(A0=20.0, A1=30.0, Q=30, Delta=10)


@pytest.fixture(scope="module")
def small() -> Solution:
    return solve(SMALL, 200, 80)


def test_prices_and_outcomes_are_those_of_the_monte_carlo(small: Solution) -> None:
    paths = price_paths(SMALL, 300, 200)
    out = mc.simulate(SMALL, [mc.myopic(SMALL, None)], 300, 200)["myopic"]
    assert np.array_equal(paths.p[-1], out.p_T)
    assert np.array_equal(paths.y, out.y)
    assert paths.step_ns * 200 == 3_600 * 10**9


@pytest.mark.parametrize("p", [0.2, 0.5, 0.8])
def test_limits_reach_each_price_at_the_paper_rate(p: float) -> None:
    """Sell orders with limit <= x arrive at Lambda^b(x), buy orders with limit >= x at Lambda^a(x)."""
    par = M.Params()
    n = 20_000
    prices = np.full(n, p)
    orders = aggressive_orders(par, prices, 10**6, np.random.default_rng(5))
    t = np.arange(n) / n
    h = 1.0 / n
    sells = orders.side == ASK
    assert np.all(orders.limit[sells] <= p + CAP + 1e-12) and np.all(orders.limit[~sells] >= p - CAP - 1e-12)
    for x in (p - 0.03, p - 0.01, p, p + 0.02):
        expected = float(np.sum(M.intensity_bid(par, t, prices, np.full(n, x))) * h)
        got = int(np.sum(sells & (orders.limit <= x)))
        assert abs(got - expected) <= 4 * np.sqrt(expected), (x, got, expected)
    for x in (p + 0.03, p + 0.01, p, p - 0.02):
        expected = float(np.sum(M.intensity_ask(par, t, prices, np.full(n, x))) * h)
        got = int(np.sum(~sells & (orders.limit >= x)))
        assert abs(got - expected) <= 4 * np.sqrt(expected), (x, got, expected)
    assert np.all(np.diff(orders.time) >= 0)


def test_tick_rounding_and_the_others_best() -> None:
    assert to_tick(np.array([0.4912, 0.49, 0.4999999999]), 10_000, True).tolist() == [
        500_000,
        490_000,
        500_000,
    ]
    assert to_tick(np.array([0.4912, 0.49]), 10_000, False).tolist() == [490_000, 490_000]
    assert to_tick(np.array([0.0001, 0.9999]), 10_000, True).tolist() == [10_000, 990_000]
    assert others_best(0.493, 10_000) == (490_000, 500_000)
    assert others_best(0.49, 10_000) == (480_000, 500_000)


@pytest.mark.parametrize("engine_class", [ReferenceEngine, Engine])
def test_a_resting_bid_is_filled_exactly_by_the_orders_that_reach_it(engine_class) -> None:
    """The no-book stream on the engine: a bid at b gets one fill per sell order with limit <= b."""
    par = M.Params()
    n = 400
    rng = np.random.default_rng(2)
    orders = aggressive_orders(par, np.full(n, 0.5), 10**6, rng)
    bid, ask, tick = 480_000, 515_000, 1_000
    events = bare_events(orders, tick, 100, n * 10**6, 1)
    eng = engine_class(Config(tick=tick), events)
    eng.place(1, BID, bid, 10**9, True)
    eng.place(2, ASK, ask, 10**9, True)
    filled = {BID: 0, ASK: 0}
    while (m := eng.next()) is not None:
        if m[1] == FILL:
            filled[BID if m[2] == 1 else ASK] += 1
    sells = orders.side == ASK
    assert filled[BID] == int(np.sum(sells & (orders.limit <= bid / ONE)))
    assert filled[ASK] == int(np.sum(~sells & (orders.limit >= ask / ONE)))
    assert filled[BID] > 20 and filled[ASK] > 20  # the test reached fills on both sides


def test_sweep_book_is_consistent_and_reaches_what_it_should() -> None:
    par = M.Params()
    p = 0.5 + 0.02 * np.sin(np.linspace(0, 6, 300))
    events, counts = sweep_events(par, p, 10**6, 10_000, np.random.default_rng(4), 0, SweepBook())
    book: dict[tuple[int, int], int] = {}
    last = 0
    for t, kind, side, price, size in events:
        assert t >= last
        last = t
        if kind == LEVEL:
            if size:
                book[(side, price)] = size
            else:
                book.pop((side, price), None)
        elif kind == TRADE:
            passive = 1 - side
            assert book[(passive, price)] == size  # an order takes the whole level
            del book[(passive, price)]
        else:
            assert kind == SETTLE
        bids = [q for s, q in book if s == BID]
        asks = [q for s, q in book if s == ASK]
        if bids and asks:
            assert max(bids) < min(asks)
    assert counts["sweeps"] > 50 and counts["swept_levels"] > counts["sweeps"] and counts["churned"] > 100
    Engine(Config(tick=10_000), events)  # the core accepts the stream


def test_bridge_engine_reproduces_the_monte_carlo(small: Solution) -> None:
    """A0 on the engine against paper_mc on the same paths: the rule's criterion, on a small model."""
    n = 1500
    paths = price_paths(SMALL, n, 200)
    res, stream = run(SMALL, policies(small), paths, Setup("A0", tick=1, bridge=True), list(range(n)))
    par = SMALL
    ref = mc.simulate(
        par,
        [
            mc.Policy("myopic_unbounded", mc.myopic(par, small.quotes).quote, bounded=False),
            mc.Policy("optimal", mc.optimal(small).quote, bounded=True),
            mc.avellaneda_stoikov(par),
            mc.Policy("myopic_bounded", mc.myopic(par, small.quotes, bounded=True).quote, bounded=True),
        ],
        n,
        200,
    )
    for name, r in res.items():
        o = ref[name]
        assert o.fills_per_path is not None
        # The PnL carries q_T (Y - p_T), whose noise hides small errors; the marked value, the
        # objective, fills and |q_T| are sharper. (The study applies the rule's criterion to the PnL.)
        marked = r.spread + r.inventory
        pairs = (
            (marked, o.marked),
            (r.objective, o.objective),
            (np.abs(r.q_T), np.abs(o.q_T)),
            (r.fills, o.fills_per_path),
        )
        for a, b in pairs:
            d = a - b
            assert abs(np.mean(d)) <= 3.5 * np.std(d, ddof=1) / np.sqrt(n), name
        assert r.counts["bid_beyond_cap"] == r.counts["ask_beyond_cap"] == 0
        assert np.mean(r.fills) > 5
    assert stream["sells"] > 0 and stream["buys"] > 0
    assert res["myopic_unbounded"].q_T.max() > SMALL.Q  # the unbounded policy did pass the bound


def test_a_bridge_with_a_planted_bias_fails(small: Solution) -> None:
    """The bridge test can fail: quotes one cent wider on the engine are noticed."""
    n = 1500
    paths = price_paths(SMALL, n, 200)
    pol = policies(small)[1]

    def wide(k: float, t: float, p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b, a = pol.quote(k, t, p, q)
        return b - 0.01, a + 0.01

    res, _ = run(
        SMALL,
        [mc.Policy("myopic_unbounded", wide, False)],
        paths,
        Setup("A0", 1, bridge=True),
        list(range(n)),
    )
    ref = mc.simulate(SMALL, [mc.Policy("myopic_unbounded", pol.quote, False)], n, 200)["myopic_unbounded"]
    assert ref.fills_per_path is not None
    d = res["myopic_unbounded"].fills - ref.fills_per_path
    assert abs(np.mean(d)) > 3 * np.std(d, ddof=1) / np.sqrt(n)


@pytest.mark.parametrize("queue", [PESSIMISTIC, PRO_RATA])
def test_sweep_book_with_latency_and_fees_adds_up(small: Solution, queue: int) -> None:
    """Accounts and decomposition are checked inside `run`; here: fees and rebates have the right sign
    and the latency setup still trades."""
    paths = price_paths(SMALL, 30, 200)
    setup = Setup(
        "x", 10_000, "sweep", queue_model=queue, latency_ns=500_000_000, fee_rate=10_000, rebate_rate=250_000
    )
    res, stream = run(SMALL, policies(small), paths, setup, list(range(30)))
    for r in res.values():
        assert np.all(r.fees >= 0)  # maker only: rebates, no fees
        assert r.fees.sum() > 0 and r.fills.sum() > 0
    assert stream["sweeps"] > 0


def test_the_strategy_acts_only_after_its_feed_latency(
    small: Solution, monkeypatch: pytest.MonkeyPatch
) -> None:
    import queuesim.lockstep as lockstep

    seen: list[int] = []

    class Recording(Engine):
        def place(self, order_id: int, side: int, price: int, size: int, post_only: bool = False) -> None:
            seen.append(self.now)
            super().place(order_id, side, price, size, post_only)

    monkeypatch.setattr(lockstep, "Engine", Recording)
    paths = price_paths(SMALL, 5, 200)
    lat = 400_000_000
    run(SMALL, policies(small)[:1], paths, Setup("x", 10_000, latency_ns=lat), list(range(5)))
    assert seen and min(seen) == lat
    steps = {t % paths.step_ns for t in seen}
    assert lat in steps  # orders sent when the step's price is heard
