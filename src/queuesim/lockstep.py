"""Part A of the replay study: the four policies on engines fed by synthetic books (docs/replay-rule.md,
section 3), many paths at once.

All paths of a batch advance one Monte Carlo step at a time, so that the policies' quotes can be computed
for all of them together (as `paper_mc` does); each path has its own engine and its own `Quoter`. At step
`n` the strategy hears a timer one feed latency after the step begins, reads `p_n` (the paper's market
maker observes p) and its position, and sets its targets. With `requote_on_fill`, a fill also brings new
targets at once, from the same step's time and price.

The account is the quoter's own, checked against the engine's at the end of every path.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from queuesim.engine import Engine
from queuesim.model import Array, Params, varsigma
from queuesim.paper_mc import Policy
from queuesim.quoting import Moves, Quoter, Sizing, targets
from queuesim.spec import ASK, BID, CASH_PER_SHARE, LOTS_PER_SHARE, ONE, OPTIMISTIC, TIMER, Config
from queuesim.synthetic import (
    CAP,
    STREAM_SEED,
    Event,
    Paths,
    SweepBook,
    aggressive_orders,
    bare_events,
    others_best,
    sweep_events,
)


@dataclass(frozen=True)
class Setup:
    """One configuration of the table in docs/replay-rule.md, section 3.2."""

    name: str
    tick: int  # millionths
    book: str = "bare"  # "bare" (no book of the others) or "sweep"
    bridge: bool = False  # the Monte Carlo's sizing and quotes once per step
    queue_model: int = OPTIMISTIC
    latency_ns: int = 0  # feed = order = cancel
    fee_rate: int = 0
    rebate_rate: int = 0

    def config(self) -> Config:
        return Config(
            tick=self.tick,
            feed_latency=self.latency_ns,
            order_latency=self.latency_ns,
            cancel_latency=self.latency_ns,
            queue_model=self.queue_model,
            fee_rate=self.fee_rate,
            rebate_rate=self.rebate_rate,
        )


@dataclass
class Result:
    """Per-path results of one policy under one setup (dollars and shares)."""

    pnl: Array
    q_T: Array
    fills: Array
    objective: Array
    spread: Array
    inventory: Array
    settlement: Array
    fees: Array  # rebates minus fees
    counts: Counter[str] = field(default_factory=Counter)


def path_events(
    par: Params, paths: Paths, i: int, setup: Setup, delta_lots: int
) -> tuple[list[Event], Counter[str]]:
    """The others' events on path i; its stream of random numbers depends on i only."""
    rng = np.random.default_rng(np.random.SeedSequence(STREAM_SEED, spawn_key=(i,)))
    p = paths.p[:-1, i]
    end = paths.n_steps * paths.step_ns
    outcome = int(paths.y[i])
    if setup.book == "bare":
        orders = aggressive_orders(par, p, paths.step_ns, rng)
        return bare_events(orders, setup.tick, delta_lots, end, outcome), Counter(orders.counts)
    if setup.book == "sweep":
        events, counts = sweep_events(par, p, paths.step_ns, setup.tick, rng, outcome, SweepBook())
        return events, Counter(counts)
    raise ValueError(f"book {setup.book}")


def run(
    par: Params,
    policies: list[Policy],
    paths: Paths,
    setup: Setup,
    path_ids: list[int],
) -> tuple[dict[str, Result], Counter[str]]:
    """All policies on the given paths under one setup."""
    delta = par.Delta * LOTS_PER_SHARE
    sizing = Sizing(delta_lots=delta, bound_lots=par.Q * LOTS_PER_SHARE, bridge=setup.bridge)
    stream: Counter[str] = Counter()
    events = []
    for i in path_ids:
        ev, c = path_events(par, paths, i, setup, delta)
        events.append(np.asarray(ev, dtype=np.int64))
        stream.update(c)
        stream["events"] += len(ev)
    stream["paths"] = len(path_ids)
    P = paths.p[:, path_ids]
    out = {
        policy.name: _one_policy(par, policy, paths, path_ids, P, setup, sizing, events)
        for policy in policies
    }
    return out, stream


def _one_policy(
    par: Params,
    policy: Policy,
    paths: Paths,
    path_ids: list[int],
    P: Array,
    setup: Setup,
    sizing: Sizing,
    events: list[np.ndarray],
) -> Result:
    h = par.T / paths.n_steps
    step = paths.step_ns
    lat = setup.latency_ns
    tick = setup.tick
    engines = [Engine(setup.config(), ev, readable_errors=False) for ev in events]
    quoters = [Quoter(e) for e in engines]
    moves = Moves()
    counts: Counter[str] = Counter()
    n_paths = len(path_ids)
    run_penalty = np.zeros(n_paths)

    def act(j: int, n: int, bid: float, ask: float) -> None:
        qt = quoters[j]
        p_n = float(P[n, j])
        best: tuple[int | None, int | None] = (None, None)
        if setup.book == "sweep":
            b, a = others_best(p_n, tick)
            best = (b, a)
            if not math.isnan(bid) and bid > b / ONE:
                counts["bid_better_than_others"] += 1
            if not math.isnan(ask) and ask < a / ONE:
                counts["ask_better_than_others"] += 1
        else:
            if not math.isnan(bid) and bid > min(p_n + CAP, par.p_max):
                counts["bid_beyond_cap"] += 1
            if not math.isnan(ask) and ask < max(p_n - CAP, par.p_min):
                counts["ask_beyond_cap"] += 1
        tb, ta = targets(bid, ask, qt.position, policy.bounded, tick, sizing, best, True, moves)
        qt.want(BID, tb)
        qt.want(ASK, ta)

    def requote(j: int, n: int) -> None:
        qsh = np.array([quoters[j].position / LOTS_PER_SHARE])
        bid, ask = policy.quote(n, n * h, P[n, j : j + 1], qsh)
        act(j, n, float(bid[0]), float(ask[0]))

    def pump(j: int, n: int, until_timer: int | None) -> None:
        """Messages of path j until the timer of step `until_timer` (or the end); n is the step
        whose prices hold while they arrive."""
        eng, qt = engines[j], quoters[j]
        while (m := eng.next()) is not None:
            if m[1] == TIMER:
                if m[2] == until_timer:
                    return
                raise AssertionError("unexpected timer")
            changed = qt.hear(m)
            if changed and not setup.bridge and not qt.done and n >= 0:
                requote(j, n)
        if until_timer is not None:
            raise AssertionError("the engine ended before the timer")

    for n in range(paths.n_steps):
        t = n * h
        for j in range(n_paths):
            engines[j].timer(n * step + lat, n)
            pump(j, n - 1, n)
        q = np.array([qt.position for qt in quoters], dtype=np.float64) / LOTS_PER_SHARE
        s = varsigma(par, t, P[n])
        run_penalty += par.gamma * q * q * s * s * h
        bid, ask = policy.quote(n, t, P[n], q)
        if np.any((bid < 0) | (bid > 1) | (ask < 0) | (ask > 1)):
            raise ValueError(f"{policy.name}: quote outside [0, 1]")
        for j in range(n_paths):
            act(j, n, float(bid[j]), float(ask[j]))
    for j in range(n_paths):
        pump(j, paths.n_steps - 1, None)
    result = _collect(par, paths, path_ids, P, engines, quoters, run_penalty, lat, step)
    result.counts.update(counts)
    result.counts["moved_inside"] += moves.inside
    result.counts["no_room"] += moves.no_room
    return result


def _collect(
    par: Params,
    paths: Paths,
    path_ids: list[int],
    P: Array,
    engines: list[Engine],
    quoters: list[Quoter],
    run_penalty: Array,
    lat: int,
    step: int,
) -> Result:
    n = len(path_ids)
    pnl, q_T, fills, objective = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    spread, inventory, settlement, fees = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    counts: Counter[str] = Counter()
    N = paths.n_steps
    for j, (eng, qt) in enumerate(zip(engines, quoters, strict=True)):
        cash, position = eng.account()[0], eng.account()[1]
        if cash != qt.cash or position != 0 or qt.position != 0 or not qt.done:
            raise AssertionError("the quoter's account differs from the engine's")
        counts.update(qt.counts)
        y = int(paths.y[path_ids[j]])
        if qt.outcome != y:
            raise AssertionError("settled at the wrong outcome")
        pT = float(P[N, j])
        qsh = qt.position_at_settle / LOTS_PER_SHARE
        X = qt.cash_before_settle / CASH_PER_SHARE  # dollars, fees included
        pnl[j] = qt.cash / CASH_PER_SHARE
        q_T[j] = qsh
        fills[j] = len(qt.fills)
        objective[j] = X + qsh * pT - par.gamma_T * qsh * qsh * pT * (1.0 - pT) - run_penalty[j]
        held = np.zeros(N + 1)  # position change by step, in shares
        for f in qt.fills:
            k = min((f.time - lat) // step, N - 1)
            signed = f.size / LOTS_PER_SHARE * (1 if f.side == BID else -1)
            spread[j] += signed * (float(P[k, j]) - f.price / ONE)
            fees[j] -= f.net_fee / CASH_PER_SHARE
            held[k] += signed
        q_end = np.cumsum(held[:N])
        inventory[j] = float(np.sum(q_end * np.diff(P[:, j])))
        settlement[j] = qsh * (y - pT)
        if abs(spread[j] + inventory[j] + settlement[j] + fees[j] - pnl[j]) > 1e-6 * max(1.0, abs(pnl[j])):
            raise AssertionError("the decomposition does not add up to the PnL")
    return Result(pnl, q_T, fills, objective, spread, inventory, settlement, fees, counts)


__all__ = ["ASK", "BID", "Result", "Setup", "run"]
