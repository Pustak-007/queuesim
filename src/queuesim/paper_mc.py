"""Monte Carlo of section 4.4 of Feil and Nendel, with the conventions of docs/reproduction-rule.md.

Policies see (step n, time t, price p, inventory q) for all paths at once and return bid and ask
(NaN = no quote on that side). Prices follow Euler-Maruyama in p projected on [p_min, p_max]; fills
are Poisson counts per step at the quoted prices, each of size Delta. Bounded policies quote no bid
at q = Q and no ask at q = -Q, and fills that would pass the bound within one step are cut and
counted. The objective of the control problem is accumulated beside the PnL, so that the solver's
value V(0, p0, 0) can be checked against the simulated optimal policy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from queuesim.hjb import Solution
from queuesim.model import (
    Array,
    Params,
    hamiltonian_ask,
    hamiltonian_bid,
    intensity_ask,
    intensity_bid,
    k_of_t,
    varsigma,
)

SEED = 20261218
QuoteFn = Callable[[float, float, Array, Array], tuple[Array, Array]]  # slot (may be fractional), t, p, q


@dataclass(frozen=True)
class Policy:
    name: str
    quote: QuoteFn
    bounded: bool


@dataclass
class _State:
    X: Array
    q: Array
    run: Array  # the running penalty gamma sum q^2 varsigma^2 h
    beyond: NDArray[np.bool_]
    per_path: Array  # fills of each path
    cut: int = 0
    fills: int = 0


@dataclass
class Outcome:
    """Per-path results of one policy."""

    pnl: Array
    q_T: Array
    objective: Array
    marked: Array  # X_T + q_T p_T: E[PnL] = E[marked] since P(Y = 1 | F_T) = p_T
    p_T: Array
    y: Array
    cut: int  # fills cut at the inventory bound
    fills: int
    beyond: int  # paths whose |q| ever exceeded Q (unbounded policies)
    fills_per_path: Array | None = None


def _interp_rows(sol: Solution, m: float, p: Array, cols: NDArray[np.int64]) -> Array:
    """V(t, p, q[cols]) per path: linear in p on the uniform grid, linear in t between kept times."""
    lo_m = int(np.floor(m))
    hi_m = min(lo_m + 1, len(sol.t) - 1)
    wt = m - lo_m
    dp = sol.p[1] - sol.p[0]
    x = (p - sol.p[0]) / dp
    j = np.clip(np.floor(x).astype(np.int64), 0, len(sol.p) - 2)
    w = x - j
    out = np.zeros_like(p)
    for mm, weight in ((lo_m, 1.0 - wt), (hi_m, wt)):
        if weight == 0.0:
            continue
        Vm = sol.V[mm]
        out += weight * ((1.0 - w) * Vm[j, cols] + w * Vm[j + 1, cols])
    return out


def optimal(sol: Solution, steps_per_slot: int = 1, quotes: int | str | None = "solution") -> Policy:
    """Quotes from V by linear interpolation (p, and t when the Monte Carlo step is finer)."""
    par = sol.params
    grid = sol.quotes if quotes == "solution" else quotes
    assert grid is None or isinstance(grid, int)
    nq = len(sol.q)

    def quote(n: float, t: float, p: Array, q: Array) -> tuple[Array, Array]:
        m = n / steps_per_slot
        i = np.rint((q + par.Q) / par.Delta).astype(np.int64)
        if np.any((i < 0) | (i >= nq)) or np.any(sol.q[i] != q):
            raise ValueError("inventory off the grid")
        v = _interp_rows(sol, m, p, i)
        bid = np.full_like(p, np.nan)
        ask = np.full_like(p, np.nan)
        up, down = i < nq - 1, i > 0
        if up.any():
            zb = (v[up] - _interp_rows(sol, m, p[up], i[up] + 1)) / par.Delta
            bid[up] = hamiltonian_bid(par, t, p[up], zb, grid)[1]
        if down.any():
            za = (v[down] - _interp_rows(sol, m, p[down], i[down] - 1)) / par.Delta
            ask[down] = hamiltonian_ask(par, t, p[down], za, grid)[1]
        return bid, ask

    return Policy("optimal", quote, bounded=True)


def myopic(par: Params, quotes: int | None, bounded: bool = False) -> Policy:
    """The maximisers at z = 0 (instantaneous expected mark-to-market profit); by default without
    the inventory bound (footnote 4), with `bounded` withdrawn at |q| = Q like the other policies."""

    def quote(n: float, t: float, p: Array, q: Array) -> tuple[Array, Array]:
        zero = np.zeros_like(p)
        bid = hamiltonian_bid(par, t, p, zero, quotes)[1]
        ask = hamiltonian_ask(par, t, p, zero, quotes)[1]
        if bounded:
            bid, ask = np.where(q >= par.Q, np.nan, bid), np.where(q <= -par.Q, np.nan, ask)
        return bid, ask

    return Policy("myopic", quote, bounded=bounded)


def avellaneda_stoikov(par: Params) -> Policy:
    """Avellaneda and Stoikov (2008), adapted as in docs/reproduction-rule.md section 7."""
    g = 2.0 * par.gamma  # exponential-utility coefficient matching the running penalty

    def quote(n: float, t: float, p: Array, q: Array) -> tuple[Array, Array]:
        s2 = varsigma(par, t, p) ** 2
        left = par.T - t
        r = p - q * g * s2 * left
        half = 0.5 * g * s2 * left + np.log1p(g * par.Delta / k_of_t(par, t)) / (g * par.Delta)
        bid = np.clip(r - half, 0.0, 1.0)
        ask = np.clip(r + half, 0.0, 1.0)
        bid = np.where(q >= par.Q, np.nan, bid)
        ask = np.where(q <= -par.Q, np.nan, ask)
        return bid, ask

    return Policy("avellaneda_stoikov", quote, bounded=True)


def simulate(
    par: Params,
    policies: list[Policy],
    n_paths: int,
    n_steps: int,
    seed: int = SEED,
    p0: float = 0.5,
) -> dict[str, Outcome]:
    """All policies on the same price paths and outcomes; fills from a stream of their own per policy.

    Seed children, in order: prices, outcome, then one per policy in the order given (the rule's order
    is myopic, optimal, Avellaneda-Stoikov), then the bootstrap (used by `table`).
    """
    children = np.random.SeedSequence(seed).spawn(3 + len(policies))  # last: bootstrap_rng
    prices = np.random.default_rng(children[0])
    outcome = np.random.default_rng(children[1])
    fill_rngs = [np.random.default_rng(c) for c in children[2 : 2 + len(policies)]]
    h = par.T / n_steps
    p = np.full(n_paths, p0)
    zeros = np.zeros(n_paths)
    state = [
        _State(zeros.copy(), zeros.copy(), zeros.copy(), np.zeros(n_paths, dtype=bool), zeros.copy())
        for _ in policies
    ]
    for n in range(n_steps):
        t = n * h
        s = varsigma(par, t, p)
        for pol, st, rng in zip(policies, state, fill_rngs, strict=True):
            q = st.q
            st.run += par.gamma * q * q * s * s * h
            bid, ask = pol.quote(n, t, p, q)
            if np.any((bid < 0) | (bid > 1) | (ask < 0) | (ask > 1)):  # NaN (no quote) compares False
                raise ValueError(f"{pol.name}: quote outside [0, 1]")
            lb = np.where(np.isnan(bid), 0.0, intensity_bid(par, t, p, np.nan_to_num(bid)))
            la = np.where(np.isnan(ask), 0.0, intensity_ask(par, t, p, np.nan_to_num(ask)))
            nb = rng.poisson(lb * h).astype(np.float64)
            na = rng.poisson(la * h).astype(np.float64)
            if pol.bounded:
                room_b = np.maximum((par.Q - q) / par.Delta, 0.0)
                room_a = np.maximum((q + par.Q) / par.Delta, 0.0)
                st.cut += int(np.sum(np.maximum(nb - room_b, 0) + np.maximum(na - room_a, 0)))
                nb, na = np.minimum(nb, room_b), np.minimum(na, room_a)
            st.fills += int(nb.sum() + na.sum())
            st.per_path += nb + na
            st.X += par.Delta * (np.nan_to_num(ask) * na - np.nan_to_num(bid) * nb)
            st.q = q + par.Delta * (nb - na)
            st.beyond |= np.abs(st.q) > par.Q
        p = np.clip(p + s * np.sqrt(h) * prices.standard_normal(n_paths), par.p_min, par.p_max)
    y = (outcome.random(n_paths) < p).astype(np.float64)
    out = {}
    for pol, st in zip(policies, state, strict=True):
        X, q = st.X, st.q
        objective = X + q * p - par.gamma_T * q * q * p * (1.0 - p) - st.run
        marked = X + q * p
        out[pol.name] = Outcome(
            X + q * y, q, objective, marked, p, y, st.cut, st.fills, int(st.beyond.sum()), st.per_path
        )
    return out


# --- statistics ---------------------------------------------------------------------------------------


def var_es(pnl: Array, level: float = 0.05) -> tuple[float, float]:
    """VaR = minus the k-th smallest PnL, ES = minus the mean of the k smallest, k = ceil(level N)."""
    k = int(np.ceil(level * len(pnl)))
    worst = np.partition(pnl, k - 1)[:k]
    return float(-np.max(worst)), float(-np.mean(worst))


def statistics(pnl: Array, q_T: Array) -> dict[str, float]:
    var, es = var_es(pnl)
    return {
        "mean": float(np.mean(pnl)),
        "std": float(np.std(pnl, ddof=1)),
        "abs_q": float(np.mean(np.abs(q_T))),
        "var5": var,
        "es5": es,
    }


def table(outcome: Outcome, rng: np.random.Generator, resamples: int = 2000) -> dict[str, dict[str, float]]:
    """Each statistic with its standard error and 95% bootstrap interval (mean: SE = std / sqrt N)."""
    point = statistics(outcome.pnl, outcome.q_T)
    n = len(outcome.pnl)
    draws = {key: np.empty(resamples) for key in point}
    for b in range(resamples):
        idx = rng.integers(0, n, n)
        for key, value in statistics(outcome.pnl[idx], outcome.q_T[idx]).items():
            draws[key][b] = value
    out = {}
    for key, value in point.items():
        se = point["std"] / np.sqrt(n) if key == "mean" else float(np.std(draws[key], ddof=1))
        lo, hi = np.quantile(draws[key], [0.025, 0.975])
        out[key] = {"value": value, "se": float(se), "lo": float(lo), "hi": float(hi)}
    return out


def bootstrap_rng(n_policies: int, seed: int = SEED) -> np.random.Generator:
    """The stream after the policies' fill streams (the rule's last seed child)."""
    return np.random.default_rng(np.random.SeedSequence(seed).spawn(3 + n_policies)[2 + n_policies])
