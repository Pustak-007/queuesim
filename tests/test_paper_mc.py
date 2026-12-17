"""Checks of the Monte Carlo of section 4.4 and of the solver's value against simulation."""

from __future__ import annotations

import numpy as np
import pytest

from queuesim import model as M
from queuesim import paper_mc as mc
from queuesim.hjb import Solution, solve

SMALL = M.Params(A0=20.0, A1=30.0, Q=30, Delta=10)


@pytest.fixture(scope="module")
def small() -> Solution:
    return solve(SMALL, 200, 80)


def _no_quotes(name: str, bounded: bool) -> mc.Policy:
    def quote(n: int, t: float, p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nan = np.full_like(p, np.nan)
        return nan, nan

    return mc.Policy(name, quote, bounded)


@pytest.fixture(scope="module")
def averse() -> Solution:
    """A model where the running penalty is a large part of the objective."""
    return solve(SMALL.with_(gamma=0.05), 200, 80)


def test_value_against_simulated_objective_when_inventory_is_costly(averse: Solution) -> None:
    par = averse.params
    out = mc.simulate(par, [mc.optimal(averse)], 4000, 200)["optimal"]
    value = float(np.interp(0.5, averse.p, averse.V[0][:, len(averse.q) // 2]))
    se = float(np.std(out.objective, ddof=1) / np.sqrt(len(out.objective)))
    assert abs(np.mean(out.objective) - value) <= 3 * se + 0.05
    penalty = out.marked - par.gamma_T * out.q_T**2 * out.p_T * (1 - out.p_T) - out.objective
    assert np.mean(penalty) > 0.1  # several times the tolerance: a wrong penalty shows


def test_value_against_simulated_objective(small: Solution) -> None:
    """V(0, 1/2, 0) is the optimum: the optimal policy attains it, the others do not exceed it."""

    def wide(n: int, t: float, p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bid, ask = np.maximum(p - 0.08, 0.0), np.minimum(p + 0.08, 1.0)
        return np.where(q >= SMALL.Q, np.nan, bid), np.where(q <= -SMALL.Q, np.nan, ask)

    policies = [mc.myopic(SMALL, small.quotes), mc.optimal(small), mc.avellaneda_stoikov(SMALL)]
    policies.append(mc.Policy("wide", wide, True))
    out = mc.simulate(SMALL, policies, 4000, 200)
    value = float(np.interp(0.5, small.p, small.V[0][:, len(small.q) // 2]))
    for name, o in out.items():
        se = float(np.std(o.objective, ddof=1) / np.sqrt(len(o.objective)))
        mean = float(np.mean(o.objective))
        assert mean <= value + 3 * se, name
        if name == "optimal":
            assert abs(mean - value) <= 3 * se + 0.05
        # settlement: E[q_T Y] = E[q_T p_T], and the outcome adds the noise of a coin per path
        diff = o.pnl - o.marked
        assert abs(np.mean(diff)) <= 4 * np.std(diff, ddof=1) / np.sqrt(len(diff)) + 1e-12, name
        assert np.std(diff) > 0.1 * np.std(o.q_T) or np.all(o.q_T == 0), name
    # a quoter that is too wide is worse by more than the noise: the check can tell policies apart
    gap = out["optimal"].objective - out["wide"].objective
    assert np.mean(gap) > 3 * np.std(gap, ddof=1) / np.sqrt(len(gap))
    assert out["optimal"].fills > 1000 and out["myopic"].beyond > 0


def test_bounded_policies_stay_within_the_bound(small: Solution) -> None:
    out = mc.simulate(SMALL.with_(A0=200.0), [mc.avellaneda_stoikov(SMALL.with_(A0=200.0))], 500, 100)
    o = out["avellaneda_stoikov"]
    assert np.max(np.abs(o.q_T)) <= SMALL.Q and o.beyond == 0
    assert o.cut > 0  # with 200 fills per unit time and steps of 0.01, two fills in a step happen


def test_fill_counts_match_the_intensity() -> None:
    """A policy that always quotes p -+ 0.03 gets Poisson fills at the model's rate."""
    par = SMALL.with_(sigma0=0.0, sigma1=0.0, sigma2=0.0, gamma_T=0.0)

    def quote(n: int, t: float, p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return p - 0.03, p + 0.03

    out = mc.simulate(par, [mc.Policy("fixed", quote, False)], 2000, 100)
    t = (np.arange(100) / 100)[:, None]
    expected = 2000 * float(
        np.sum(M.intensity_bid(par, t, 0.5, 0.47) + M.intensity_ask(par, t, 0.5, 0.53)) / 100
    )
    assert abs(out["fixed"].fills - expected) < 4 * np.sqrt(expected)
    # and the cash is the spread earned on each fill: X + q p with p = 1/2 fixed
    o = out["fixed"]
    np.testing.assert_allclose(np.sum(o.objective), out["fixed"].fills * SMALL.Delta * 0.03, rtol=1e-9)


def test_no_quotes_no_pnl_and_common_prices() -> None:
    out = mc.simulate(SMALL, [_no_quotes("a", True), _no_quotes("b", False)], 300, 50)
    for o in out.values():
        assert np.all(o.pnl == 0) and o.fills == 0


def test_var_and_es_conventions() -> None:
    pnl = np.arange(1, 10001, dtype=float) - 501.0  # the 500 smallest are -500 ... -1
    var, es = mc.var_es(pnl)
    assert var == 1.0 and es == pytest.approx(250.5)
    stats = mc.statistics(pnl, -pnl)
    assert stats["abs_q"] == pytest.approx(np.mean(np.abs(pnl)))


def test_bootstrap_interval_covers_and_has_the_right_width() -> None:
    rng = np.random.default_rng(1)
    o = mc.Outcome(
        rng.normal(3.0, 2.0, 10000),
        rng.normal(0, 1, 10000),
        np.zeros(1),
        np.zeros(1),
        np.zeros(1),
        np.zeros(1),
        0,
        0,
        0,
    )
    tab = mc.table(o, np.random.default_rng(2), resamples=300)
    assert tab["mean"]["se"] == pytest.approx(0.02, rel=0.05)
    assert tab["std"]["lo"] < 2.0 < tab["std"]["hi"]
    assert tab["std"]["se"] == pytest.approx(2.0 / np.sqrt(2 * 10000), rel=0.2)
    # VaR of N(3, 2) at 5%: -(3 - 1.645 * 2)
    assert tab["var5"]["lo"] < 0.2897 < tab["var5"]["hi"]


def test_spread_income_limit() -> None:
    """gamma = gamma_T = 0, bound out of reach: V(0, p, 0) = E int (H^b + H^a)(s, p_s; 0) ds.

    The expectation is simulated in the log-odds with the exact martingale drift, independently of
    the solver's grid, Neumann rows and fixed point.
    """
    par = M.Params(gamma=0.0, gamma_T=0.0, Q=3000)
    sol = solve(par, 500, 50, keep=[0])
    assert sol.diverged == 0 and sol.at_limit == 0
    rng = np.random.default_rng(11)
    n_paths, n_steps = 4000, 1000
    dt = par.T / n_steps
    for p0 in (0.1, 0.3, 0.5):
        x = np.full(n_paths, np.log(p0 / (1 - p0)))
        income = np.zeros(n_paths)
        for n in range(n_steps + 1):
            t = n * dt
            p = 1.0 / (1.0 + np.exp(-x))
            zero = np.zeros_like(p)
            rate = M.hamiltonian_bid(par, t, p, zero, None)[0] + M.hamiltonian_ask(par, t, p, zero, None)[0]
            income += rate * dt * (0.5 if n in (0, n_steps) else 1.0)
            s = M.sigma_latent(par, t, x)
            x = x + 0.5 * s**2 * np.tanh(x / 2) * dt + s * np.sqrt(dt) * rng.standard_normal(n_paths)
        se = float(np.std(income, ddof=1) / np.sqrt(n_paths))
        value = float(np.interp(p0, sol.p, sol.V[0][:, len(sol.q) // 2]))
        assert abs(value - income.mean()) <= 3 * se + 1e-3, (p0, value, income.mean(), se)


def test_settlement_draws_the_outcome_with_probability_p_T() -> None:
    def buy(n: int, t: float, p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.where(q >= SMALL.Q, np.nan, np.maximum(p - 0.01, 0.0)), np.full_like(p, np.nan)

    o = mc.simulate(SMALL.with_(sigma0=2.0), [mc.Policy("buy", buy, True)], 4000, 100)["buy"]
    np.testing.assert_allclose(o.pnl - o.marked, o.q_T * (o.y - o.p_T), atol=1e-9)
    assert set(np.unique(o.y)) <= {0.0, 1.0}
    assert np.mean(o.y[o.p_T < 0.25]) < 0.25 and np.mean(o.y[o.p_T > 0.75]) > 0.75
    assert min(np.sum(o.p_T < 0.25), np.sum(o.p_T > 0.75)) > 200  # both tails are reached


def test_policies_quote_what_they_should(small: Solution) -> None:
    """Myopic = brute-force argmax at z = 0; optimal = the solver's quotes; AS = its formula."""
    from queuesim.hjb import quotes_at

    rng = np.random.default_rng(5)
    p = rng.uniform(0.02, 0.98, 30)
    t = 0.3
    grid = np.linspace(0, 1, 200_001)
    bid, ask = mc.myopic(SMALL, None).quote(0, t, p, np.zeros_like(p))
    for k in range(len(p)):
        assert abs(bid[k] - grid[np.argmax(M.intensity_bid(SMALL, t, p[k], grid) * (p[k] - grid))]) <= 1e-5
        assert abs(ask[k] - grid[np.argmax(M.intensity_ask(SMALL, t, p[k], grid) * (grid - p[k]))]) <= 1e-5
    n = 60
    tn = float(small.t[n])
    q = rng.choice(small.q, len(p))
    b, a = mc.optimal(small).quote(n, tn, p, q)
    rb, ra = quotes_at(small, tn, p)
    cols = np.rint((q + SMALL.Q) / SMALL.Delta).astype(int)
    np.testing.assert_allclose(b, rb[np.arange(len(p)), cols], atol=1e-12)
    np.testing.assert_allclose(a, ra[np.arange(len(p)), cols], atol=1e-12)
    # Avellaneda-Stoikov at one point by hand: r = p - q (2 gamma) varsigma^2 (T - t)
    pq, qq = np.array([0.4]), np.array([20.0])
    b, a = mc.avellaneda_stoikov(SMALL).quote(0, 0.25, pq, qq)
    s2 = M.varsigma(SMALL, 0.25, 0.4) ** 2
    g = 2 * SMALL.gamma
    r = 0.4 - 20.0 * g * s2 * 0.75
    half = 0.5 * g * s2 * 0.75 + np.log(1 + g * SMALL.Delta / M.k_of_t(SMALL, 0.25)) / (g * SMALL.Delta)
    np.testing.assert_allclose([b[0], a[0]], [r - half, r + half], rtol=1e-12)
    assert (a[0] + b[0]) / 2 < 0.4  # long: the quotes move down
