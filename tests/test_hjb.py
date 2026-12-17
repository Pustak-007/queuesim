"""Checks of the HJB solver that could fail (docs/reproduction-rule.md section 4).

Most tests use a model with lower activity and a smaller inventory bound (SMALL), where coarse grids
already converge; the conditions they test hold for any parameters. Table 1 itself appears where the
check is about Table 1 (curvature, maximisers).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from queuesim import model as M
from queuesim.hjb import (
    Solution,
    quotes_at,
    second_difference,
    solve,
    solve_latent,
    spread_and_skew,
    terminal,
)

TABLE1 = M.Params()
SMALL = M.Params(A0=20.0, A1=30.0, Q=30, Delta=10)


@pytest.fixture(scope="module")
def small() -> Solution:
    return solve(SMALL, 200, 40)


# --- the intensities and the maximisers ---------------------------------------------------------------


def test_curvature_and_monotonicity_on_table_1() -> None:
    """(A3 iii, iv) by finite differences of the intensities themselves, not of their logarithms."""
    worst = -np.inf
    for t in np.linspace(0.0, 1.0, 11):
        for p in np.linspace(TABLE1.p_min, TABLE1.p_max, 41):
            pi = np.linspace(1e-3, 1 - 1e-3, 999)
            e = 1e-5
            for lam, sign in ((M.intensity_bid, 1.0), (M.intensity_ask, -1.0)):
                f0, fp, fm = lam(TABLE1, t, p, pi), lam(TABLE1, t, p, pi + e), lam(TABLE1, t, p, pi - e)
                d1 = (fp - fm) / (2 * e)
                d2 = (fp - 2 * f0 + fm) / e**2
                assert np.all(sign * d1 > 0)
                worst = max(worst, float(np.max(f0 * d2 / d1**2)))
    assert worst < 2.0
    assert worst > 0.5  # the ratio is near 1 where the exponential factor dominates: the test sees it


@pytest.mark.parametrize("side", ["bid", "ask"])
def test_maximiser_equals_brute_force(side: str) -> None:
    rng = np.random.default_rng(7)
    grid = np.linspace(0.0, 1.0, 1_000_001)
    reached = {"zero": 0, "one": 0, "inner": 0}
    for _ in range(150):
        t, p = rng.random(), rng.uniform(TABLE1.p_min, TABLE1.p_max)
        z = rng.choice([rng.normal(0, 0.03), rng.normal(0, 0.6)])
        if side == "bid":
            exact = M.best_bid(TABLE1, t, np.array([p]), np.array([z]))[0]
            brute = grid[np.argmax(M.intensity_bid(TABLE1, t, p, grid) * (p - grid - z))]
        else:
            exact = M.best_ask(TABLE1, t, np.array([p]), np.array([z]))[0]
            brute = grid[np.argmax(M.intensity_ask(TABLE1, t, p, grid) * (grid - p - z))]
        assert abs(exact - brute) <= 1e-6
        reached["zero" if exact == 0 else "one" if exact == 1 else "inner"] += 1
    assert min(reached.values()) >= 5, reached


@pytest.mark.parametrize("side", ["bid", "ask"])
def test_quote_grid_equals_brute_force_over_the_grid(side: str) -> None:
    """The two-point search of `on_grid` gives the maximum over the whole quote grid."""
    rng = np.random.default_rng(8)
    quotes = 997
    grid = np.arange(quotes + 1) / quotes
    p = rng.uniform(TABLE1.p_min, TABLE1.p_max, 400)
    z = rng.normal(0, 0.05, 400)
    t = 0.3
    ham = M.hamiltonian_bid if side == "bid" else M.hamiltonian_ask
    lam = M.intensity_bid if side == "bid" else M.intensity_ask
    H, _pi, _ = ham(TABLE1, t, p, z, quotes)
    for k in range(len(p)):
        gain = (p[k] - grid - z[k]) if side == "bid" else (grid - p[k] - z[k])
        values = TABLE1.Delta * lam(TABLE1, t, p[k], grid) * gain
        assert H[k] == pytest.approx(values.max(), rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("side", ["bid", "ask"])
def test_derivative_of_h_is_minus_delta_lambda(side: str) -> None:
    """Prop. 3.2 iv: -dH/dz = Delta Lambda(pi*)."""
    rng = np.random.default_rng(9)
    p = rng.uniform(0.02, 0.98, 200)
    z = rng.normal(0, 0.02, 200)
    t, e = 0.6, 1e-6
    ham = M.hamiltonian_bid if side == "bid" else M.hamiltonian_ask
    lam = M.intensity_bid if side == "bid" else M.intensity_ask
    _, pi, _ = ham(TABLE1, t, p, z, None)
    slope = (ham(TABLE1, t, p, z + e, None)[0] - ham(TABLE1, t, p, z - e, None)[0]) / (2 * e)
    np.testing.assert_allclose(-slope, TABLE1.Delta * lam(TABLE1, t, p, pi), rtol=1e-6)


def test_root_function_is_u() -> None:
    """The maximiser solves u(pi) = z (Prop. 3.2 i), with u from its definition by differences."""
    p, z, t = np.array([0.03, 0.4, 0.8]), np.array([0.01, -0.02, 0.005]), 0.2
    for best, lam, sign in ((M.best_bid, M.intensity_bid, 1), (M.best_ask, M.intensity_ask, -1)):
        pi = best(TABLE1, t, p, z)
        e = 1e-7
        d = (lam(TABLE1, t, p, pi + e) - lam(TABLE1, t, p, pi - e)) / (2 * e)
        u = sign * (p - pi) - sign * lam(TABLE1, t, p, pi) / d  # u^b = G - L/L', u^a = G + L/L'
        np.testing.assert_allclose(u, z, atol=1e-7)


# --- the scheme -------------------------------------------------------------------------------------


def test_second_difference_is_exact_on_quadratics_and_neumann() -> None:
    p = np.linspace(0.0, 1.0, 11)
    D2 = second_difference(10, 0.1)
    np.testing.assert_allclose((D2 @ (3 * p**2))[1:-1], 6.0, rtol=1e-12)
    # with zero slope at the ends, cos(pi p) has u'' = -pi^2 cos at the ends too, to O(dp^2)
    u = np.cos(np.pi * p)
    assert abs((D2 @ u)[0] + np.pi**2) < 0.1 and abs((D2 @ u)[-1] - np.pi**2) < 0.1


def test_terminal_condition_and_fixed_point_converged(small: Solution) -> None:
    np.testing.assert_array_equal(small.V[-1], terminal(SMALL, small.p, small.q))
    assert small.at_limit == 0 and small.diverged == 0
    assert max(small.iterations) < 200


def test_mirror_symmetry(small: Solution) -> None:
    """V(t, p, q) = V(t, 1 - p, -q) and Skew(t, p, q) = -Skew(t, 1 - p, -q); zero skew at the centre."""
    for m in (0, len(small.t) // 2, len(small.t) - 2):
        V = small.V[m]
        np.testing.assert_allclose(V, V[::-1, ::-1], rtol=0, atol=1e-12)
        _, skew = spread_and_skew(small, float(small.t[m]), small.p)
        inner = skew[:, 1:-1]
        np.testing.assert_allclose(inner, -inner[::-1, ::-1], rtol=0, atol=1e-9)
        centre = len(small.p) // 2
        assert abs(skew[centre, len(small.q) // 2]) < 1e-9


def test_value_and_quotes_respond_to_inventory_as_they_must(small: Solution) -> None:
    """V is largest at q = 0 at the centre; the skew falls with q at p = 1/2 (Fig. 3)."""
    centre = len(small.p) // 2
    V = small.V[0][centre]
    assert np.argmax(V) == len(small.q) // 2
    _, skew = spread_and_skew(small, 0.0, np.array([0.5]))
    assert np.all(np.diff(skew[0, 1:-1]) < 0)


def _frozen(par: M.Params) -> M.Params:
    return par.with_(sigma0=0.0, sigma1=0.0, sigma2=0.0)


def _ode_reference(par: M.Params, p: np.ndarray) -> np.ndarray:
    """With sigma = 0 the price stays put and the equation is an ODE in t over q, for each p."""
    q = par.q_grid
    shape = (len(p), len(q))
    pp = np.broadcast_to(p[:, None], (len(p), len(q) - 1))

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        V = y.reshape(shape)
        hb = np.zeros(shape)
        ha = np.zeros(shape)
        hb[:, :-1] = M.hamiltonian_bid(par, t, pp, (V[:, :-1] - V[:, 1:]) / par.Delta, None)[0]
        ha[:, 1:] = M.hamiltonian_ask(par, t, pp, (V[:, 1:] - V[:, :-1]) / par.Delta, None)[0]
        return -(hb + ha).ravel()  # V_t = gamma q^2 varsigma^2 - H, and varsigma = 0

    y_T = terminal(par, p, q).ravel()
    run = solve_ivp(rhs, (par.T, 0.0), y_T, method="Radau", rtol=1e-10, atol=1e-12)
    assert run.success
    return run.y[:, -1].reshape(shape)


@pytest.mark.parametrize("par", [_frozen(SMALL), _frozen(TABLE1.with_(Q=10))], ids=["small", "Q=Delta"])
def test_frozen_price_limit_against_ode_with_order_one(par: M.Params) -> None:
    n_p = 4
    p = np.linspace(par.p_min, par.p_max, n_p + 1)
    reference = _ode_reference(par, p)
    errors = []
    for n_t in (400, 800, 1600):
        sol = solve(par, n_t, n_p, quotes=None, keep=[0])
        errors.append(float(np.max(np.abs(sol.V[0] - reference))))
    assert errors[0] > 1e-6  # the time error is visible at all
    for coarse, fine in itertools.pairwise(errors):
        assert 1.8 < coarse / fine < 2.2


def test_latent_route_agrees_and_the_gap_shrinks() -> None:
    gaps = []
    for n_t, n_p, n_x in ((100, 40, 80), (200, 80, 160), (400, 160, 320)):
        one = solve(SMALL, n_t, n_p, quotes=None, keep=[0])
        two = solve_latent(SMALL, n_t, n_x, keep=[0])
        probe = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        v1 = np.array([np.interp(probe, one.p, one.V[0][:, i]) for i in range(len(one.q))])
        v2 = np.array([np.interp(probe, two.p, two.V[0][:, i]) for i in range(len(two.q))])
        b1, a1 = quotes_at(one, 0.0, probe)
        b2, a2 = quotes_at(two, 0.0, probe)
        gaps.append((float(np.max(np.abs(v1 - v2))), float(np.nanmax(np.abs(np.r_[b1 - b2, a1 - a2])))))
    assert gaps[-1][0] < 2e-3 and gaps[-1][1] < 2e-4, gaps
    assert gaps[0][0] > gaps[1][0] > gaps[2][0], gaps


def test_quotes_between_inventory_levels(small: Solution) -> None:
    """Off-grid q (Fig. 2 uses q = +-25, Delta = 10): V linear in q, so z is the mean of its neighbours."""
    p = np.array([0.2, 0.5])
    on_b, on_a = quotes_at(small, 0.0, p, exact=True)
    some_b, some_a = quotes_at(small, 0.0, p, exact=True, q=[-10.0, 0.0, 10.0])
    np.testing.assert_array_equal(some_b, on_b[:, 2:5])
    np.testing.assert_array_equal(some_a, on_a[:, 2:5])
    from queuesim.hjb import values_at

    V = values_at(small, 0.0, p)
    mid_b, _ = quotes_at(small, 0.0, p, exact=True, q=[5.0])
    z = 0.5 * ((V[:, 3] - V[:, 4]) + (V[:, 4] - V[:, 5])) / SMALL.Delta
    np.testing.assert_allclose(mid_b[:, 0], M.best_bid(SMALL, 0.0, p, z), atol=1e-14)
    top_b, top_a = quotes_at(small, 0.0, p, q=[float(SMALL.Q) - 5.0])
    assert np.all(np.isnan(top_b)) and not np.any(np.isnan(top_a))


def test_model_functions_by_the_numbers_of_section_4_1() -> None:
    """Values computed by hand from the formulas of section 4.1 and Table 1."""
    assert M.k_of_t(TABLE1, 0.0) == pytest.approx(35.0)
    assert M.k_of_t(TABLE1, 1.0) == pytest.approx(50.0)
    assert M.k_of_t(TABLE1, 0.5) == pytest.approx(35.0 + 15.0 * (np.exp(0.75) - 1) / (np.exp(1.5) - 1))
    assert M.activity(TABLE1, 0.0, 0.5) == pytest.approx(100.0 * 0.5)
    assert M.activity(TABLE1, 1.0, 0.1) == pytest.approx(250.0 * 0.3)  # sqrt(0.09) = 0.3
    assert M.activity(TABLE1, 0.5, 0.2) == pytest.approx((100 + 150 * (np.e - 1) / (np.e**2 - 1)) * 0.4)
    assert M.sigma_latent(TABLE1, 0.0, 0.0) == pytest.approx(0.7)
    assert M.sigma_latent(TABLE1, 1.0, 2.0) == pytest.approx(0.6 + 0.3 + 0.1 / 5)
    assert M.sigma_latent(TABLE1, 0.5, 1.0) == pytest.approx(0.6 + 0.3 / 8 + 0.05)
    assert M.varsigma(TABLE1, 0.0, 0.5) == pytest.approx(0.25 * 0.7)
    assert M.shape_bid(TABLE1, 0.0, 0.5, 0.45) == pytest.approx((0.9 / 0.95) * np.exp(-35 * 0.05))
    assert M.shape_ask(TABLE1, 1.0, 0.3, 0.4) == pytest.approx((1.2 / 1.3) * np.exp(-50 * 0.1))


def test_values_between_kept_times_are_linear_in_t(small: Solution) -> None:
    from queuesim.hjb import values_at

    t0, t1 = float(small.t[3]), float(small.t[4])
    p = np.array([0.3, 0.5])
    mixed = values_at(small, 0.75 * t0 + 0.25 * t1, p)
    np.testing.assert_allclose(
        mixed, 0.75 * values_at(small, t0, p) + 0.25 * values_at(small, t1, p), atol=1e-12
    )
    assert np.max(np.abs(values_at(small, t0, p) - values_at(small, t1, p))) > 1e-6
