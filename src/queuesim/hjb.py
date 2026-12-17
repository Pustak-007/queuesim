"""The reduced HJB equation of Feil and Nendel, solved two independent ways.

Route 1 (`solve`) is the scheme of section 4.2: uniform grids in t and p, implicit Euler backward in
time, central second differences in p with homogeneous Neumann conditions (mirrored ghost nodes), and
per time step a fixed-point iteration over all inventories, with A_n = I - (h/2) diag(varsigma^2) D2
factorised once per step. The suprema in H are maxima over the quote grid {0, 1/M, ..., 1}.

Route 2 (`solve_latent`) shares only the model functions: it works in the log-odds x = logit p, where
the equation has a drift term, uses policy iteration on the linear system coupling all inventories,
and takes exact maximisers. The two routes discretise the same truncated problem (Neumann conditions in
x and in p are the same conditions, since v_x = f'(x) V_p), so their difference must vanish under
refinement; that is the check.

Inventory index i runs over q = -Q, ..., Q; a bid fill moves i to i + 1, an ask fill to i - 1.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from queuesim.model import (
    Array,
    Params,
    hamiltonian_ask,
    hamiltonian_bid,
    intensity_ask,
    intensity_bid,
    sigma_latent,
    varsigma,
)


@dataclass
class Solution:
    """V on the kept times. `V[m]` is V(t[m], p_j, q_i) with shape (len(p), len(q))."""

    params: Params
    t: Array
    p: Array
    q: Array
    V: Array
    iterations: list[int] = field(default_factory=list)
    at_limit: int = 0
    diverged: int = 0
    seconds: float = 0.0
    quotes: int | None = None


def terminal(par: Params, p: Array, q: Array) -> Array:
    """Phi(p, q) = -gamma_T q^2 p (1 - p) (SV)."""
    return -par.gamma_T * np.outer(p * (1.0 - p), q * q)


def second_difference(n: int, dp: float) -> sp.csr_matrix:
    """D2 on n + 1 uniform nodes with homogeneous Neumann conditions by mirrored ghost nodes."""
    main = np.full(n + 1, -2.0)
    upper = np.ones(n)
    lower = np.ones(n)
    upper[0] = 2.0  # ghost u_{-1} = u_1
    lower[-1] = 2.0  # ghost u_{n+1} = u_{n-1}
    return sp.diags([lower, main, upper], [-1, 0, 1], format="csr") / dp**2


def hamiltonians(
    par: Params, t: float, p: Array, V: Array, quotes: int | None, guess: tuple[Array, Array] | None
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """H^b, H^a with their indicators, the quotes, and the exact maximisers (for the next guess).

    z^b(q) = (V(q) - V(q + Delta)) / Delta for q < Q, z^a(q) = (V(q) - V(q - Delta)) / Delta for q > -Q.
    """
    d = float(par.Delta)
    pp = p[:, None]
    zb = (V[:, :-1] - V[:, 1:]) / d
    za = (V[:, 1:] - V[:, :-1]) / d
    gb, ga = (None, None) if guess is None else guess
    hb_in, pib_in, xb = hamiltonian_bid(par, t, np.broadcast_to(pp, zb.shape), zb, quotes, gb)
    ha_in, pia_in, xa = hamiltonian_ask(par, t, np.broadcast_to(pp, za.shape), za, quotes, ga)
    hb = np.zeros_like(V)
    ha = np.zeros_like(V)
    hb[:, :-1] = hb_in  # no bid at q = Q
    ha[:, 1:] = ha_in  # no ask at q = -Q
    pib = np.full_like(V, np.nan)
    pia = np.full_like(V, np.nan)
    pib[:, :-1] = pib_in
    pia[:, 1:] = pia_in
    return hb, ha, pib, pia, xb, xa


def solve(
    par: Params,
    n_t: int,
    n_p: int,
    quotes: int | None = 10**5,
    tol: float = 1e-12,
    max_iter: int = 200,
    keep: Sequence[int] | None = None,
) -> Solution:
    """Route 1: the scheme of section 4.2. `keep` lists the time indices to store (default all)."""
    start = time.perf_counter()
    h = par.T / n_t
    t = np.linspace(0.0, par.T, n_t + 1)
    p = np.linspace(par.p_min, par.p_max, n_p + 1)
    q = par.q_grid
    D2 = second_difference(n_p, float(p[1] - p[0]))
    eye = sp.identity(n_p + 1, format="csr")
    kept = sorted(set(range(n_t + 1) if keep is None else keep))
    store = np.empty((len(kept), n_p + 1, len(q)))
    slot = {n: m for m, n in enumerate(kept)}
    V_next = terminal(par, p, q)
    if n_t in slot:
        store[slot[n_t]] = V_next
    penalty = par.gamma * q * q
    iterations: list[int] = []
    at_limit = diverged = 0
    guess: tuple[Array, Array] | None = None
    for n in range(n_t - 1, -1, -1):
        if diverged:  # once V is not finite it stays so; the rest of the run is NaN
            if n in slot:
                store[slot[n]] = np.nan
            continue
        s2 = varsigma(par, t[n], p) ** 2
        lu = splu((eye - (h / 2.0) * sp.diags(s2) @ D2).tocsc())
        base = V_next - h * np.outer(s2, penalty)
        V = V_next
        for k in range(1, max_iter + 1):  # noqa: B007 (k is the count kept after the loop)
            with np.errstate(over="ignore", invalid="ignore"):
                hb, ha, _, _, xb, xa = hamiltonians(par, t[n], p, V, quotes, guess)
            guess = (xb, xa)
            V_new = lu.solve(base + h * (hb + ha))
            change = float(np.max(np.abs(V_new - V)))
            V = V_new
            if not np.isfinite(change):
                diverged += 1  # the fixed point is no contraction here (step too long)
                V = np.full_like(V, np.nan)
                break
            if change < tol:
                break
        else:
            at_limit += 1
        iterations.append(k)
        V_next = V
        if n in slot:
            store[slot[n]] = V
    seconds = time.perf_counter() - start
    return Solution(par, t[kept], p, q, store, iterations[::-1], at_limit, diverged, seconds, quotes)


def solve_latent(
    par: Params,
    n_t: int,
    n_x: int,
    tol: float = 1e-12,
    max_iter: int = 50,
    keep: Sequence[int] | None = None,
) -> Solution:
    """Route 2: log-odds grid, drift term, policy iteration, exact maximisers.

    Under a fixed policy, the implicit step is linear in V over all inventories at once:
    V(q) - h L V(q) + h Lb (V(q) - V(q+D)) + h La (V(q) - V(q-D))
        = V_next(q) - h gamma q^2 varsigma^2 + h D (Lb Gb + La Ga),
    with L = mu d/dx + (1/2) sigma^2 d^2/dx^2 and mu = (1/2) sigma^2 tanh(x/2). The policy is then
    improved by the exact maximisers; the iteration stops when V moves less than `tol`.
    The stored `p` are the logistic images of the x nodes (not uniform in p).
    """
    start = time.perf_counter()
    h = par.T / n_t
    t = np.linspace(0.0, par.T, n_t + 1)
    lo, hi = np.log(par.p_min / (1 - par.p_min)), np.log(par.p_max / (1 - par.p_max))
    x = np.linspace(lo, hi, n_x + 1)
    dx = float(x[1] - x[0])
    p = 1.0 / (1.0 + np.exp(-x))
    q = par.q_grid
    nq, nn = len(q), n_x + 1
    d = float(par.Delta)
    # first and second differences with ghost nodes v_{-1} = v_1, v_{n+1} = v_{n-1}
    d1_up, d1_lo = np.full(n_x, 0.5 / dx), np.full(n_x, -0.5 / dx)
    d1_up[0], d1_lo[-1] = 0.0, 0.0
    D1 = sp.diags([d1_lo, np.zeros(nn), d1_up], [-1, 0, 1], format="csr")
    d2_up, d2_lo = np.ones(n_x), np.ones(n_x)
    d2_up[0], d2_lo[-1] = 2.0, 2.0
    D2 = sp.diags([d2_lo, np.full(nn, -2.0), d2_up], [-1, 0, 1], format="csr") / dx**2
    kept = sorted(set(range(n_t + 1) if keep is None else keep))
    store = np.empty((len(kept), nn, nq))
    slot = {n: m for m, n in enumerate(kept)}
    V_next = terminal(par, p, q)
    if n_t in slot:
        store[slot[n_t]] = V_next
    up = sp.diags(np.ones(nq - 1), 1, shape=(nq, nq))  # picks V(q + Delta)
    down = sp.diags(np.ones(nq - 1), -1, shape=(nq, nq))  # picks V(q - Delta)
    iterations: list[int] = []
    at_limit = 0
    for n in range(n_t - 1, -1, -1):
        sig = sigma_latent(par, t[n], x)
        L = sp.diags(0.5 * sig**2 * np.tanh(x / 2.0)) @ D1 + sp.diags(0.5 * sig**2) @ D2
        block = sp.kron(sp.identity(nq), sp.identity(nn) - h * L, format="csr")
        s2 = varsigma(par, t[n], p) ** 2
        base = V_next - h * par.gamma * np.outer(s2, q * q)
        V = V_next
        for k in range(1, max_iter + 1):  # noqa: B007 (k is the count kept after the loop)
            _, _, pib, pia, _, _ = hamiltonians(par, t[n], p, V, None, None)
            lb = np.where(np.isnan(pib), 0.0, intensity_bid(par, t[n], p[:, None], np.nan_to_num(pib)))
            la = np.where(np.isnan(pia), 0.0, intensity_ask(par, t[n], p[:, None], np.nan_to_num(pia)))
            gain = np.nan_to_num(lb * (p[:, None] - pib)) + np.nan_to_num(la * (pia - p[:, None]))
            # unknowns ordered q-major: index i * nn + j
            Lb, La = lb.T.ravel(), la.T.ravel()
            jump_b = sp.diags(Lb) @ (sp.identity(nq * nn) - sp.kron(up, sp.identity(nn)))
            jump_a = sp.diags(La) @ (sp.identity(nq * nn) - sp.kron(down, sp.identity(nn)))
            system = (block + h * (jump_b + jump_a)).tocsc()
            rhs = (base + h * d * gain).T.ravel()
            V_new = splu(system).solve(rhs).reshape(nq, nn).T
            change = float(np.max(np.abs(V_new - V)))
            V = V_new
            if change < tol:
                break
        else:
            at_limit += 1
        iterations.append(k)
        V_next = V
        if n in slot:
            store[slot[n]] = V
    seconds = time.perf_counter() - start
    return Solution(par, t[kept], p, q, store, iterations[::-1], at_limit, 0, seconds, None)


# --- quotes from a solution -------------------------------------------------------------------------


def values_at(sol: Solution, t: float, p: Array) -> Array:
    """V(t, p, q) for every q (shape (len(p), len(q))): linear in p, and in t between kept times."""
    p = np.atleast_1d(np.asarray(p, dtype=np.float64))
    hi = int(np.searchsorted(sol.t, t, side="left"))
    if hi == len(sol.t) or (sol.t[hi] != t and hi == 0):
        raise ValueError(f"t = {t} is outside the kept times")
    if sol.t[hi] == t:
        slots = [(hi, 1.0)]
    else:
        w = (t - sol.t[hi - 1]) / (sol.t[hi] - sol.t[hi - 1])
        slots = [(hi - 1, 1.0 - w), (hi, w)]
    out = np.zeros((len(p), len(sol.q)))
    for m, weight in slots:
        for i in range(len(sol.q)):
            out[:, i] += weight * np.interp(p, sol.p, sol.V[m][:, i])
    return out


def _in_q(sol: Solution, V: Array, q: float) -> Array:
    """V(., q) by linear interpolation between inventory levels (section 4.2: trilinear in (t, p, q))."""
    x = (q + sol.params.Q) / sol.params.Delta
    i = min(int(np.floor(x)), len(sol.q) - 2)
    w = x - i
    return (1.0 - w) * V[:, i] + w * V[:, i + 1]


def quotes_at(
    sol: Solution, t: float, p: Array, exact: bool = False, q: Sequence[float] | None = None
) -> tuple[Array, Array]:
    """Optimal bid and ask at (t, p, q), shape (len(p), len(q)); NaN where a side is not quoted.

    As in section 4.2: V interpolated in (t, p, q), then the solver's own maximisation (its quote
    grid), or the exact maximiser if `exact`. q defaults to the inventory grid; a bid needs
    q + Delta <= Q and an ask q - Delta >= -Q.
    """
    par = sol.params
    p = np.atleast_1d(np.asarray(p, dtype=np.float64))
    V = values_at(sol, t, p)
    grid = None if exact else sol.quotes
    levels = list(sol.q) if q is None else list(q)
    bid = np.full((len(p), len(levels)), np.nan)
    ask = np.full((len(p), len(levels)), np.nan)
    for c, level in enumerate(levels):
        here = _in_q(sol, V, level)
        if level + par.Delta <= par.Q + 1e-9:
            zb = (here - _in_q(sol, V, level + par.Delta)) / par.Delta
            bid[:, c] = hamiltonian_bid(par, t, p, zb, grid)[1]
        if level - par.Delta >= -par.Q - 1e-9:
            za = (here - _in_q(sol, V, level - par.Delta)) / par.Delta
            ask[:, c] = hamiltonian_ask(par, t, p, za, grid)[1]
    return bid, ask


def spread_and_skew(
    sol: Solution, t: float, p: Array, exact: bool = False, q: Sequence[float] | None = None
) -> tuple[Array, Array]:
    """Spread pi^a - pi^b and skew (pi^a + pi^b)/2 - p, shape (len(p), len(q)); NaN at q = +-Q."""
    p = np.atleast_1d(np.asarray(p, dtype=np.float64))
    pib, pia = quotes_at(sol, t, p, exact, q)
    return pia - pib, 0.5 * (pia + pib) - p[:, None]


def keep_for(n_t: int, times: Sequence[float]) -> list[int]:
    """Time indices to keep so that every t in `times` can be interpolated."""
    out: set[int] = set()
    for t in times:
        out |= {int(np.floor(t * n_t + 1e-9)), int(np.ceil(t * n_t - 1e-9))}
    return sorted(out)
