"""The model of Feil and Nendel (arXiv:2607.17991, section 4.1): volatility, intensities, maximisers.

Everything here is a plain function of numpy arrays so that the solver, the Monte Carlo and the tests
share one definition of the model. The bid and the ask are written out separately on purpose: the
problem is its own mirror under p -> 1 - p with bid <-> ask, and a test of that symmetry can only fail
if the two sides do not share code.

The maximiser of pi -> Lambda(pi) (G(pi) - z) is found as the root of u(pi) = z (Prop. 3.2 i). Since
Lambda = A(t, p) B(t, p, pi), the root depends on k(t), nu, p and z only; with l = log B,
u^b = p - pi - 1 / l^b' (decreasing in pi) and u^a = pi - p + 1 / l^a' (increasing), because l'' < 0
on both sides for nu > 0.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
ArrayLike = Array | float


@dataclass(frozen=True)
class Params:
    """Table 1 of the paper; T = 1 and the truncated price interval of section 4.2."""

    sigma0: float = 0.6
    sigma1: float = 0.3
    sigma2: float = 0.1
    eta: float = 3.0
    A0: float = 100.0
    A1: float = 150.0
    xi: float = 2.0
    nu: float = 1.0
    k0: float = 35.0
    k1: float = 50.0
    kappa: float = 1.5
    gamma: float = 4e-3
    gamma_T: float = 1e-3
    Q: int = 100
    Delta: int = 10
    T: float = 1.0
    p_min: float = 1e-3
    p_max: float = 1.0 - 1e-3

    def with_(self, **changes: float | int) -> Params:
        return replace(self, **changes)  # type: ignore[arg-type]

    @property
    def q_grid(self) -> Array:
        """Inventory levels -Q, ..., Q in steps of Delta."""
        n = self.Q // self.Delta
        return np.arange(-n, n + 1, dtype=np.float64) * self.Delta


def logit(p: ArrayLike) -> Array:
    p = np.asarray(p, dtype=np.float64)
    return np.log(p) - np.log1p(-p)


def sigma_latent(par: Params, t: ArrayLike, x: ArrayLike) -> Array:
    """sigma(t, x) = sigma0 + sigma1 (t/T)^eta + sigma2 / (1 + x^2), volatility of the log-odds."""
    t, x = np.asarray(t, dtype=np.float64), np.asarray(x, dtype=np.float64)
    return par.sigma0 + par.sigma1 * (t / par.T) ** par.eta + par.sigma2 / (1.0 + x * x)


def varsigma(par: Params, t: ArrayLike, p: ArrayLike) -> Array:
    """Volatility of the price, p (1 - p) sigma(t, logit p) (eq. 4)."""
    p = np.asarray(p, dtype=np.float64)
    return p * (1.0 - p) * sigma_latent(par, t, logit(p))


def k_of_t(par: Params, t: ArrayLike) -> Array:
    """Spread sensitivity k(t), from k0 to k1."""
    t = np.asarray(t, dtype=np.float64)
    return par.k0 + (par.k1 - par.k0) * np.expm1(par.kappa * t / par.T) / np.expm1(par.kappa)


def activity(par: Params, t: ArrayLike, p: ArrayLike) -> Array:
    """A(t, p) = (A0 + A1 (e^{xi t/T} - 1)/(e^xi - 1)) sqrt(p (1 - p)) (square root: rendered page 20)."""
    t, p = np.asarray(t, dtype=np.float64), np.asarray(p, dtype=np.float64)
    level = par.A0 + par.A1 * np.expm1(par.xi * t / par.T) / np.expm1(par.xi)
    return level * np.sqrt(p * (1.0 - p))


def shape_bid(par: Params, t: ArrayLike, p: ArrayLike, pi: ArrayLike) -> Array:
    """B^b = (2 pi / (pi + p))^nu exp(-k(t) (p - pi))."""
    p, pi = np.asarray(p, dtype=np.float64), np.asarray(pi, dtype=np.float64)
    return (2.0 * pi / (pi + p)) ** par.nu * np.exp(-k_of_t(par, t) * (p - pi))


def shape_ask(par: Params, t: ArrayLike, p: ArrayLike, pi: ArrayLike) -> Array:
    """B^a = (2 (1 - pi) / (2 - pi - p))^nu exp(-k(t) (pi - p))."""
    p, pi = np.asarray(p, dtype=np.float64), np.asarray(pi, dtype=np.float64)
    return (2.0 * (1.0 - pi) / (2.0 - pi - p)) ** par.nu * np.exp(-k_of_t(par, t) * (pi - p))


def intensity_bid(par: Params, t: ArrayLike, p: ArrayLike, pi: ArrayLike) -> Array:
    return activity(par, t, p) * shape_bid(par, t, p, pi)


def intensity_ask(par: Params, t: ArrayLike, p: ArrayLike, pi: ArrayLike) -> Array:
    return activity(par, t, p) * shape_ask(par, t, p, pi)


# --- the maximisers (Prop. 3.2) ---------------------------------------------------------------------


def _dlog_bid(par: Params, k: Array, p: Array, pi: Array) -> tuple[Array, Array]:
    """First and second derivative in pi of log B^b."""
    d1 = par.nu / pi - par.nu / (pi + p) + k
    d2 = -par.nu / pi**2 + par.nu / (pi + p) ** 2
    return d1, d2


def _dlog_ask(par: Params, k: Array, p: Array, pi: Array) -> tuple[Array, Array]:
    """First and second derivative in pi of log B^a."""
    d1 = -par.nu / (1.0 - pi) + par.nu / (2.0 - pi - p) - k
    d2 = -par.nu / (1.0 - pi) ** 2 + par.nu / (2.0 - pi - p) ** 2
    return d1, d2


def u_bid(par: Params, t: ArrayLike, p: ArrayLike, pi: ArrayLike) -> Array:
    """u^b(pi) = p - pi - Lambda^b / dLambda^b."""
    p, pi = np.asarray(p, dtype=np.float64), np.asarray(pi, dtype=np.float64)
    d1, _ = _dlog_bid(par, k_of_t(par, t), p, pi)
    return p - pi - 1.0 / d1


def u_ask(par: Params, t: ArrayLike, p: ArrayLike, pi: ArrayLike) -> Array:
    """u^a(pi) = pi - p + Lambda^a / dLambda^a."""
    p, pi = np.asarray(p, dtype=np.float64), np.asarray(pi, dtype=np.float64)
    d1, _ = _dlog_ask(par, k_of_t(par, t), p, pi)
    return pi - p + 1.0 / d1


def _cubic(par: Params, k: Array, p: Array, c: Array) -> Callable[[Array], tuple[Array, Array]]:
    """P(x) = (c - x)(nu p + k x (x + p)) - x (x + p) and P'(x), with c = p - z.

    For the bid, u^b(x) - z = P(x) / (nu p + k x (x + p)) with a positive denominator, so P has the
    sign of u^b - z and the same single root in (0, 1), without the pole of u^b at x = 0. The ask in
    w = 1 - pi with r = 1 - p satisfies the same equation (it is the bid's mirror image).
    """
    a3 = -k
    a2 = c * k - k * p - 1.0
    a1 = c * k * p - par.nu * p - p
    a0 = c * par.nu * p

    def f(x: Array) -> tuple[Array, Array]:
        return ((a3 * x + a2) * x + a1) * x + a0, (3.0 * a3 * x + 2.0 * a2) * x + a1

    return f


def _root(
    fn: Callable[[Array], tuple[Array, Array]], lo: Array, hi: Array, guess: Array, iterations: int = 100
) -> Array:
    """Root of a function that falls through zero once on (lo, hi), by Newton kept inside a bracket.

    A Newton step that leaves the bracket is replaced by bisection, so the method cannot diverge;
    it stops when every bracket is below 1e-15 wide or no step moves more than 1e-14.
    """
    x = np.clip(guess, lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))
    for _ in range(iterations):
        value, slope = fn(x)
        right = value > 0  # the root lies to the right of x
        lo = np.where(right, x, lo)
        hi = np.where(right, hi, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = x - value / slope
        inside = (step >= lo) & (step <= hi)  # inclusive: a root found exactly is kept
        new = np.where(inside, step, 0.5 * (lo + hi))
        moved = np.max(np.abs(new - x), initial=0.0)
        x = new
        if moved < 1e-14 or np.max(hi - lo, initial=0.0) < 1e-15:
            break
    return x


def best_bid(par: Params, t: float, p: ArrayLike, z: ArrayLike, guess: Array | None = None) -> Array:
    """The maximiser pi^{b,*}(t, p; z) of Lambda^b (p - pi - z) over [0, 1]."""
    p, z = np.broadcast_arrays(np.asarray(p, dtype=np.float64), np.asarray(z, dtype=np.float64))
    k = np.asarray(k_of_t(par, t), dtype=np.float64)
    at_zero = z >= p  # u^b(0+) = p: the bid is not worth placing
    d1_one, _ = _dlog_bid(par, k, p, np.ones_like(p))
    at_one = z <= p - 1.0 - 1.0 / d1_one  # u^b(1-)
    inner = ~(at_zero | at_one)
    out = np.where(at_zero, 0.0, 1.0)
    if inner.any():
        pp, zi = p[inner], z[inner]

        f = _cubic(par, k, pp, pp - zi)
        g = pp - 1.0 / k - zi if guess is None else np.broadcast_to(guess, p.shape)[inner]
        out[inner] = _root(f, np.zeros_like(pp), np.ones_like(pp), g)
    return out


def best_ask(par: Params, t: float, p: ArrayLike, z: ArrayLike, guess: Array | None = None) -> Array:
    """The maximiser pi^{a,*}(t, p; z) of Lambda^a (pi - p - z) over [0, 1]."""
    p, z = np.broadcast_arrays(np.asarray(p, dtype=np.float64), np.asarray(z, dtype=np.float64))
    k = np.asarray(k_of_t(par, t), dtype=np.float64)
    at_one = z >= 1.0 - p  # u^a(1-) = 1 - p
    d1_zero, _ = _dlog_ask(par, k, p, np.zeros_like(p))
    at_zero = z <= -p + 1.0 / d1_zero  # u^a(0+)
    inner = ~(at_zero | at_one)
    out = np.where(at_one, 1.0, 0.0)
    if inner.any():
        pp, zi = p[inner], z[inner]

        r = 1.0 - pp  # in w = 1 - pi the ask's equation u^a = z is a cubic of the same form
        f = _cubic(par, k, r, r - zi)
        g = pp + 1.0 / k + zi if guess is None else np.broadcast_to(guess, p.shape)[inner]
        out[inner] = 1.0 - _root(f, np.zeros_like(pp), np.ones_like(pp), 1.0 - g)
    return out


def on_grid(exact: Array, value: object, quotes: int | None) -> Array:
    """The maximum over the quote grid {0, 1/M, ..., 1}, given the exact maximiser.

    pi -> Lambda (G - z) rises up to the exact maximiser and falls after it, so the grid maximum is at
    one of the two grid points around it. `value(pi)` returns Lambda (G - z). quotes=None: exact.
    """
    if quotes is None:
        return exact
    lo = np.floor(exact * quotes) / quotes
    hi = np.minimum(lo + 1.0 / quotes, 1.0)
    return np.where(value(hi) > value(lo), hi, lo)  # type: ignore[operator]


def hamiltonian_bid(
    par: Params, t: float, p: Array, z: Array, quotes: int | None, guess: Array | None = None
) -> tuple[Array, Array, Array]:
    """H^b(t, p; z) = Delta max_pi Lambda^b (p - pi - z), the quote that attains it, the exact maximiser."""
    exact = best_bid(par, t, p, z, guess)
    a = activity(par, t, p)

    def value(pi: Array) -> Array:
        return a * shape_bid(par, t, p, pi) * (p - pi - z)

    pi = on_grid(exact, value, quotes)
    return par.Delta * value(pi), pi, exact


def hamiltonian_ask(
    par: Params, t: float, p: Array, z: Array, quotes: int | None, guess: Array | None = None
) -> tuple[Array, Array, Array]:
    """H^a(t, p; z) = Delta max_pi Lambda^a (pi - p - z), the quote that attains it, the exact maximiser."""
    exact = best_ask(par, t, p, z, guess)
    a = activity(par, t, p)

    def value(pi: Array) -> Array:
        return a * shape_ask(par, t, p, pi) * (pi - p - z)

    pi = on_grid(exact, value, quotes)
    return par.Delta * value(pi), pi, exact
