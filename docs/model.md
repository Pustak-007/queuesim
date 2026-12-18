# The model of Feil and Nendel (arXiv:2607.17991v1, 20 July 2026)

D. Feil and M. Nendel, *Optimal market making in prediction markets*. This note restates the parts that
queuesim needs, with equation numbers of the paper, and lists what can be reproduced and what the paper
leaves open. It was written before any code of this repository solved anything.

## 1. Market

- One binary contract, traded on `[0, T]`, pays `Y in {0, 1}` right after `T`. A bid on the YES contract is
  an ask on the NO contract, so the problem is quoting one contract with short sales allowed.
- Latent belief `L` (eq. 1): `dL = mu(t, L) dt + sigma(t, L) dW`. Price `p = f(L)` with `f` the logistic
  function (Example 2.1, section 4.1), so `L` is the log-odds of `p`.
- The drift is chosen so that `p` is a martingale (eq. 3): `mu = -a g`, `a = sigma^2 / 2`, `g = f''/f'`.
  For the logistic `f`, `g(x) = 1 - 2 f(x) = -tanh(x/2)`, hence
  `dL = (1/2) tanh(L/2) sigma^2 dt + sigma dW` and `dp = p (1 - p) sigma(t, logit p) dW` (eq. 4).
- Settlement: `P(Y = 1 | F_T) = p_T`.
- Volatility used in section 4.1:
  `sigma(t, x) = sigma0 + sigma1 (t/T)^eta + sigma2 / (1 + x^2)`.

## 2. Market maker

- Quotes `pi^b, pi^a in [0, 1]`, fixed trade size `Delta`. Cash `dX = Delta pi^a dN^a - Delta pi^b dN^b`,
  inventory `dq = Delta dN^b - Delta dN^a`, inventory on the grid `{-Q, ..., Q}` in steps of `Delta`.
- Fills are Poisson with intensity `Lambda^b(t, p, pi^b) 1{q < Q}` and `Lambda^a(t, p, pi^a) 1{q > -Q}`
  (section 2.1.3). No queue, no latency, no fee, no tick: a quote is filled at its own price with this
  intensity, whatever else is in the book. **This is what queuesim replaces.**
- Intensities of section 4.1 (checked on the rendered page 20: the activity term has a square root):
  - `Lambda^o(t, p, pi) = A(t, p) B^o(t, p, pi)`,
  - `A(t, p) = (A0 + A1 (e^{xi t/T} - 1) / (e^xi - 1)) sqrt(p (1 - p))`,
  - `B^b = (2 pi / (pi + p))^nu exp(-k(t) (p - pi))`, `B^a = (2 (1 - pi) / (2 - pi - p))^nu exp(-k(t) (pi - p))`,
  - `k(t) = k0 + (k1 - k0) (e^{kappa t/T} - 1) / (e^kappa - 1)`.
- Conditions on the intensities (Assumption 3.1, A3): bounded, `C^2` in `pi`, `d Lambda^b / d pi > 0`,
  `d Lambda^a / d pi < 0`, and the curvature condition `Lambda Lambda'' / (Lambda')^2 < 2`. The curvature condition
  is checked numerically for the parameters of Table 1 (`tests/test_hjb.py`), since the factor
  `(2 pi / (pi + p))^nu` is not of the plain exponential form for which it is classical.

## 3. Control problem

Maximise (section 2.2)

    E[ X_T + q_T Y + Phi(p_T, q_T) - gamma int_0^T q_s^2 varsigma(s, p_s)^2 ds ],

with `varsigma(t, p) = p (1 - p) sigma(t, logit p)` and the terminal penalty (SV)
`Phi(p, q) = -gamma_T q^2 p (1 - p)`. Since `q_T` is `F_T`-measurable, `q_T Y` may be replaced by `q_T p_T`.

## 4. HJB and its reduction

With `Upsilon(t, p, q, x) = x + q p + V(t, p, q)` (eq. 7), the reduced equation (HJB) is

    0 = -V_t - (1/2) varsigma^2 V_pp + gamma q^2 varsigma^2
        - 1{q < Q}  H^b(t, p; (V(t,p,q) - V(t,p,q+Delta)) / Delta)
        - 1{q > -Q} H^a(t, p; (V(t,p,q) - V(t,p,q-Delta)) / Delta),

    V(T, p, q) = Phi(p, q)                                          (TC)

with `H^o(t, p; z) = Delta sup_{pi in [0,1]} Lambda^o(t, p, pi) (G^o(p, pi) - z)`, `G^b = p - pi`,
`G^a = pi - p`.

- **Optimal quotes** (Theorem 3.3, Proposition 3.2): `pi^{b,*}` maximises `Lambda^b (p - pi - z^b)` with
  `z^b = (V(q) - V(q + Delta)) / Delta`; `pi^{a,*}` maximises `Lambda^a (pi - p - z^a)` with
  `z^a = (V(q) - V(q - Delta)) / Delta`. The maximiser is unique; it is the root of
  `u^b(pi) = p - pi - Lambda^b / d_pi Lambda^b = z` when that root is in `(0, 1)`, otherwise 0 or 1.
  At `q = Q` no bid is quoted, at `q = -Q` no ask (footnote 3).
- `H^o` is decreasing in `z` and `-dH^o/dz = Delta Lambda^o(pi^*)` (Prop. 3.2 iii, iv): a check for the solver.
- Existence and uniqueness of a classical solution (Theorem 3.5) go through the latent variable
  `x = logit p`, where the operator is uniformly parabolic; the fixed-point map of Appendix D is a
  contraction, which also gives an iterative scheme.

## 5. Numerical scheme of section 4.2 (what 012 implements)

- `T = 1`; uniform grids in `t` and in `p` on `[1e-3, 1 - 1e-3]`; `q` on its grid.
- Backward in time, implicit Euler; second-order central difference for `V_pp`; **homogeneous Neumann
  boundary conditions** at `p_min` and `p_max`.
- Per time step: `A_n V_n(q) = V_{n+1}(q) - h (gamma q^2 varsigma_n^2 - H^b_n(q) - H^a_n(q))`,
  `A_n = I - (h/2) diag(varsigma_n^2) D2`. The nonlinear coupling across `q` is solved by fixed-point
  iteration started at `V_{n+1}`, with `A_n` factorised once per step (LU), until the sup-norm change is
  below a tolerance or an iteration limit.
- The suprema in `H` are taken by **maximising over a fine uniform grid of quotes**.
- Quotes off the grid: trilinear interpolation of `V` in `(t, p, q)`, then the same maximisation.

## 6. Parameters (Table 1)

| group | parameter | value |
|---|---|---|
| volatility | sigma0, sigma1, sigma2, eta | 0.6, 0.3, 0.1, 3 |
| activity | A0, A1, xi | 100, 150, 2 |
| intensity shape | nu, k0, k1, kappa | 1, 35, 50, 1.5 |
| risk | gamma, gamma_T | 4e-3, 1e-3 |
| inventory | Q, Delta | 100, 10 |

Section 4.3.2 also uses `gamma in {1e-3, 1e-2}` and `gamma_T in {2e-4, 2e-3}`.

## 7. What can be reproduced, and how exactly

| item | content | exact values printed | reproducible to |
|---|---|---|---|
| Fig. 1 | spread at `q = 0` against `t`, `p in {0.10, 0.15, 0.20, 0.25, 0.30, 0.50}` | axis 0.0400 to 0.0575 only | shape and range read off the figure |
| Fig. 2 | skew at `t = 0` against `p`, `q in {-50, -25, 0, 25, 50}` | axis -0.015 to 0.015 | sign pattern: positive below 1/2 at `q = 0`, curves meet near 0 and 1 |
| Fig. 3 | skew at `p = 1/2` over `(t, q)` | colour scale to +-0.03 | zero at `q = 0`, decreasing in `q` |
| Fig. 4 | as Fig. 3 for four `(gamma, gamma_T)` | colour scale to +-0.05 | the qualitative statements of 4.3.2 |
| Table 2 | Monte Carlo, 10,000 paths, `p0 = 1/2` | see below | the five numbers per row, with Monte Carlo intervals |
| Fig. 5 | densities of PnL and `q_T` | none | shape |

Table 2 of the paper (the only printed numbers):

| strategy | mean PnL | std PnL | mean abs q_T | VaR 5% | ES 5% |
|---|---|---|---|---|---|
| baseline (myopic) | 12.47 | 28.11 | 49.37 | 32.41 | 40.50 |
| optimal | 12.39 | 10.34 | 15.23 | 4.20 | 9.68 |

With 10,000 paths and a standard deviation of 28.11, the standard error of the baseline mean is about 0.28,
so the two means (12.47 and 12.39) are not distinguishable from each other; a reproduction can match the
means to about +-0.6 (two standard errors), not to the printed digits.

## 8. What the paper leaves open (each choice made in 012 is written down there, with the reason)

1. Grid sizes `N_t`, `N_p`, the quote grid, the fixed-point tolerance and iteration limit: not given.
2. Monte Carlo time step and random seed: not given. Fills per step are Poisson counts; a count above 1
   means several fills of size `Delta` in one step (inventory limit checked how often?).
3. The myopic benchmark: "maximises instantaneous expected mark-to-market profit and ignores inventory
   risk", i.e. `argmax Lambda^b (p - pi)` and `argmax Lambda^a (pi - p)`, which are the optimal quotes at
   `z = 0`. It is simulated without the inventory limit (footnote 4).
4. PnL is `X_T + q_T Y` with `Y ~ Bernoulli(p_T)`; VaR and ES are of the loss at 5%, sign convention not
   stated (VaR 32.41 with mean 12.47 suggests VaR = minus the 5% quantile of PnL).
5. Euler–Maruyama in `p` (stated) with projection onto `[1e-3, 1 - 1e-3]`, not in `L`.
6. Whether quotes are restricted to a tick grid: no (continuous in `[0, 1]`).

## 9. What queuesim adds, and what the engine therefore must support

The paper's fills ignore the book. The SPECS question is whether the optimal policy keeps its advantage
when fills come from a book with queues, latency and fees. So the engine has to take quotes from a
policy that sees `(t, p, q)`, and return fills that depend on:

- price-time priority at the quoted price, with the quote placed at the **venue tick** (0.01 or 0.001),
- the position in the queue, under three assumptions about cancellations ahead (pessimistic, pro rata,
  optimistic), because level-2 data do not say who cancelled,
- latency of market data, of new orders and of cancels: a quote reacts to a price that is already old,
- taker and maker fees of the venue (`fee = r p (1 - p)` per share, rounded up to 0.00001 dollar per fill;
  a rebate rate exists in the venue's metadata), so that crossing the spread to unwind has a cost,
- settlement at 0 or 1 at `T`.

The same engine serves two inputs: a synthetic book driven by the paper's own model (to separate what the
book changes from what the model assumes), and recorded level-2 books of the development period.

## 10. Choices made for the reproduction

The open points of section 8 were settled in `docs/reproduction-rule.md` before any number was computed
(grids by a convergence study, VaR as minus the 500th smallest of 10,000 PnLs, seed 20261218, Monte Carlo
step equal to the solver's step, myopic quotes at `z = 0` without the bound as footnote 4 says); later
changes are listed there under "Changes" with their reasons.
