# Rule for reproducing Feil and Nendel in their own model

Written and committed on 2026-12-18, before any code of this repository solved the HJB equation or
simulated a path. Nothing below may change after the first number exists, except under "Changes" at the
end, with the date and the reason. The paper's model and scheme are restated in `docs/model.md`; numbers
of equations and sections refer to arXiv:2607.17991v1.

## 1. What is reproduced

1. Figures 1 to 4 (section 4.3) of the optimal quotes under Table 1, and Figure 4's four pairs
   `(gamma, gamma_T)` in `{1e-3, 1e-2} x {2e-4, 2e-3}`.
2. Table 2 (section 4.4): mean PnL, std PnL, mean `|q_T|`, VaR 5%, ES 5% of the myopic baseline and of the
   optimal policy, 10,000 paths, `p0 = 1/2`. Figure 5 (densities) is drawn and judged by its shape only.
3. A third policy that the paper does not have: Avellaneda and Stoikov (2008), adapted to `[0, 1]` as in
   section 6, simulated on the same paths.

No captured market data are used in this part.

## 2. Solver (route 1: the paper's scheme)

As in section 4.2 and `docs/model.md` section 5: `T = 1`, uniform `t` grid with `N_t` steps, uniform `p`
grid with `N_p` intervals on `[1e-3, 1 - 1e-3]`, `q` in `{-Q, ..., Q}` in steps of `Delta`; implicit Euler
backward in time; second-order central difference for `V_pp` with homogeneous Neumann conditions by
mirrored ghost nodes (`V_{-1} = V_1`, `V_{N+1} = V_{N-1}`); per step, the fixed-point iteration over all `q`
at once, started at `V_{n+1}`, one LU factorisation of `A_n` per step; stop when the sup-norm change is
below `1e-12` or after 200 iterations (every step that reaches the limit is counted and reported).

Suprema in `H`: maximum over the uniform quote grid `{0, 1/M, ..., 1}`. Because `pi -> Lambda (G - z)` has
one maximum and no other local one (`d/dpi = Lambda' (u - z)` with `u` strictly monotone, Prop. 3.2), the
grid maximum is attained at one of the two grid points around the exact maximiser; the code evaluates
those two only. A test compares this with the brute-force maximum over the whole grid.

Quotes off the grid (figures, Monte Carlo): linear interpolation of `V` in `p` (and in `t` where needed;
`q` is on its grid for the bounded policies), then the same maximisation.

## 3. Grid choice: by convergence, never by the paper's numbers

Quantities of interest (QoI):
- quotes: spread at `q = 0` for `p in {0.10, 0.15, 0.20, 0.25, 0.30, 0.50}`, `t in {0, 0.25, 0.5, 0.75, 0.9, 1}`;
  skew at `t = 0` for `p in {0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, ..., 0.98}` (mirror points) and
  `q in {-50, -25, 0, 25, 50}`; skew at `p = 1/2` for `t in {0, 0.25, 0.5, 0.75, 0.9, 1}` and `|q| <= 90`;
- value: `V(0, 1/2, 0)`.

Sequence: level `k = 0..4`, `N_t = 125 * 2^k`, `N_p = 50 * 2^k`, quote grid `M = 10^5` fixed during this
study. The chosen level is the coarsest `k` whose QoI differ from level `k + 1` by at most `1e-4` for every
quote QoI and at most `1e-3` for `V(0, 1/2, 0)`; the runs then use level `k + 1`. If no pair passes, level 4
is used and the remaining difference is reported as the error estimate.

Then, at the chosen `(N_t, N_p)`: `M in {10^2, 10^3, 10^4, 10^5, 10^6}`; the chosen `M` is the smallest whose
QoI differ from `M = 10^6` by at most `2e-5`.

Orders of convergence: from three successive levels, in `h` (with `N_p` at level 4) and in the `p` step
(with `N_t` at level 4), `log2(|Q_k - Q_{k+1}| / |Q_{k+1} - Q_{k+2}|)` for `V(0, 1/2, 0)` and for the largest
quote difference. Expected about 1 in `h` and 2 in the `p` step. Reported as measured; a value more than
0.3 away from the expectation is looked into and the reason reported, without changing the chosen grid.

## 4. Checks that must pass before any figure or table is reported (tests in `tests/`)

1. Curvature condition (A3 iv) for Table 1: `Lambda Lambda'' / (Lambda')^2 < 2` on a grid of
   `t in [0, 1]`, `p in [1e-3, 1 - 1e-3]`, `pi in (0, 1)` for both sides; also `d Lambda^b/dpi > 0`,
   `d Lambda^a/dpi < 0`.
2. Maximiser: the exact root of `u(pi) = z` (Prop. 3.2 i) against the brute-force maximum over a grid of
   `10^6` quotes, for random `(t, p, z)` including `z` beyond `u(0+)` and `u(1-)`: equal to within the grid
   spacing; `-dH/dz = Delta Lambda(pi*)` (Prop. 3.2 iv) by central differences to relative `1e-6`.
3. Symmetry: with bid and ask exchanged the problem is its own mirror (`B^a(t, p, pi) = B^b(t, 1-p, 1-pi)`),
   so `V(t, p, q) = V(t, 1-p, -q)` and `Skew(t, p, q) = -Skew(t, 1-p, -q)`, `Skew(t, 1/2, 0) = 0`. The bid and
   ask code are written separately, so the test can fail. Tolerance `1e-12` on `V` (same grid), `1e-9` on quotes.
4. Limit `sigma = 0` (`sigma0 = sigma1 = sigma2 = 0`): `p` stays where it starts, the equation becomes an ODE
   system in `t` over `q` for each `p`; compared with `scipy.integrate.solve_ivp` (Radau, `rtol 1e-10`) with
   the exact maximiser. Differences must fall at order 1 in `h`.
5. Limit `gamma = gamma_T = 0` and `Q` large (`Q = 300 Delta`, so the bound is out of reach): `V(t, p, 0)` is
   the expected spread income `W(t, p) = E int_t^T (H^b + H^a)(s, p_s; 0) ds`, computed separately by Monte
   Carlo in the latent variable (`L = logit p`, exact drift `(1/2) tanh(L/2) sigma^2`, fine steps), at
   `t = 0` and `p in {0.1, 0.3, 0.5}`; agreement within 3 Monte Carlo standard errors plus `1e-3`.
6. Small inventory `Q = Delta` (three states) and `sigma = 0`: as check 4 with `q in {-Delta, 0, Delta}`.
7. Route 2 (section 5) and route 1 agree on the QoI to `1e-4` (quotes) and `1e-3` (`V`) at the chosen grid,
   and their difference shrinks with refinement.
8. Monte Carlo against the value: under the optimal policy, the sample mean of the objective
   `X_T + q_T p_T - gamma_T q_T^2 p_T (1 - p_T) - gamma sum_n q_n^2 varsigma_n^2 h` must be within
   3 standard errors plus `0.05` of `V(0, 1/2, 0)`; the myopic and AS policies (same objective) must not
   exceed `V(0, 1/2, 0)` by more than 3 standard errors.

A check that fails is not loosened: the reason is found and reported. Every planted error of
`bench/mutations.py` for this code is listed with whether the tests notice it.

## 5. Route 2 (independent check of the solver)

In the latent variable `x = logit p` on a uniform grid of `[logit 1e-3, logit(1 - 1e-3)]`:
`-v_t - mu v_x - (1/2) sigma^2 v_xx + gamma q^2 varsigma^2 - 1{q<Q} H^b - 1{q>-Q} H^a = 0`,
`mu = (1/2) sigma^2 tanh(x/2)` (eq. 3 for the logistic map), central differences, homogeneous Neumann
conditions (they are the same conditions as in `p`, since `v_x = f'(x) V_p`), implicit Euler, the
nonlinear step solved by policy iteration (Howard) on the coupled linear system over all `q` with a sparse
LU, and the exact maximiser (root of `u(pi) = z`, no quote grid).

## 6. Monte Carlo (Table 2)

- 10,000 paths; time step equal to the solver's `h` (quotes at `t_n` from `V_n`); `p0 = 1/2`.
- Prices: `p_{n+1} = min(max(p_n + varsigma(t_n, p_n) sqrt(h) eps_n, 1e-3), 1 - 1e-3)`, `eps_n` standard normal.
- Fills: `N^b ~ Poisson(Lambda^b(t_n, p_n, pi^b) h)`, `N^a ~ Poisson(Lambda^a(t_n, p_n, pi^a) h)`, independent;
  each fill is `Delta` shares at the quoted price. Bounded policies (optimal, AS) quote no bid at `q = Q` and
  no ask at `q = -Q`, and fills beyond the bound in one step are cut (how often is reported).
  `X += Delta (pi^a N^a - pi^b N^b)`, `q += Delta (N^b - N^a)`.
- Outcome `Y ~ Bernoulli(p_{N_t})`, `PnL = X_T + q_T Y`.
- Policies: optimal (route 1, chosen grid); myopic = the maximisers at `z = 0`, no inventory bound
  (footnote 4); AS (section 7).
- Common random numbers: the same price paths and the same uniform for `Y` for all policies; fills from a
  stream of their own per policy. Seed: `numpy.random.SeedSequence(20261218)`, children in the order
  prices, outcome, myopic fills, optimal fills, AS fills, bootstrap.
- Statistics: mean, std (`ddof = 1`), mean `|q_T|`; loss = `-PnL`; with the PnL sorted ascending and
  `k = ceil(0.05 N) = 500`: `VaR5 = -PnL_(k)` (the k-th smallest) and `ES5 = -(mean of the k smallest)`.
  Standard errors: `std / sqrt(N)` for the mean, 2,000 bootstrap resamples for the others; 95% intervals.
- **An entry counts as reproduced** if `|ours - theirs| <= 2 sqrt(2) SE_ours` (both numbers are estimates
  from 10,000 paths, so their difference has about `sqrt(2)` times our standard error). The stricter test
  "their number inside our 95% interval" is reported beside it. The count of reproduced entries out of 10
  is the result; the claim of the paper ("nearly the same mean, much lower risk") is judged on paired
  differences with intervals.
- Declared variants, each reported beside the primary run and counted: (a) quotes by the exact maximiser
  instead of the quote grid; (b) Monte Carlo step `h/2` with `V` interpolated linearly in `t`. The primary
  result is the run above. Any further run of Table 2 is reported and counted as a variant too.

If the numbers do not match: they are reported as they are. The reason may be looked for (time step,
conventions, the paper's unstated choices in `docs/model.md` section 8), but nothing is tuned to match;
every extra run is a counted variant and the primary result stays the one defined here.

## 7. Avellaneda and Stoikov in this model

Avellaneda and Stoikov (2008), asymptotic quotes with the reservation price
`r = p - q gamma_AS varsigma(t, p)^2 (T - t)` and half-spread
`delta = (1/2) gamma_AS varsigma(t, p)^2 (T - t) + (1/(gamma_AS Delta)) ln(1 + gamma_AS Delta / k(t))`
(the size-`Delta` form of Gueant, Lehalle and Fernandez-Tapia 2013), bid `r - delta`, ask `r + delta`,
both cut to `[0, 1]`, no bid at `q = Q` and no ask at `q = -Q`. Adaptation: the mid-price variance rate is the
variance rate `varsigma^2` of `p`, the decay `k` is the paper's `k(t)`, and `gamma_AS = 2 gamma`, the
exponential-utility coefficient whose mean-variance approximation gives the running penalty
`gamma q^2 varsigma^2 dt`. It knows neither the factor `(2 pi / (pi + p))^nu` nor the terminal penalty. `gamma_AS`
is fixed here and not tuned.

## 8. Figures: what counts

Each statement is checked by a script on the solution and reported as holds / fails:

- F1a: at `q = 0`, for every `p` of Figure 1, the spread at `t = 0` exceeds the spread at `t = 0.8`.
- F1b: near settlement the spread widens for `p` close to 1/2: spread(`t = 1`) > spread(`t = 0.9`) at `p = 0.5`.
- F1c: at each `t in {0, 0.25, 0.5, 0.75, 1}`, the spread increases with `p` over the six values `p <= 1/2`.
- F1d: all six curves lie in the plotted range `[0.0400, 0.0575]` for `t in [0, 1]`.
- F2a: at `t = 0`, `q = 0`: skew > 0 for `p < 1/2`, < 0 for `p > 1/2` (on the QoI points).
- F2b: at `t = 0`, for every QoI `p`, skew decreases in `q` over `{-50, -25, 0, 25, 50}`.
- F2c: the five curves meet near the boundaries: their range at `p = 0.02` and `0.98` is less than a tenth
  of their range at `p = 1/2`.
- F2d: all values within `[-0.015, 0.015]`.
- F2e: at `q = 0`, `|skew|` is larger at `p = 0.1` than at `p = 0.3`, and at `0.3` than at `0.45`.
- F3a: at `p = 1/2`, skew zero at `q = 0` (to `1e-9`) and decreasing in `q` at every `t` of the QoI.
- F3b: `|skew| <= 0.03` (the colour scale) for `|q| <= 90`.
- F3c: for `q = +-50`, `|skew|` over `t` has its minimum strictly inside `(0, 1)` (the two opposing effects).
- F4a: for all four pairs, skew decreasing in `q` and zero at `q = 0`; `|skew| <= 0.05`.
- F4b: raising `gamma` (at either `gamma_T`) changes the skew at `q = 50` more at `t = 0` than at `t = 0.95`.
- F4c: raising `gamma_T` (at either `gamma`) changes the skew at `q = 50` more at `t = 0.95` than at `t = 0`,
  and by a nonzero amount at `t = 0`.
- F5: the optimal policy's PnL and `q_T` have smaller spread than the baseline's (they follow from Table 2).

## 9. What is reported

All of the above, the chosen grids and the convergence tables, the solver's iteration counts and run time,
the count of Table 2 variants, the cut fills, and the planted-error table.

## Changes

- 2026-12-18 (session 012), after the first full run of `bench/reproduce_paper.py` (its Table 2 numbers
  were seen):
  1. Figure 4: for `gamma_T = 2e-3` the fixed-point iteration of section 4.2 diverges in its first step
     at the chosen `N_t = 2000` (near settlement, at `q = +-Q`, the terminal penalty makes the quotes so
     aggressive that `h Lambda` is too large for a contraction). The four pairs of Figure 4 are therefore
     solved at the smallest `N_t = 2000 * 2^j` at which all four converge (same `N_p` and `M`), and F4a-c
     are judged there. The divergence is reported. Table 1 and its Monte Carlo are unaffected.
  2. One diagnostic Table 2 variant, (c): the myopic quotes withdrawn at `|q| = Q`. Reason: footnote 4
     says the unbounded benchmark exceeds the bound "only very rarely", but in the primary run 2,665 of
     10,000 myopic paths did, and the myopic row's risk numbers are far from the paper's. This variant is
     post hoc, counted, and does not replace the primary result.
