# queuesim

**Question.** Does the optimal quoting policy of Feil and Nendel, *Optimal market making in prediction
markets* (arXiv:2607.17991, 2026), keep its advantage over a myopic quoter when its fills come from an
order book with queues, latency and fees, instead of from the Poisson intensities of the paper?

**Answer so far.** In the paper's own model, yes: solved again from the equations, its optimal policy
has the risk numbers the paper prints, and keeps nearly the mean profit of the myopic quoter with a
much narrower spread of outcomes. The paper's baseline numbers, however, are only matched if the baseline is
withdrawn at the inventory bound, which its footnote 4 says was not done. Whether the advantage
survives queues, latency and fees is the next step (a replay study with its rule committed first).

![PnL and final inventory of the three policies](results/figures/fig5_densities.png)

## What is here

- `docs/model.md`: the paper's model, control problem, numerical scheme and parameters, what can be
  reproduced (Table 2 is the only table of numbers) and what the paper leaves open.
- `docs/engine.md`: the rules of the engine. One binary contract; the other traders' level-2 book from
  data or a generator; own orders with their place in the queue under three assumptions about
  cancellations (pessimistic, pro rata, optimistic); latencies for market data, orders and cancels;
  the venue's taker fee `r p (1 - p)` rounded per fill and an optional maker rebate; settlement at 0 or 1.
  Integers only (nanoseconds, millionths of a dollar, lots of 0.01 share).
- `cpp/include/queuesim/engine.hpp`: the engine in C++20, no exceptions, with Python bindings.
- `src/queuesim/reference.py`: the same rules written as plainly and slowly as possible. Every test
  that runs random streams runs both engines side by side and demands equal messages, queue positions
  and accounts after every message.

## The paper in its own model

`docs/reproduction-rule.md` fixed, before any number existed, how grids are chosen, which checks must
pass, the Monte Carlo conventions, and what counts as reproduced; its "Changes" section lists what was
changed afterwards and why. `src/queuesim/model.py` holds the model of section 4.1 and the maximisers
of Proposition 3.2 (roots of a cubic); `src/queuesim/hjb.py` the scheme of section 4.2 and a second,
independent solver in the log-odds; `src/queuesim/paper_mc.py` the Monte Carlo of section 4.4 with the
optimal, the myopic and an Avellaneda-Stoikov quoter (Avellaneda and Stoikov 2008, with the size-Delta
spread term of Gueant, Lehalle and Fernandez-Tapia 2013, on the price's own variance and the paper's
k(t)). Checks: curvature condition of Assumption 3.1 on Table 1, maximisers against brute force,
Prop. 3.2 (iv), mirror symmetry, the frozen-price limit against an ODE solver with order one, the
spread-income limit against an independent simulation, the second route, and the solver's value
against the simulated objective.

<!-- reproduction: written by bench/report.py -->
Grid chosen by the rule's convergence study, never by the paper's numbers: 2000 time steps, 800 price intervals, quote grid 100,000. The paper's fixed-point iteration diverges at 125 and 250 time steps (no contraction); no pair of finer levels met the value tolerance 0.001 (last gap 0.0022, quotes 4e-05), so the finest level is used and that gap is the error estimate. Measured orders: 1.00 in the time step, 2.00 in the price step (value at t = 0, p = 1/2, q = 0). The second route (log-odds grid, policy iteration, exact maximisers) differs by 2e-06 in that value and 9e-06 in the quotes. Figure 4 needs 4000 time steps: at 2000 the iteration diverges for gamma_T = 2e-3. One solve of Table 1 takes 26 s.

Table 2, 10,000 paths, seed 20261218; ours with its standard error; 'yes' if within 2 sqrt(2) standard errors of the paper (both are 10,000-path estimates):

| policy | mean PnL | std PnL | mean abs q_T | VaR 5% | ES 5% |
|---|---|---|---|---|---|
| baseline, paper | 12.47 | 28.11 | 49.37 | 32.41 | 40.50 |
| baseline, ours | 12.72 (0.36) yes | 35.71 (0.28) no | 58.19 (0.44) no | 45.54 (0.86) no | 63.18 (1.02) no |
| optimal, paper | 12.39 | 10.34 | 15.23 | 4.20 | 9.68 |
| optimal, ours | 12.45 (0.11) yes | 10.56 (0.08) yes | 15.46 (0.13) yes | 4.69 (0.21) yes | 10.11 (0.34) yes |
| baseline withdrawn at the bound, ours (post hoc) | 12.54 (0.28) yes | 28.15 (0.16) yes | 49.08 (0.30) yes | 33.35 (0.50) yes | 41.49 (0.47) yes |
| Avellaneda-Stoikov, ours | 12.75 (0.21) | 21.29 (0.16) | 35.60 (0.26) | 21.66 (0.45) | 31.76 (0.59) |

Primary run: 6 of 10 numbers reproduced. The optimal row matches; the baseline row matches only in its mean. Read as footnote 4 says (myopic quotes, no inventory bound), 2,665 of 10,000 baseline paths pass the bound, not 'very rarely'; with the quotes withdrawn at the bound (a variant added after seeing the primary run, and counted) all five baseline numbers match. Optimal minus baseline on the same paths: mean -0.27 (95% interval -0.99 to 0.46), std -25.1 (-25.7 to -24.6). Table 2 was run 4 ways (primary; exact maximisers; half time step; bounded baseline).

The solver's value at t = 0, p = 1/2, q = 0 is 12.268; the simulated objective of the optimal policy is 12.188 (0.052), of the baseline 11.07, of Avellaneda-Stoikov 11.94.

Figures: 11 of 15 statements of the rule hold. Fail: F1d (spreads inside the paper's axis [0.0400, 0.0575]: lowest 0.0392); F2c (curves meet near the boundaries (range at p = 0.02, 0.98 below a tenth of that at 1/2): 0.24 of it); F3b (abs skew within the colour scale 0.03: largest 0.045); F4a (Fig. 4 monotone, zero at q = 0, within 0.05: largest 0.090).
<!-- end of reproduction -->

## Checks

- Differential tests on random streams with random fixed schedules and a strategy that reacts to its
  messages; the tests count what the runs reached (every kind of refusal, cancel and fill), so that a
  generator that stops reaching the rules fails them.
- Invariants after every message: cash and shares conserved over us, the other traders and the venue;
  others' book never crossed; no own order crossing it; queue positions never grow.
- Strict clock: a strategy hears of an event one feed latency after it, and a test in which seeing the
  future would pay fails if that is broken.
- Fill ordering across queue models, stated with its exceptions in `docs/engine.md` and tested on both
  sides (it holds for fixed schedules without self-cross refusals; a built case shows it failing after one).
- A C++ fuzz test under the undefined-behaviour sanitizer (and the address sanitizer on Linux), without
  exceptions, with sizes up to 10 million shares to reach the 128-bit fee arithmetic.
- Golden replays: stored hashes of the messages of fixed runs (`tests/golden/golden.json`).
- Planted errors (`bench/mutations.py`), each in a fresh copy, with a guard against testing the
  installed code by mistake.

<!-- results: written by bench/report.py -->
Measured on an Apple M3 with 8 GB, one core, other programs running (10,000,001 synthetic events, tick 0.01):

| run | events per second |
|---|---|
| C++ venue, market data only | 16.3 million |
| C++ venue with the C++ quoting strategy | 9.3 million |
| C++ venue with the same strategy in Python | 115,435 |
| Python reference with the Python strategy | 11,057 |

The Python strategy gives the same 1,435,108 messages as the C++ one on the first 1,000,001 events, and the reference the same bytes as the C++ engine on the first 5,001.

228 tests. Of 111 errors planted one at a time in the C++ engine, the reference, the shared rules, the data cut, the random generators, the benchmark strategy, the HJB model and solver and the Monte Carlo of the paper, 111 make the tests fail; 0 more are caught only by the stored hashes of the golden replays; 0 get through.
<!-- end of results -->

## Data

Captured venue data are not part of this repository. Any loader of captured data must call
`queuesim.period.check_period` first: captured prices from 2026-12-18 00:00 UTC on are closed to this
project until the test of a sister project on those days has been run.

## Reproduce

    pip install ".[dev,figures]"             # builds the C++ module
    pytest -q
    python bench/golden.py                   # golden replays
    python bench/throughput.py results/throughput.json
    python bench/mutations.py results/mutations.json
    python bench/hjb_study.py results/hjb_study.json                  # grid choice, about 8 minutes
    python bench/reproduce_paper.py results/hjb_study.json results/paper_reproduction.json results/figures
    python bench/report.py                   # numbers of this README
    cmake -S . -B build/fuzz && cmake --build build/fuzz && ctest --test-dir build/fuzz

## Licence

MIT. Author: Pustak Poudel.
