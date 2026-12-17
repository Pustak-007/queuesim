"""Grid choice, orders of convergence and the second route, as fixed in docs/reproduction-rule.md section 3.

python bench/hjb_study.py results/hjb_study.json

Writes every run (grid, run time, fixed-point iterations, divergence) and its quantities of interest,
the chosen grid and quote grid, the measured orders, and the gap between the two routes. Nothing here
looks at the paper's numbers.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from queuesim.hjb import Solution, keep_for, solve, solve_latent, spread_and_skew, values_at
from queuesim.model import Params

TIMES = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
FIG1_P = [0.10, 0.15, 0.20, 0.25, 0.30, 0.50]
FIG2_P = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
FIG2_Q = [-50, -25, 0, 25, 50]
FIG3_Q = list(range(-90, 91, 10))
LEVELS = [(125 * 2**k, 50 * 2**k) for k in range(5)]
QUOTE_TOL, VALUE_TOL, GRID_TOL = 1e-4, 1e-3, 2e-5
WORKERS = 3


def qoi(sol: Solution, exact: bool = False) -> dict[str, object]:
    """The quantities of interest of the rule, in a fixed order (NaN where the run diverged)."""
    q = list(sol.q)
    col = {v: q.index(v) for v in q}
    spreads = [spread_and_skew(sol, t, np.array(FIG1_P), exact)[0][:, col[0]] for t in TIMES]
    skew0 = spread_and_skew(sol, 0.0, np.array(FIG2_P), exact)[1][:, [col[v] for v in FIG2_Q]]
    skew_mid = [spread_and_skew(sol, t, np.array([0.5]), exact)[1][0, [col[v] for v in FIG3_Q]] for t in TIMES]
    quotes = np.concatenate([np.ravel(spreads), np.ravel(skew0), np.ravel(skew_mid)])
    value = float(values_at(sol, 0.0, np.array([0.5]))[0, col[0]])
    return {"quotes": [float(x) for x in quotes], "value": value}


def run(job: tuple[str, int, int, int | None]) -> dict[str, object]:
    route, n_t, n_space, quotes = job
    par = Params()
    keep = keep_for(n_t, TIMES)
    if route == "p":
        sol = solve(par, n_t, n_space, quotes=quotes, keep=keep)
    else:
        sol = solve_latent(par, n_t, n_space, keep=keep)
    out: dict[str, object] = {
        "route": route, "n_t": n_t, "n_space": n_space, "quotes": quotes, "seconds": sol.seconds,
        "iterations_max": max(sol.iterations) if sol.iterations else 0,
        "iterations_mean": float(np.mean(sol.iterations)) if sol.iterations else 0.0,
        "at_limit": sol.at_limit, "diverged": sol.diverged,
    }  # fmt: skip
    out.update(qoi(sol, exact=route == "x"))
    print(route, n_t, n_space, quotes, f"{sol.seconds:.1f}s", "diverged" if sol.diverged else "", flush=True)
    return out


def gap(a: dict[str, object], b: dict[str, object]) -> tuple[float, float]:
    """Largest quote difference and value difference (inf if either run diverged)."""
    qa, qb = np.array(a["quotes"]), np.array(b["quotes"])
    dq = float(np.max(np.abs(qa - qb))) if np.all(np.isfinite(qa)) and np.all(np.isfinite(qb)) else np.inf
    dv = abs(float(a["value"]) - float(b["value"]))  # type: ignore[arg-type]
    return dq, dv if np.isfinite(dv) else np.inf


def order(runs: list[dict[str, object]]) -> dict[str, float | None]:
    """log2 of the ratio of successive differences over the last three runs that did not diverge."""
    ok = [r for r in runs if not r["diverged"]][-3:]
    if len(ok) < 3:
        return {"value": None, "quotes": None}
    (q1, v1), (q2, v2) = gap(ok[0], ok[1]), gap(ok[1], ok[2])
    runs = [[r["n_t"], r["n_space"]] for r in ok]
    return {"value": float(np.log2(v1 / v2)), "quotes": float(np.log2(q1 / q2)), "runs": runs}  # type: ignore[dict-item]


def main(out: Path) -> None:
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        joint = list(pool.map(run, [("p", n_t, n_p, 10**5) for n_t, n_p in LEVELS]))
        chosen_level = None
        for k in range(len(LEVELS) - 1):
            dq, dv = gap(joint[k], joint[k + 1])
            if dq <= QUOTE_TOL and dv <= VALUE_TOL:
                chosen_level = k + 1
                break
        level = chosen_level if chosen_level is not None else len(LEVELS) - 1
        n_t, n_p = LEVELS[level]
        grids = list(pool.map(run, [("p", n_t, n_p, m) for m in (10**2, 10**3, 10**4, 10**6)]))
        by_m = {10**5: joint[level], **{g["quotes"]: g for g in grids}}  # type: ignore[misc]
        finest = by_m[10**6]
        chosen_m = next(m for m in sorted(by_m) if gap(by_m[m], finest)[0] <= GRID_TOL)  # type: ignore[arg-type]
        fine_t, fine_p = LEVELS[-1]
        in_t = list(pool.map(run, [("p", n, fine_p, 10**5) for n, _ in LEVELS[:-1]])) + [joint[-1]]
        in_p = list(pool.map(run, [("p", fine_t, n, 10**5) for _, n in LEVELS[:-1]])) + [joint[-1]]
        latent = list(pool.map(run, [("x", n_t_, 4 * n_p_, None) for n_t_, n_p_ in LEVELS[2 : max(level, 3) + 1]]))
    pairs = {
        f"{r['n_t']}": dict(zip(("quotes", "value"), gap(r, joint[LEVELS.index((r["n_t"], r["n_space"] // 4))]), strict=True))  # type: ignore[arg-type,operator]
        for r in latent
    }  # fmt: skip
    result = {
        "machine": f"{platform.machine()} {platform.system()} {platform.release()}, Python {platform.python_version()}",
        "levels": [{"n_t": a, "n_p": b} for a, b in LEVELS],
        "tolerances": {"quotes": QUOTE_TOL, "value": VALUE_TOL, "quote_grid": GRID_TOL},
        "joint": joint,
        "joint_gaps": [dict(zip(("quotes", "value"), gap(joint[k], joint[k + 1]), strict=True)) for k in range(len(LEVELS) - 1)],
        "chosen_level": chosen_level, "n_t": n_t, "n_p": n_p,
        "quote_grids": grids, "quote_grid_gaps": {str(m): gap(by_m[m], finest)[0] for m in sorted(by_m)},
        "chosen_quotes": chosen_m,
        "in_t": in_t, "in_p": in_p,
        "order_t": order(in_t), "order_p": order(in_p),
        "latent": latent, "latent_gaps": pairs,
        "seconds": time.time() - started,
    }  # fmt: skip
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("joint_gaps", "chosen_level", "n_t", "n_p", "quote_grid_gaps", "chosen_quotes", "order_t", "order_p", "latent_gaps")}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main(Path(sys.argv[1]))
