"""Part A of docs/replay-rule.md: the four policies on engines fed by books from the paper's model.

python bench/synthetic_study.py results/synthetic_study.json [paths]

Ten engine runs (section 3.2), each with all four policies on the same 4,000 price paths, and the bridge
test of A0 against `paper_mc.simulate` on the same paths. Runs in four processes (each solves the HJB
once, 26 s, 269 MB); about an hour on an M3.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from queuesim import paper_mc
from queuesim.hjb import Solution, solve
from queuesim.lockstep import Result, Setup, run
from queuesim.model import Params
from queuesim.paper_mc import SEED, Policy
from queuesim.quoting import policies
from queuesim.spec import OPTIMISTIC, PESSIMISTIC, PRO_RATA
from queuesim.synthetic import price_paths

N_T, N_P, QUOTES = 2000, 800, 10**5
PATHS = 4000
BATCH = 250
WORKERS = 4
MS = 1_000_000
SETUPS = [
    Setup("A0 bridge", tick=1, bridge=True),
    Setup("A0' Delta orders", tick=1),
    Setup("A1 tick 0.001", tick=1_000),
    Setup("A1 tick 0.01", tick=10_000),
    Setup("A2 pessimistic", tick=10_000, book="sweep", queue_model=PESSIMISTIC),
    Setup("A2 pro rata", tick=10_000, book="sweep", queue_model=PRO_RATA),
    Setup("A2 optimistic", tick=10_000, book="sweep", queue_model=OPTIMISTIC),
    Setup("A3 latency 100 ms", tick=10_000, book="sweep", queue_model=PRO_RATA, latency_ns=100 * MS),
    Setup("A3 latency 1 s", tick=10_000, book="sweep", queue_model=PRO_RATA, latency_ns=1000 * MS),
    Setup(
        "A4 fee 0.01 rebate 0.25",
        tick=10_000,
        book="sweep",
        queue_model=PRO_RATA,
        fee_rate=10_000,
        rebate_rate=250_000,
    ),
]
FIELDS = ("pnl", "q_T", "fills", "objective", "spread", "inventory", "settlement", "fees")

_sol: Solution | None = None


def _solution() -> Solution:
    global _sol
    if _sol is None:
        _sol = solve(Params(), N_T, N_P, quotes=QUOTES)
    return _sol


def _job(
    args: tuple[int, list[int], int],
) -> tuple[int, int, dict[str, dict[str, list[float]]], dict[str, dict[str, int]], dict[str, int], float]:
    k, ids, n_paths = args
    sol = _solution()
    began = time.monotonic()
    paths = price_paths(sol.params, n_paths, N_T)
    res, stream = run(sol.params, policies(sol), paths, SETUPS[k], ids)
    arrays = {name: {f: getattr(r, f).tolist() for f in FIELDS} for name, r in res.items()}
    counts = {name: dict(r.counts) for name, r in res.items()}
    return k, ids[0], arrays, counts, dict(stream), time.monotonic() - began


def _paired(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    d = a - b
    se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
    m = float(np.mean(d))
    return {"diff": m, "se": se, "lo": m - 1.96 * se, "hi": m + 1.96 * se}


def _std_paired(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator, resamples: int = 2000
) -> dict[str, float]:
    n = len(a)
    draws = np.empty(resamples)
    for r in range(resamples):
        idx = rng.integers(0, n, n)
        draws[r] = np.std(a[idx], ddof=1) - np.std(b[idx], ddof=1)
    diff = float(np.std(a, ddof=1) - np.std(b, ddof=1))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"diff": diff, "se": float(np.std(draws, ddof=1)), "lo": float(lo), "hi": float(hi)}


def summary(r: Result, rng: np.random.Generator) -> dict[str, object]:
    out: dict[str, object] = {
        "table": paper_mc.table(
            paper_mc.Outcome(r.pnl, r.q_T, r.objective, r.pnl, r.pnl, r.pnl, 0, 0, 0), rng
        )
    }
    n = len(r.pnl)
    for f in ("fills", "objective", "spread", "inventory", "settlement", "fees"):
        v = getattr(r, f)
        out[f] = {"mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / np.sqrt(n))}
    out["counts"] = dict(r.counts)
    return out


def bridge(
    engine: dict[str, Result], ref: dict[str, paper_mc.Outcome], rng: np.random.Generator
) -> dict[str, object]:
    """docs/replay-rule.md, section 3.2: differences within 3 standard errors, each of them."""
    rows: dict[str, object] = {}
    passed = True
    for name, r in engine.items():
        o = ref[name]
        assert o.fills_per_path is not None
        checks = {
            "mean_pnl": _paired(r.pnl, o.pnl),
            "mean_abs_q": _paired(np.abs(r.q_T), np.abs(o.q_T)),
            "mean_fills": _paired(r.fills, o.fills_per_path),
            "mean_objective": _paired(r.objective, o.objective),
            "std_pnl": _std_paired(r.pnl, o.pnl, rng),
        }
        for c in checks.values():
            c["within_3_se"] = abs(c["diff"]) <= 3 * c["se"]
            passed &= bool(c["within_3_se"])
        # Not part of the criterion: the marked value X_T + q_T p_T, without the noise of q_T (Y - p_T).
        checks["mean_marked_not_judged"] = _paired(r.spread + r.inventory, o.marked)
        rows[name] = {
            "checks": checks,
            "reference": {
                "mean_pnl": float(np.mean(o.pnl)),
                "std_pnl": float(np.std(o.pnl, ddof=1)),
                "mean_abs_q": float(np.mean(np.abs(o.q_T))),
                "mean_fills": float(np.mean(o.fills_per_path)),
                "cut": o.cut,
            },
        }
    rows["passed"] = passed
    return rows


def main(out: Path, n_paths: int = PATHS) -> None:
    began = time.monotonic()
    jobs = [
        (k, list(range(s, min(s + BATCH, n_paths))), n_paths)
        for k in range(len(SETUPS))
        for s in range(0, n_paths, BATCH)
    ]
    parts: dict[
        int, list[tuple[int, dict[str, dict[str, list[float]]], dict[str, dict[str, int]], dict[str, int]]]
    ] = {}
    seconds: dict[int, float] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for k, first, arrays, counts, stream, sec in pool.map(_job, jobs):
            parts.setdefault(k, []).append((first, arrays, counts, stream))
            seconds[k] = seconds.get(k, 0.0) + sec
            print(f"{SETUPS[k].name} paths from {first}: {sec:.0f} s", flush=True)
    sol = _solution()
    par = sol.params
    results: dict[str, dict[str, Result]] = {}
    streams: dict[str, dict[str, int]] = {}
    for k, setup in enumerate(SETUPS):
        chunks = sorted(parts[k], key=lambda c: c[0])
        names = list(chunks[0][1])
        results[setup.name] = {}
        stream: dict[str, int] = {}
        for _, _, _, st in chunks:
            for key, v in st.items():
                stream[key] = stream.get(key, 0) + v
        streams[setup.name] = stream
        for name in names:
            arrays = {f: np.concatenate([np.asarray(c[1][name][f]) for c in chunks]) for f in FIELDS}
            r = Result(**arrays)
            for c in chunks:
                r.counts.update(c[2][name])
            results[setup.name][name] = r
    rng = paper_mc.bootstrap_rng(4)  # the rule's bootstrap stream for four policies
    pols: list[Policy] = [
        Policy("myopic_unbounded", paper_mc.myopic(par, sol.quotes).quote, bounded=False),
        Policy("optimal", paper_mc.optimal(sol).quote, bounded=True),
        paper_mc.avellaneda_stoikov(par),
        Policy("myopic_bounded", paper_mc.myopic(par, sol.quotes, bounded=True).quote, bounded=True),
    ]
    mc_began = time.monotonic()
    ref = paper_mc.simulate(par, pols, n_paths, N_T, SEED)
    mc_seconds = time.monotonic() - mc_began
    record: dict[str, object] = {
        "rule": "docs/replay-rule.md, part A",
        "paths": n_paths,
        "grid": {"N_t": N_T, "N_p": N_P, "quotes": QUOTES},
        "seed_prices": SEED,
        "hardware": f"{platform.machine()} {platform.platform()}",
        "bridge": bridge(results[SETUPS[0].name], ref, rng),
        "reference_mc_seconds": mc_seconds,
        "setups": {},
    }
    for k, setup in enumerate(SETUPS):
        res = results[setup.name]
        rows: dict[str, object] = {name: summary(r, rng) for name, r in res.items()}
        diffs: dict[str, object] = {}
        for name, r in res.items():
            if name == "optimal":
                continue
            o = res["optimal"]
            diffs[name] = {
                "mean_pnl": _paired(o.pnl, r.pnl),
                "std_pnl": _std_paired(o.pnl, r.pnl, rng),
                "mean_abs_q": _paired(np.abs(o.q_T), np.abs(r.q_T)),
            }
        record["setups"][setup.name] = {  # type: ignore[index]
            "setup": setup.__dict__,
            "policies": rows,
            "optimal_minus": diffs,
            "stream": streams[setup.name],
            "seconds": seconds[k],
        }
    record["seconds"] = time.monotonic() - began
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("bridge passed:", record["bridge"]["passed"])  # type: ignore[index]


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else PATHS)
