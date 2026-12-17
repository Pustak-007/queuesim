"""Figures 1-5 and Table 2 of Feil and Nendel in their own model, judged by docs/reproduction-rule.md.

python bench/reproduce_paper.py results/hjb_study.json results/paper_reproduction.json results/figures

Reads the grid chosen by bench/hjb_study.py (never the paper's numbers), solves under Table 1 and the
four risk pairs of Figure 4, checks the statements F1a-F5 of the rule, runs the Monte Carlo once with
the rule's seed (primary) and the two declared variants, and writes everything with intervals.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm

from queuesim import paper_mc as mc
from queuesim.hjb import Solution, keep_for, solve, spread_and_skew, values_at
from queuesim.model import Params

PAPER = {
    "myopic": {"mean": 12.47, "std": 28.11, "abs_q": 49.37, "var5": 32.41, "es5": 40.50},
    "optimal": {"mean": 12.39, "std": 10.34, "abs_q": 15.23, "var5": 4.20, "es5": 9.68},
}
FIG1_P = [0.10, 0.15, 0.20, 0.25, 0.30, 0.50]
FIG2_P = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
FIG2_Q = [-50, -25, 0, 25, 50]
QOI_T = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
HEAT_Q = [float(x) for x in range(-90, 91, 5)]
RISK = {
    "low_low": (1e-3, 2e-4),
    "low_high": (1e-3, 2e-3),
    "high_low": (1e-2, 2e-4),
    "high_high": (1e-2, 2e-3),
}
INK, MUTED, GRID = "#191919", "#6b6b6b", "#e7e7e7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#0e3d7e", "#519ced", "#efefef", "#f08b8c", "#a11d1f"])


def style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def heat(sol: Solution) -> tuple[np.ndarray, np.ndarray]:
    """Skew at p = 1/2 over (t, q), q between -90 and 90 in steps of 5 (interpolated in q), at about
    400 of the kept times."""
    ts = sol.t[:: max(1, (len(sol.t) - 1) // 400)]
    if ts[-1] != sol.t[-1]:
        ts = np.r_[ts, sol.t[-1]]
    return ts, np.array([spread_and_skew(sol, float(t), np.array([0.5]), q=HEAT_Q)[1][0] for t in ts])


def statements(sol: Solution, risk: dict[str, Solution], tol_quote: float) -> dict[str, dict[str, object]]:
    """F1a-F4c of the rule, each with the numbers it rests on."""
    out: dict[str, dict[str, object]] = {}
    p1 = np.array(FIG1_P)

    def spread(t: float) -> np.ndarray:
        return spread_and_skew(sol, t, p1, q=[0])[0][:, 0]

    s0, s8, s9, s1 = spread(0.0), spread(0.8), spread(0.9), spread(1.0)
    out["F1a"] = {"holds": bool(np.all(s0 > s8)), "t0": s0.tolist(), "t0.8": s8.tolist()}
    out["F1b"] = {"holds": bool(s1[-1] > s9[-1]), "p0.5_t0.9": float(s9[-1]), "p0.5_t1": float(s1[-1])}
    rows = {t: spread(t) for t in (0.0, 0.25, 0.5, 0.75, 1.0)}
    out["F1c"] = {"holds": bool(all(np.all(np.diff(v) > 0) for v in rows.values())),
                  "by_t": {str(t): v.tolist() for t, v in rows.items()}}  # fmt: skip
    all_t = np.array([spread(float(t)) for t in sol.t])
    out["F1d"] = {"holds": bool(all_t.min() >= 0.04 and all_t.max() <= 0.0575),
                  "min": float(all_t.min()), "max": float(all_t.max())}  # fmt: skip
    p2 = np.array(FIG2_P)
    sk = spread_and_skew(sol, 0.0, p2, q=FIG2_Q)[1]
    centre = FIG2_Q.index(0)
    below, above = p2 < 0.5, p2 > 0.5
    out["F2a"] = {"holds": bool(np.all(sk[below, centre] > 0) and np.all(sk[above, centre] < 0)),
                  "skew_q0": sk[:, centre].tolist()}  # fmt: skip
    out["F2b"] = {"holds": bool(np.all(np.diff(sk, axis=1) < 0))}
    width = sk.max(axis=1) - sk.min(axis=1)
    mid = FIG2_P.index(0.5)
    ends = [FIG2_P.index(0.02), FIG2_P.index(0.98)]
    out["F2c"] = {"holds": bool(np.all(width[ends] < 0.1 * width[mid])), "range_by_p": width.tolist()}
    out["F2d"] = {"holds": bool(np.abs(sk).max() <= 0.015), "max_abs": float(np.abs(sk).max())}
    pe = spread_and_skew(sol, 0.0, np.array([0.1, 0.3, 0.45]), q=[0])[1][:, 0]
    out["F2e"] = {"holds": bool(abs(pe[0]) > abs(pe[1]) > abs(pe[2])), "p0.1_0.3_0.45": pe.tolist()}
    mid_q = [float(x) for x in range(-90, 91, 10)]
    f3 = np.array([spread_and_skew(sol, t, np.array([0.5]), q=mid_q)[1][0] for t in QOI_T])
    zero = mid_q.index(0.0)
    out["F3a"] = {"holds": bool(np.all(np.abs(f3[:, zero]) < 1e-9) and np.all(np.diff(f3, axis=1) < 0)),
                  "max_abs_at_q0": float(np.abs(f3[:, zero]).max())}  # fmt: skip
    ts, hm = heat(sol)
    out["F3b"] = {"holds": bool(np.abs(hm).max() <= 0.03), "max_abs": float(np.abs(hm).max())}
    f3c = {}
    for qv in (-50.0, 50.0):
        col = np.abs(hm[:, HEAT_Q.index(qv)])
        k = int(np.argmin(col))
        f3c[str(qv)] = {
            "argmin_t": float(ts[k]),
            "min": float(col[k]),
            "t0": float(col[0]),
            "t1": float(col[-1]),
        }
    out["F3c"] = {"holds": all(0 < v["argmin_t"] < 1 for v in f3c.values()), "by_q": f3c}  # type: ignore[operator]
    near_end = 0.95
    q50 = [50.0]

    def sk50(s: Solution, t: float) -> float:
        return float(spread_and_skew(s, t, np.array([0.5]), q=q50)[1][0, 0])

    f4a, f4max = True, 0.0
    for s in risk.values():
        g = np.array([spread_and_skew(s, t, np.array([0.5]), q=mid_q)[1][0] for t in QOI_T])
        f4a &= bool(np.all(np.abs(g[:, zero]) < 1e-9) and np.all(np.diff(g, axis=1) < 0))
        f4max = max(f4max, float(np.abs(heat(s)[1]).max()))
    out["F4a"] = {"holds": bool(f4a and f4max <= 0.05), "max_abs": f4max}
    b, c = {}, {}
    for gt in ("low", "high"):
        d0 = abs(sk50(risk[f"high_{gt}"], 0.0) - sk50(risk[f"low_{gt}"], 0.0))
        d1 = abs(sk50(risk[f"high_{gt}"], near_end) - sk50(risk[f"low_{gt}"], near_end))
        b[f"gamma_T_{gt}"] = {"t0": d0, "t0.95": d1, "holds": d0 > d1}
    for g in ("low", "high"):
        d0 = abs(sk50(risk[f"{g}_high"], 0.0) - sk50(risk[f"{g}_low"], 0.0))
        d1 = abs(sk50(risk[f"{g}_high"], near_end) - sk50(risk[f"{g}_low"], near_end))
        c[f"gamma_{g}"] = {"t0": d0, "t0.95": d1, "holds": d1 > d0 > 0, "t0_above_grid_error": d0 > tol_quote}
    out["F4b"] = {"holds": all(v["holds"] for v in b.values()), "by_pair": b}
    out["F4c"] = {"holds": all(v["holds"] for v in c.values()), "by_pair": c}
    return out


def figures(sol: Solution, risk: dict[str, Solution], sims: dict[str, mc.Outcome], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.labelcolor": INK, "text.color": INK})
    ramp = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    tt = sol.t[:: max(1, (len(sol.t) - 1) // 400)]
    curves = np.array([spread_and_skew(sol, float(t), np.array(FIG1_P), q=[0])[0][:, 0] for t in tt])
    for k, p in enumerate(FIG1_P):
        ax.plot(tt, curves[:, k], color=ramp[k], linewidth=1.6, label=f"p = {p:.2f}")
    ax.set_xlabel("time t")
    ax.set_ylabel("spread at q = 0")
    style(ax)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(folder / "fig1_spread.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    pp = np.linspace(0.005, 0.995, 397)
    sk = spread_and_skew(sol, 0.0, pp, q=FIG2_Q)[1]
    colours = ["#0e3d7e", "#6aabf1", "#8a8a8a", "#f08b8c", "#a11d1f"]
    for k, qv in enumerate(FIG2_Q):
        ax.plot(pp, sk[:, k], color=colours[k], linewidth=1.6, label=f"q = {qv}")
    ax.axhline(0, color=MUTED, linewidth=0.6)
    ax.set_xlabel("price p")
    ax.set_ylabel("skew at t = 0")
    style(ax)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "fig2_skew.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ts, hm = heat(sol)
    norm = SymLogNorm(linthresh=0.01, vmin=-0.03, vmax=0.03)
    im = ax.pcolormesh(HEAT_Q, ts, hm, cmap=DIVERGING, norm=norm, shading="nearest")
    ax.set_xlabel("inventory q")
    ax.set_ylabel("time t")
    fig.colorbar(im, ax=ax, label="skew at p = 1/2")
    fig.tight_layout()
    fig.savefig(folder / "fig3_skew_tq.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.2), sharex=True, sharey=True)
    norm = SymLogNorm(linthresh=0.01, vmin=-0.05, vmax=0.05)
    titles = {"low_low": "gamma low, gamma_T low", "low_high": "gamma low, gamma_T high",
              "high_low": "gamma high, gamma_T low", "high_high": "gamma high, gamma_T high"}  # fmt: skip
    for ax, (key, s) in zip(axes.ravel(), risk.items(), strict=True):
        ts, hm = heat(s)
        im = ax.pcolormesh(HEAT_Q, ts, hm, cmap=DIVERGING, norm=norm, shading="nearest")
        ax.set_title(titles[key], fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("inventory q")
    for ax in axes[:, 0]:
        ax.set_ylabel("time t")
    fig.colorbar(im, ax=axes, label="skew at p = 1/2", shrink=0.8)
    fig.savefig(folder / "fig4_risk.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    names = {"myopic": ("baseline (myopic)", ORANGE), "optimal": ("optimal", BLUE),
             "avellaneda_stoikov": ("Avellaneda-Stoikov", AQUA)}  # fmt: skip
    for key, (label, colour) in names.items():
        o = sims[key]
        axes[0].hist(o.pnl, bins=np.linspace(-80, 110, 96), density=True, histtype="step", color=colour,
                     linewidth=1.4, label=label)  # fmt: skip
        axes[1].hist(o.q_T, bins=np.arange(-185, 186, 10), density=True, histtype="step", color=colour,
                     linewidth=1.4, label=label)  # fmt: skip
    axes[0].set_xlabel("PnL")
    axes[1].set_xlabel("final inventory q_T")
    axes[0].set_ylabel("density")
    for ax in axes:
        style(ax)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "fig5_densities.png", dpi=200)
    plt.close(fig)


def judge(ours: dict[str, dict[str, float]], theirs: dict[str, float]) -> dict[str, dict[str, object]]:
    out = {}
    for key, value in theirs.items():
        o = ours[key]
        diff = o["value"] - value
        out[key] = {
            "paper": value, "ours": o["value"], "se": o["se"], "lo": o["lo"], "hi": o["hi"],
            "z": diff / (np.sqrt(2) * o["se"]),
            "reproduced": bool(abs(diff) <= 2 * np.sqrt(2) * o["se"]),
            "inside_our_interval": bool(o["lo"] <= value <= o["hi"]),
        }  # fmt: skip
    return out


def paired(
    a: mc.Outcome, b: mc.Outcome, rng: np.random.Generator, resamples: int = 2000
) -> dict[str, object]:
    """Differences a - b of each statistic on the same paths, with 95% bootstrap intervals."""
    point = {k: mc.statistics(a.pnl, a.q_T)[k] - mc.statistics(b.pnl, b.q_T)[k] for k in PAPER["optimal"]}
    n = len(a.pnl)
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        sa, sb = mc.statistics(a.pnl[idx], a.q_T[idx]), mc.statistics(b.pnl[idx], b.q_T[idx])
        for k in point:
            draws[k].append(sa[k] - sb[k])
    return {k: {"diff": point[k], "lo": float(np.quantile(draws[k], 0.025)), "hi": float(np.quantile(draws[k], 0.975))}
            for k in point}  # fmt: skip


def monte_carlo(
    sol: Solution, par: Params, n_paths: int, factor: int, exact: bool, bounded_myopic: bool = False
) -> dict[str, object]:
    grid = None if exact else sol.quotes
    policies = [mc.myopic(par, grid, bounded_myopic), mc.optimal(sol, factor, None if exact else "solution"),
                mc.avellaneda_stoikov(par)]  # fmt: skip
    start = time.perf_counter()
    sims = mc.simulate(par, policies, n_paths, factor * (len(sol.t) - 1))
    seconds = time.perf_counter() - start
    rng = mc.bootstrap_rng(len(policies))
    tables = {name: mc.table(o, rng) for name, o in sims.items()}
    value = float(values_at(sol, 0.0, np.array([0.5]))[0, list(sol.q).index(0)])
    objective = {}
    for name, o in sims.items():
        se = float(np.std(o.objective, ddof=1) / np.sqrt(n_paths))
        mean = float(np.mean(o.objective))
        ok = mean <= value + 3 * se and (name != "optimal" or abs(mean - value) <= 3 * se + 0.05)
        objective[name] = {"mean": mean, "se": se, "check": bool(ok)}
    return {
        "seconds": seconds, "steps": factor * (len(sol.t) - 1), "exact_quotes": exact, "bounded_myopic": bounded_myopic,
        "tables": tables, "judged": {k: judge(tables[k], PAPER[k]) for k in PAPER},
        "paired_optimal_minus_myopic": paired(sims["optimal"], sims["myopic"], rng),
        "paired_as_minus_optimal": paired(sims["avellaneda_stoikov"], sims["optimal"], rng),
        "value_V0": value, "objective": objective,
        "cut": {k: o.cut for k, o in sims.items()}, "fills": {k: o.fills for k, o in sims.items()},
        "myopic_paths_beyond_Q": sims["myopic"].beyond,
        "_sims": sims,
    }  # fmt: skip


def main(study: Path, out: Path, folder: Path, dry: bool = False) -> None:
    """dry: a trial of the script on a different, quieter model (A0 = 20, A1 = 30), coarse grids and
    300 paths; its numbers are not Table 2 runs and are written only to the paths given."""
    started = time.time()
    chosen = json.loads(study.read_text())
    n_t, n_p, quotes = chosen["n_t"], chosen["n_p"], chosen["chosen_quotes"]
    tol_quote = chosen["tolerances"]["quotes"]
    par = Params()
    n_paths = 10_000
    if dry:
        par, n_t, n_p, quotes, n_paths = Params(A0=20.0, A1=30.0), 200, 50, 1000, 300
    sol = solve(par, n_t, n_p, quotes=quotes)
    print(f"Table 1 solved in {sol.seconds:.0f} s", flush=True)
    # Figure 4 at the smallest N_t = n_t 2^j at which all four pairs converge (rule, Changes 1)
    tried: list[dict[str, object]] = []
    for j in range(4):
        n_risk = n_t * 2**j
        keep = sorted(
            set(range(0, n_risk + 1, max(1, n_risk // 400))) | set(keep_for(n_risk, [*QOI_T, 0.95]))
        )
        risk = {}
        for key, (g, gt) in RISK.items():
            risk[key] = solve(par.with_(gamma=g, gamma_T=gt), n_risk, n_p, quotes=quotes, keep=keep)
            print(
                key,
                n_risk,
                f"{risk[key].seconds:.0f} s",
                "diverged" if risk[key].diverged else "",
                flush=True,
            )
        tried.append({"n_t": n_risk, "diverged": {k: s.diverged for k, s in risk.items()},
                      "seconds": {k: s.seconds for k, s in risk.items()}})  # fmt: skip
        if not any(s.diverged for s in risk.values()):
            break
    checks = statements(sol, risk, tol_quote)
    runs = {"primary": monte_carlo(sol, par, n_paths, 1, False)}
    print("primary Monte Carlo done", flush=True)
    figures(sol, risk, runs["primary"]["_sims"], folder)  # type: ignore[arg-type]
    runs["variant_a_exact_quotes"] = monte_carlo(sol, par, n_paths, 1, True)
    runs["variant_b_half_step"] = monte_carlo(sol, par, n_paths, 2, False)
    runs["variant_c_bounded_myopic"] = monte_carlo(sol, par, n_paths, 1, False, bounded_myopic=True)
    for r in runs.values():
        r.pop("_sims")
    result = {
        "machine": f"{platform.machine()} {platform.system()} {platform.release()}, Python {platform.python_version()}",
        "grid": {"n_t": n_t, "n_p": n_p, "quotes": quotes},
        "solver": {"seconds": sol.seconds, "iterations_max": max(sol.iterations),
                   "iterations_mean": float(np.mean(sol.iterations)), "at_limit": sol.at_limit,
                   "diverged": sol.diverged,
                   "risk": {k: {"at_limit": s.at_limit, "diverged": s.diverged, "iterations_max": max(s.iterations)}
                            for k, s in risk.items()}},
        "figure4_solves": tried,
        "statements": checks,
        "statements_holding": sum(bool(v["holds"]) for v in checks.values()),
        "monte_carlo": runs,
        "table2_variants_run": len(runs),
        "reproduced_primary": sum(v["reproduced"] for k in PAPER for v in runs["primary"]["judged"][k].values()),  # type: ignore[index]
        "seconds": time.time() - started,
    }  # fmt: skip
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"statements": {k: v["holds"] for k, v in checks.items()},
                      "primary": runs["primary"]["judged"], "objective": runs["primary"]["objective"]}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), "--dry" in sys.argv)
