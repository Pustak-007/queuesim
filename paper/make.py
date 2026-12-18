"""Turns results/*.json into everything the paper takes from them.

    python paper/make.py

Writes paper/results.tex (one LaTeX macro per number), paper/tables/*.tex and two figures. No result
in the paper is typed by hand. Sentences that make a claim without a number are backed by ``require``:
if the results contradict one, this script stops and the sentence has to be changed. The README's
numbers come from bench/report.py, from the same files.
"""

from __future__ import annotations

import json
import re
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parent
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
POLICIES = ("optimal", "myopic_unbounded", "myopic_bounded", "avellaneda_stoikov")
DRAWN = {
    "optimal": ("optimal", BLUE),
    "myopic_unbounded": ("myopic", ORANGE),
    "avellaneda_stoikov": ("Avellaneda-Stoikov", AQUA),
}
STATS = ("mean", "std", "abs_q", "var5", "es5")

macros: dict[str, str] = {}


def load(name: str) -> Any:
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def require(holds: bool, claim: str) -> None:
    if not holds:
        raise SystemExit(f"the paper says something these results do not support: {claim}")


def put(name: str, value: str | int) -> None:
    if not name.isalpha() or name in macros:
        raise ValueError(f"bad or repeated macro name: {name}")
    macros[name] = f"{value:,}".replace(",", "{,}") if isinstance(value, int) else value


def num(x: float, digits: int) -> str:
    """With a proper minus sign, and never a negative zero."""
    text = f"{x:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", "$-$")


def sci(x: float) -> str:
    """1 significant digit as m x 10^e, e.g. 2 x 10^{-6}."""
    mant, exp = f"{x:.0e}".split("e")
    return rf"${mant}\times 10^{{{int(exp)}}}$"


def interval(lo: float, hi: float, digits: int) -> str:
    return f"{num(lo, digits)} to {num(hi, digits)}"


def bracket(lo: float, hi: float, digits: int) -> str:
    return f"{num(lo, digits)}, {num(hi, digits)}"


def table(name: str, rows: list[list[str]]) -> None:
    (HERE / "tables").mkdir(exist_ok=True)
    body = "".join(" & ".join(row) + r" \\" + "\n" for row in rows)
    (HERE / "tables" / f"{name}.tex").write_text(body)


# -- the paper in its own model ---------------------------------------------------------------------


def reproduction(study: dict[str, Any], rep: dict[str, Any]) -> None:
    put("gridT", study["n_t"])
    put("gridP", study["n_p"])
    put("quoteGrid", study["chosen_quotes"])
    require(study["chosen_level"] is None, "no pair of levels met the tolerance, so the finest is used")
    diverged = [lv["n_t"] for lv, r in zip(study["levels"], study["joint"], strict=True) if r["diverged"]]
    require(diverged == [125, 250], "the iteration diverges on the two coarsest levels")
    put("divergedA", diverged[0])
    put("divergedB", diverged[1])
    put("valueTol", f"{study['tolerances']['value']:g}")
    put("quoteTol", sci(study["tolerances"]["quotes"]))
    gap = study["joint_gaps"][-1]
    put("valueGap", num(gap["value"], 4))
    put("quoteGap", sci(gap["quotes"]))
    put("orderT", num(study["order_t"]["value"], 2))
    put("orderTQuotes", num(study["order_t"]["quotes"], 2))
    gaps_p = [
        max(abs(a - b) for a, b in zip(x["quotes"], y["quotes"], strict=True))
        for x, y in pairwise(study["in_p"])
    ]
    require(
        max(gaps_p[1:]) <= 1.5 / study["chosen_quotes"],
        "quote gaps in the p refinement at the quote grid's spacing",
    )
    put("quoteGridStep", sci(1 / study["chosen_quotes"]))
    put("orderP", num(study["order_p"]["value"], 2))
    last = study["latent_gaps"][str(study["n_t"])]
    put("routeGapV", sci(last["value"]))
    put("routeGapQ", sci(last["quotes"]))
    put("hjbMinutes", num(study["seconds"] / 60, 0))
    fig4 = rep["figure4_solves"]
    require(
        sum(fig4[0]["diverged"].values()) == 2 and sum(fig4[-1]["diverged"].values()) == 0,
        "Figure 4: two pairs diverge at the chosen step, none at the finer one",
    )
    put("figFourT", fig4[-1]["n_t"])
    limit = [v["at_limit"] for v in rep["solver"]["risk"].values()]
    require(sorted(limit) == [0, 0, 2, 2], "two steps at the iteration limit in two of the Figure 4 solves")
    put("figFourAtLimit", max(limit))
    put("solveSeconds", num(rep["solver"]["seconds"], 0))
    put("itersMean", num(rep["solver"]["iterations_mean"], 1))
    put("itersMax", rep["solver"]["iterations_max"])
    require(
        rep["solver"]["at_limit"] == 0 and rep["solver"]["diverged"] == 0,
        "Table 1 solve: no step at the limit",
    )

    runs = rep["monte_carlo"]
    prim = runs["primary"]
    runs = rep["monte_carlo"]
    prim = runs["primary"]
    put("reproduced", rep["reproduced_primary"])
    for run, word in (
        ("primary", "Primary"),
        ("variant_a_exact_quotes", "Exact"),
        ("variant_b_half_step", "Half"),
    ):
        judged = runs[run]["judged"]["optimal"]
        put(f"opt{word}", sum(judged[k]["reproduced"] for k in STATS))
        put(f"optInside{word}", sum(judged[k]["inside_our_interval"] for k in STATS))
    require(
        all(prim["judged"]["optimal"][k]["z"] > 0 for k in STATS),
        "all five optimal numbers above the paper's",
    )
    put("tableTwoRuns", rep["table2_variants_run"])
    put("beyondQ", prim["myopic_paths_beyond_Q"])
    require(all(prim["judged"]["optimal"][k]["reproduced"] for k in STATS), "optimal row 5 of 5")
    require(
        [prim["judged"]["myopic"][k]["reproduced"] for k in STATS] == [True] + [False] * 4,
        "baseline row: only the mean",
    )
    c = runs["variant_c_bounded_myopic"]["judged"]["myopic"]
    require(all(c[k]["reproduced"] for k in STATS), "bounded baseline matches all five")
    d = prim["paired_optimal_minus_myopic"]
    put("diffMean", num(d["mean"]["diff"], 2))
    put("diffMeanCI", interval(d["mean"]["lo"], d["mean"]["hi"], 2))
    put("diffStd", num(d["std"]["diff"], 1))
    put("diffStdCI", interval(d["std"]["lo"], d["std"]["hi"], 1))
    put("valueZero", num(prim["value_V0"], 3))
    obj = prim["objective"]
    put("objOptimal", num(obj["optimal"]["mean"], 3))
    put("objOptimalSE", num(obj["optimal"]["se"], 3))
    put("objMyopic", num(obj["myopic"]["mean"], 2))
    put("objGap", num((prim["value_V0"] - obj["optimal"]["mean"]) / obj["optimal"]["se"], 1))
    put("objAS", num(obj["avellaneda_stoikov"]["mean"], 2))
    require(all(o["check"] for o in obj.values()), "value check of the rule passes for all three")
    put("cutOptimal", prim["cut"]["optimal"])
    put("cutAS", prim["cut"]["avellaneda_stoikov"])
    asr = prim["tables"]["avellaneda_stoikov"]
    put("asMean", num(asr["mean"]["value"], 2))
    put("asStd", num(asr["std"]["value"], 1))
    my = prim["tables"]["myopic"]["mean"]["value"]
    require(
        asr["mean"]["value"] > max(my, prim["tables"]["optimal"]["mean"]["value"]), "AS has the highest mean"
    )

    def ours(v: dict[str, Any], judged: bool = True) -> str:
        mark = (r"\,\checkmark" if v["reproduced"] else r"\,$\times$") if judged else ""
        return f"{num(v['ours'], 2)} ({num(v['se'], 2)}){mark}"

    rows = [
        ["baseline, paper", *(num(prim["judged"]["myopic"][k]["paper"], 2) for k in STATS)],
        ["baseline, ours", *(ours(prim["judged"]["myopic"][k]) for k in STATS)],
        ["baseline at the bound$^\\dagger$", *(ours(c[k]) for k in STATS)],
        ["optimal, paper", *(num(prim["judged"]["optimal"][k]["paper"], 2) for k in STATS)],
        ["optimal, ours", *(ours(prim["judged"]["optimal"][k]) for k in STATS)],
        [
            "Avellaneda--Stoikov, ours",
            *(f"{num(asr[k]['value'], 2)} ({num(asr[k]['se'], 2)})" for k in STATS),
        ],
    ]
    table("table2", rows)

    st = rep["statements"]
    held = [k for k, v in st.items() if v["holds"]]
    put("statementsHeld", len(held))
    put("statementsFirm", len(held) - 1)
    put("statements", len(st))
    require(sorted(k for k in st if k not in held) == ["F1d", "F2c", "F3b", "F4a"], "the four misses")
    put("figOneMin", num(st["F1d"]["min"], 4))
    r = st["F2c"]["range_by_p"]
    put("figTwoRatio", num(max(r[0], r[-1]) / r[len(r) // 2], 2))
    put("figThreeMax", num(st["F3b"]["max_abs"], 3))
    put("figFourMax", num(st["F4a"]["max_abs"], 3))
    f4c = st["F4c"]["by_pair"]
    require(not any(v["t0_above_grid_error"] for v in f4c.values()), "F4c at t = 0 within the grid error")


# -- part A: the paper's flow on the engine ---------------------------------------------------------

SETUP_LABELS = {
    "A0 bridge": "A0 bridge",
    "A0' Delta orders": r"A0$'$ $\Delta$ orders",
    "A1 tick 0.001": "A1 tick 0.001",
    "A1 tick 0.01": "A1 tick 0.01",
    "A2 pessimistic": "A2 pessimistic",
    "A2 pro rata": "A2 pro rata",
    "A2 optimistic": "A2 optimistic",
    "A3 latency 100 ms": "A3 latency 100 ms",
    "A3 latency 1 s": "A3 latency 1 s",
    "A4 fee 0.01 rebate 0.25": "A4 fee, rebate",
}


def synthetic(st: dict[str, Any]) -> None:
    setups = st["setups"]
    require(list(setups) == list(SETUP_LABELS), "the ten setups of the rule")
    put("pathsA", st["paths"])
    put("minutesA", num(st["seconds"] / 60, 0))
    checks = [
        (abs(c["diff"]) / c["se"], c.get("within_3_se"))
        for name, b in st["bridge"].items()
        if name != "passed"
        for c in b["checks"].values()
        if "within_3_se" in c
    ]
    put("bridgeChecks", len(checks))
    put("bridgeHeld", sum(bool(ok) for _, ok in checks))
    put("bridgeWorst", num(max(z for z, _ in checks), 1))
    put("bridgeSEOpt", num(st["bridge"]["optimal"]["checks"]["mean_pnl"]["se"], 2))
    put("bridgeSEMyo", num(st["bridge"]["myopic_unbounded"]["checks"]["mean_pnl"]["se"], 2))
    rows = []
    for name, v in setups.items():
        pol = v["policies"]
        cells = [
            f"{num(pol[k]['table']['mean']['value'], 2)} [{num(pol[k]['table']['std']['value'], 1)}]"
            for k in POLICIES
        ]
        dm = v["optimal_minus"]["myopic_unbounded"]["mean_pnl"]
        rows.append(
            [
                SETUP_LABELS[name],
                num(pol["optimal"]["fills"]["mean"], 1),
                *cells,
                f"{num(dm['diff'], 2)} ({interval(dm['lo'], dm['hi'], 2)})",
            ]
        )
    table("partA", rows)
    a0, a2 = setups["A0 bridge"]["policies"], setups["A2 pro rata"]["policies"]
    put("optAzero", num(a0["optimal"]["table"]["mean"]["value"], 2))
    put("optAtwo", num(a2["optimal"]["table"]["mean"]["value"], 2))
    put("myoAzero", num(a0["myopic_unbounded"]["table"]["mean"]["value"], 2))
    put("myoAtwo", num(a2["myopic_unbounded"]["table"]["mean"]["value"], 2))
    put("fillsAzero", num(a0["optimal"]["fills"]["mean"], 1))
    put("fillsAtwo", num(a2["optimal"]["fills"]["mean"], 1))
    put("optAthree", num(setups["A3 latency 1 s"]["policies"]["optimal"]["table"]["mean"]["value"], 2))
    loss = 1 - a2["optimal"]["table"]["mean"]["value"] / a0["optimal"]["table"]["mean"]["value"]
    put("lossBook", f"{100 * loss:.0f}" + r"\%")
    a1 = setups["A1 tick 0.01"]["policies"]["optimal"]["table"]["mean"]["value"]
    put("lossTick", f"{100 * (1 - a2['optimal']['table']['mean']['value'] / a1):.0f}" + r"\%")
    ratios = [
        v["policies"]["optimal"]["table"]["std"]["value"]
        / v["policies"]["myopic_unbounded"]["table"]["std"]["value"]
        for v in setups.values()
    ]
    put("ratioLow", num(min(ratios), 2))
    put("ratioHigh", num(max(ratios), 2))
    diffs = [v["optimal_minus"]["myopic_unbounded"]["mean_pnl"] for v in setups.values()]
    put("diffLow", num(min(-d["diff"] for d in diffs), 2))
    put("diffHigh", num(max(-d["diff"] for d in diffs), 2))
    require(all(d["diff"] < 0 for d in diffs), "every point estimate of optimal minus myopic is negative")
    put("setupsA", len(diffs))
    require(all(d["lo"] < 0 < d["hi"] for d in diffs), "every interval of the mean difference contains 0")
    rebate = setups["A4 fee 0.01 rebate 0.25"]["policies"]["optimal"]
    put("rebateGain", num(rebate["fees"]["mean"], 2))
    q = [
        setups[f"A2 {m}"]["policies"]["optimal"]["table"]["mean"]["value"]
        for m in ("pessimistic", "pro rata", "optimistic")
    ]
    put("queueSpread", num(max(q) - min(q), 2))
    stream = setups["A2 pro rata"]["stream"]
    put("sweeps", stream["sweeps"])
    put("churned", stream["churned"])
    put("eventsAtwo", stream["events"])
    rows = []
    for name in ("A0 bridge", "A2 pro rata", "A3 latency 1 s", "A4 fee 0.01 rebate 0.25"):
        for key in ("optimal", "myopic_unbounded"):
            p = setups[name]["policies"][key]
            rows.append(
                [
                    SETUP_LABELS[name] if key == "optimal" else "",
                    DRAWN[key][0],
                    *(num(p[part]["mean"], 2) for part in ("spread", "inventory", "settlement", "fees")),
                    num(p["table"]["mean"]["value"], 2),
                ]
            )
    table("decomposition", rows)
    s0 = a0["myopic_unbounded"]["settlement"]
    put("myoSettle", num(s0["mean"], 2))
    lead = a0["myopic_unbounded"]["table"]["mean"]["value"] - a0["optimal"]["table"]["mean"]["value"]
    require(
        s0["mean"] - a0["optimal"]["settlement"]["mean"] > lead / 2,
        "most of the myopic lead in A0 is settlement",
    )
    require(
        all(abs(setups[n]["policies"][k]["inventory"]["mean"]) < 0.1 for n in setups for k in DRAWN),
        "inventory term near zero in part A",
    )
    t01 = setups["A1 tick 0.01"]["policies"]["optimal"]["table"]["mean"]["value"]
    require(a0["optimal"]["table"]["mean"]["value"] - t01 < 0.5, "ticks cost little")
    put("myoSettleSE", num(s0["se"], 2))
    figure_a(setups)


def figure_a(setups: dict[str, Any]) -> None:
    names = list(setups)
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True)
    for k, (key, (label, color)) in enumerate(DRAWN.items()):
        offset = (k - 1) * 0.22
        ys = [i + offset for i in range(len(names))]
        mean = [setups[n]["policies"][key]["table"]["mean"] for n in names]
        left.errorbar(
            [m["value"] for m in mean],
            ys,
            xerr=[1.96 * m["se"] for m in mean],
            fmt="o",
            ms=4,
            color=color,
            ecolor=color,
            elinewidth=1.2,
            capsize=0,
            label=label,
        )
        right.plot(
            [setups[n]["policies"][key]["table"]["std"]["value"] for n in names], ys, "o", ms=4, color=color
        )
    for axis, title in ((left, "mean PnL, 95% interval"), (right, "std of PnL")):
        axis.set_title(title, fontsize=10, color=INK, loc="left")
        axis.grid(axis="x", color=GRID, lw=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.tick_params(labelsize=9, colors=MUTED)
        axis.set_xlim(left=0)
    left.set_yticks(
        range(len(names)), [SETUP_LABELS[n].replace("$'$", "'").replace(r"$\Delta$", "Δ") for n in names]
    )
    left.invert_yaxis()
    figure.legend(fontsize=9, frameon=False, loc="upper center", ncol=3)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    (HERE / "figures").mkdir(exist_ok=True)
    figure.savefig(HERE / "figures" / "partA.pdf", metadata={"CreationDate": None})
    figure.savefig(HERE / "figures" / "partA.png", dpi=170)
    plt.close(figure)


# -- part B: one evening of captured books ----------------------------------------------------------


def replay(
    st: dict[str, Any],
    mk: dict[str, Any],
    ad: dict[str, Any],
    desc: dict[str, Any],
    episodes: list[dict[str, Any]],
) -> None:
    n = st["markets"]
    put("marketsChosen", n)
    put("marketsListed", mk["markets_listed"])
    failed = mk["failed_first_at"]
    put("failListing", failed["listing"])
    put("failEnd", failed["end date"])
    put("failTrusted", failed["trusted time"])
    put("failTrades", failed["trades"])
    require(failed["tick"] == 0, "no market failed for its tick")
    ticks = [m["tick"] for m in mk["chosen"]]
    put("ticksCoarse", ticks.count("0.01"))
    put("ticksFine", ticks.count("0.001"))
    put("withFee", sum(m["fee_rates"] != ["0"] for m in mk["chosen"]))
    put("episodesPer", st["episodes_per_market"])
    ck = mk["checker"]
    put("segments", ck["segments"])
    put("levelChanges", ck["changes"])
    put("tradesAll", ck["trades"])
    put("hashChecked", ck["hash_checked"])
    require(
        ck["hash_matches"] == ck["hash_checked"] and ck["best_matches"] == ck["best_checked"],
        "every venue hash and best price checked matches",
    )
    put("surveyMinutes", num(mk["seconds"] / 60, 0))
    t = ad["totals"]
    put("eventsB", t["events"])
    put("tradesB", t["trades"])
    put("reordered", t.get("trades_reordered", 0))
    put("lateTrades", t.get("trades_late", 0))
    put("timeRaised", t.get("time_raised", 0))
    put("gaps", t["gaps"])
    put("levelRounded", t.get("level_sizes_rounded", 0))
    put("tradeRounded", t.get("trade_sizes_rounded", 0))
    put("resends", sum(m.get("snapshots_while_known", 0) for m in ad["markets"].values()))
    rule = (ROOT / "docs" / "replay-rule.md").read_text()
    before = re.search(r"so ([\d,]+) later facts had their time raised", rule)
    require(before is not None, "the rule's Changes 1 states the count before the fix")
    put("timeRaisedBefore", int(before.group(1).replace(",", "")))

    summary = st["summary"]
    primary = [c for c in summary if "/" in c]
    put("primaryCells", len(primary))
    opt = [summary[c]["policies"]["optimal"] for c in primary]
    require(all(o["median_fills"] == 0 for o in opt), "median 0 fills in every primary cell")
    put("fillsLow", num(min(o["fills"]["value"] for o in opt), 2))
    put("fillsHigh", num(max(o["fills"]["value"] for o in opt), 2))
    verdicts = [
        summary[c]["optimal_minus"][o]["verdict"]
        for c in primary
        for o in ("myopic_unbounded", "myopic_bounded")
    ]
    put("verdicts", len(verdicts))
    put("notDecided", verdicts.count("not decided"))
    sens = [c for c in summary if "/" not in c]
    require(
        all(
            summary[c]["optimal_minus"][o]["verdict"] == "not decided"
            for c in sens
            for o in ("myopic_unbounded", "myopic_bounded")
        ),
        "sensitivity runs not decided either",
    )
    put("eightMedian", num(summary["eight_hours"]["policies"]["optimal"]["median_fills"], 0))
    ref = summary["pro_rata/rebate_0"]["policies"]
    put("stdOptB", num(ref["optimal"]["std_executable"]["value"], 2))
    cell = [e for e in episodes if e["cell"] == "pro_rata/rebate_0"]
    for key, name in (("optimal", "Opt"), ("myopic_unbounded", "Myo")):
        rows = [e for e in cell if e["policy"] == key]
        put(f"episodes{name}", len(rows))
        put(f"fillsTotal{name}", sum(e["fills"] for e in rows))
        put(f"zeroFill{name}", sum(e["fills"] == 0 for e in rows))
    put("markoutShares", int(ref["optimal"]["markouts"]["60"]["shares"]))
    m60 = ref["optimal"]["markouts"]["60"]
    put("markoutSixty", num(100 * m60["per_share"], 1))
    put("markoutSixtyCI", interval(100 * m60["ci95"][0], 100 * m60["ci95"][1], 1))
    put("runMinutes", num(st["seconds"] / 60, 0))
    resamples = re.search(r"^RESAMPLES = ([\d_]+)$", (ROOT / "bench" / "replay_study.py").read_text(), re.M)
    require(resamples is not None, "the bootstrap's number of resamples is in bench/replay_study.py")
    put("bootstrap", int(resamples.group(1).replace("_", "")))
    same = []
    for c in primary:
        o = {
            (e["market"], e["episode"]): e["executable"]
            for e in episodes
            if e["cell"] == c and e["policy"] == "optimal"
        }
        m = {
            (e["market"], e["episode"]): e["executable"]
            for e in episodes
            if e["cell"] == c and e["policy"] == "myopic_unbounded"
        }
        same.append(sum(o[k] == m[k] for k in o))
    require(min(same) == max(same), "the same number of identical episodes in every primary cell")
    put("sameEpisodes", same[0])
    for c in primary:
        require(
            summary[c]["optimal_minus"]["myopic_unbounded"]["std_ratio"]["ci95"][1] == 1.0,
            "ratio interval ends at one",
        )
    window_trades = sum(m["trades"] for m in mk["chosen"])
    put("tradesWindow", window_trades)
    put("tradesPerHour", num(window_trades / (n * st["episodes_per_market"]), 0))

    rows = []
    for c in summary:
        pol = summary[c]["policies"]
        om = summary[c]["optimal_minus"]
        ratio = om["myopic_unbounded"]["std_ratio"]
        rows.append(
            [
                c.replace("_", " ")
                .replace("/rebate ", ", ")
                .replace("eight hours", "8-hour episodes")
                .replace("latency 1s", "latency 1 s"),
                *(
                    f"{num(pol[k]['executable']['value'], 2)} [{bracket(*pol[k]['executable']['ci95'], 2)}]"
                    for k in ("optimal", "myopic_unbounded", "avellaneda_stoikov")
                ),
                f"{num(ratio['value'], 2)} [{bracket(*ratio['ci95'], 2)}]",
                num(pol["optimal"]["fills"]["value"], 2),
            ]
        )
    table("partB", rows)

    rows_d = desc["markets"]
    put("modelSpread", num(desc["model_spread_median_of_markets"], 3))
    put("modelSpreadRounded", num(desc["model_spread_rounded_median_of_markets"], 3))
    put("crossedCleared", desc["crossed_levels_cleared"])
    put("bookSpread", num(desc["others_spread_median_of_markets"], 3))
    put("bookSpreadLow", num(min(r["others_spread_median"] for r in rows_d), 3))
    put("bookSpreadHigh", num(max(r["others_spread_median"] for r in rows_d), 3))
    put("ticksBehindLow", num(min(r["bid_ticks_behind_median"] for r in rows_d), 0))
    put("ticksBehindHigh", num(max(r["bid_ticks_behind_median"] for r in rows_d), 0))
    put("atTouch", num(100 * desc["share_at_or_inside_touch"], 1) + r"\%")
    put("atTouchMarkets", sum(r["share_at_or_inside_touch"] > 0 for r in rows_d))
    require(
        median(r["model_spread_median"] for r in rows_d) > 4 * desc["others_spread_median_of_markets"],
        "the model's spread is several times the books'",
    )
    figure_b(rows_d)


def figure_b(rows: list[dict[str, Any]]) -> None:
    rows = sorted(rows, key=lambda r: (r["tick"], r["others_spread_median"]))
    ys = range(len(rows))
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(7.2, 3.6), sharey=True, gridspec_kw={"width_ratios": [1.25, 1]}
    )
    for y, r in zip(ys, rows, strict=True):
        left.plot([r["others_spread_median"], r["model_spread_median"]], [y, y], color=GRID, lw=2, zorder=1)
    left.plot(
        [r["others_spread_median"] for r in rows],
        ys,
        "o",
        ms=5,
        color=ORANGE,
        label="captured book",
        zorder=2,
    )
    left.plot(
        [r["model_spread_median"] for r in rows],
        ys,
        "o",
        ms=5,
        color=BLUE,
        label="optimal quotes, q = 0",
        zorder=2,
    )
    left.set_xscale("log")
    left.set_xlim(5e-4, 0.1)
    left.set_title("median spread (dollars, log scale)", fontsize=10, color=INK, loc="left")
    figure.legend(fontsize=9, frameon=False, loc="upper center", ncol=2)
    right.barh(list(ys), [r["bid_ticks_behind_median"] for r in rows], height=0.6, color=BLUE)
    for y, r in zip(ys, rows, strict=True):
        right.text(
            r["bid_ticks_behind_median"] + 0.4,
            y,
            f"{r['bid_ticks_behind_median']:g}",
            va="center",
            fontsize=8,
            color=MUTED,
        )
    right.set_title("optimal bid: median ticks behind best bid", fontsize=10, color=INK, loc="left")
    left.set_yticks(list(ys), [f"tick {r['tick']:g}" for r in rows])
    left.invert_yaxis()
    for axis in (left, right):
        axis.grid(axis="x", color=GRID, lw=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.tick_params(labelsize=9, colors=MUTED)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(HERE / "figures" / "partB.pdf", metadata={"CreationDate": None})
    figure.savefig(HERE / "figures" / "partB.png", dpi=170)
    plt.close(figure)


# -- checks -----------------------------------------------------------------------------------------


def checks(planted: list[dict[str, Any]], first: dict[str, Any], speed: dict[str, Any], tests: int) -> None:
    put("tests", tests)
    put("planted", len(planted))
    put("noticed", sum(r["noticed"] for r in planted))
    require(not any(r["only_by_golden"] for r in planted), "none caught only by the golden hashes now")
    names = {r["error"] for r in planted}
    stages = first["stages"]
    require(sum(s["planted"] for s in stages) == len(planted), "the stages add up to the planted errors")
    for s, word in zip(stages, ("Engine", "Model", "Replay"), strict=True):
        require(all(k in names for k in s["got_through"]), "first-run misses are planted errors of the file")
        put(f"planted{word}", s["planted"])
        put(f"through{word}", len(s["got_through"]))
    put("throughAll", sum(len(s["got_through"]) for s in stages))
    by_file: dict[str, int] = {}
    for r in planted:
        by_file[r["file"]] = by_file.get(r["file"], 0) + 1
    put("plantedCpp", by_file["engine.hpp"] + by_file["quote.hpp"])
    m = speed["machine"]
    put("cpu", m["cpu"])
    put("memory", m["memory_gb"])
    put("eventsBench", speed["stream"]["events"])
    put("speedData", num(speed["cpp_market_data_only"]["events_per_second"] / 1e6, 1))
    put("speedCpp", num(speed["cpp_with_cpp_quoting"]["events_per_second"] / 1e6, 1))
    put("speedPy", speed["cpp_with_python_quoting"]["events_per_second"])
    put("speedRef", speed["reference_with_python_quoting"]["events_per_second"])
    put("equalMessages", speed["cpp_with_python_quoting"]["messages"])
    put("equalEvents", speed["cpp_with_python_quoting"]["events"])
    put("refEvents", speed["reference_with_python_quoting"]["events"])
    require(
        speed["cpp_with_python_quoting"]["equal_to_cpp_quoting"]
        and speed["reference_with_python_quoting"]["equal_to_cpp"],
        "the two strategies and the two engines agree",
    )
    golden = json.loads((ROOT / "tests" / "golden" / "golden.json").read_text())
    put("goldenRuns", len(golden))


def main() -> None:
    reproduction(load("hjb_study"), load("paper_reproduction"))
    synthetic(load("synthetic_study"))
    replay(
        load("replay_study"),
        load("replay_markets"),
        load("replay_adapter"),
        load("replay_describe"),
        load("replay_episodes"),
    )
    checks(load("mutations"), load("planted_first_runs"), load("throughput"), load("tests")["tests"])
    text = "% written by paper/make.py from results/*.json; do not edit\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())
    )
    (HERE / "results.tex").write_text(text)
    print(f"{len(macros)} macros, tables and figures written")


if __name__ == "__main__":
    main()
