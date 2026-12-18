"""Writes the numbers of README.md from results/*.json (no number in the README is typed by hand).

python bench/report.py     rewrites the part of README.md between the two "results" markers
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
START, END = "<!-- results: written by bench/report.py -->", "<!-- end of results -->"
START2, END2 = "<!-- reproduction: written by bench/report.py -->", "<!-- end of reproduction -->"
START3, END3 = "<!-- synthetic: written by bench/report.py -->", "<!-- end of synthetic -->"
START4, END4 = "<!-- replay: written by bench/report.py -->", "<!-- end of replay -->"
SHORT = {
    "optimal": "optimal",
    "myopic_unbounded": "myopic",
    "myopic_bounded": "myopic, bounded",
    "avellaneda_stoikov": "Avellaneda-Stoikov",
}
NAMES = {"mean": "mean PnL", "std": "std PnL", "abs_q": "mean abs q_T", "var5": "VaR 5%", "es5": "ES 5%"}
WHAT = {
    "F1a": "spread falls from t = 0 to t = 0.8",
    "F1b": "spread widens near settlement at p = 1/2",
    "F1c": "spread grows towards p = 1/2",
    "F1d": "spreads inside the paper's axis [0.0400, 0.0575]",
    "F2a": "skew > 0 below 1/2, < 0 above, at q = 0",
    "F2b": "skew falls with q",
    "F2c": "curves meet near the boundaries (range at p = 0.02, 0.98 below a tenth of that at 1/2)",
    "F2d": "skew inside [-0.015, 0.015]",
    "F2e": "abs skew at q = 0 grows towards the boundary",
    "F3a": "skew zero at q = 0 and falling in q",
    "F3b": "abs skew within the colour scale 0.03",
    "F3c": "abs skew at q = 50 has its minimum inside (0, 1)",
    "F4a": "Fig. 4 monotone, zero at q = 0, within 0.05",
    "F4b": "gamma acts mostly early",
    "F4c": "gamma_T acts mostly late, and also at t = 0",
}


def millions(x: float) -> str:
    return f"{x / 1e6:.1f} million"


def block() -> str:
    speed = json.loads((ROOT / "results" / "throughput.json").read_text())
    planted = json.loads((ROOT / "results" / "mutations.json").read_text())
    tests = json.loads((ROOT / "results" / "tests.json").read_text())["tests"]
    machine = speed["machine"]
    noticed = sum(r["noticed"] for r in planted)
    golden = sum(r["only_by_golden"] for r in planted)
    missed = [r for r in planted if not r["noticed"] and not r["only_by_golden"]]
    by_golden = [r for r in planted if r["only_by_golden"]]
    first = json.loads((ROOT / "results" / "planted_first_runs.json").read_text())["stages"]
    through = sum(len(s["got_through"]) for s in first)
    lines = [
        START,
        f"Measured on an {machine['cpu']} with {machine['memory_gb']} GB, one core, other programs running"
        f" ({speed['stream']['events']:,} synthetic events, tick {speed['stream']['tick'] / 1e6:g}):",
        "",
        "| run | events per second |",
        "|---|---|",
        f"| C++ venue, market data only | {millions(speed['cpp_market_data_only']['events_per_second'])} |",
        f"| C++ venue with the C++ quoting strategy | {millions(speed['cpp_with_cpp_quoting']['events_per_second'])} |",
        f"| C++ venue with the same strategy in Python | {speed['cpp_with_python_quoting']['events_per_second']:,} |",
        f"| Python reference with the Python strategy | {speed['reference_with_python_quoting']['events_per_second']:,} |",
        "",
        f"The Python strategy gives the same {speed['cpp_with_python_quoting']['messages']:,} messages as the C++"
        f" one on the first {speed['cpp_with_python_quoting']['events']:,} events, and the reference the same"
        f" bytes as the C++ engine on the first {speed['reference_with_python_quoting']['events']:,}.",
        "",
        f"{tests} tests. Of {len(planted)} errors planted one at a time in the C++ engine, the reference, the"
        f" shared rules, the data cut, the random generators, the benchmark strategy, the HJB model and solver,"
        f" the Monte Carlo of the paper, the synthetic books, the quoting wrapper, the lockstep and replay harnesses"
        f" and the capture adapter, {noticed} make the tests fail;"
        f" {golden} more are caught only by the stored hashes of the golden replays"
        + (f" ({', '.join(r['error'] for r in by_golden)})" if by_golden else "")
        + f"; {len(missed)} get through"
        + (f": {'; '.join(r['file'] + ', ' + r['error'] for r in missed)}." if missed else ".")
        + f" On their first runs {through} of them got through and were closed by new tests"
        " (`results/planted_first_runs.json`).",
        END,
    ]
    return "\n".join(lines)


def detail(st: dict, key: str) -> str:
    """The number a failed statement rests on."""
    v = st[key]
    if key == "F1d":
        return f": lowest {v['min']:.4f}"
    if key == "F2c":
        r = v["range_by_p"]
        return f": {max(r[0], r[-1]) / r[len(r) // 2]:.2f} of it"
    if key in ("F2d", "F3b", "F4a"):
        return f": largest {v['max_abs']:.3f}"
    return ""


def reproduction() -> str:
    study = json.loads((ROOT / "results" / "hjb_study.json").read_text())
    rep = json.loads((ROOT / "results" / "paper_reproduction.json").read_text())
    runs = rep["monte_carlo"]
    prim = runs["primary"]
    gaps = study["joint_gaps"]
    diverged = [lv["n_t"] for lv, r in zip(study["levels"], study["joint"], strict=True) if r["diverged"]]
    fig4 = rep["figure4_solves"]
    last_gap = study["latent_gaps"][str(study["n_t"])]
    lines = [
        START2,
        f"Grid chosen by the rule's convergence study, never by the paper's numbers: {study['n_t']} time steps,"
        f" {study['n_p']} price intervals, quote grid {study['chosen_quotes']:,}. The paper's fixed-point iteration"
        f" diverges at {' and '.join(map(str, diverged))} time steps (no contraction); no pair of finer levels met"
        f" the value tolerance {study['tolerances']['value']:g} (last gap {gaps[-1]['value']:.4f}, quotes"
        f" {gaps[-1]['quotes']:.0e}), so the finest level is used and that gap is the error estimate."
        f" Measured orders: {study['order_t']['value']:.2f} in the time step, {study['order_p']['value']:.2f}"
        f" in the price step (value at t = 0, p = 1/2, q = 0). The second route (log-odds grid, policy"
        f" iteration, exact maximisers) differs by {last_gap['value']:.0e} in that value and"
        f" {last_gap['quotes']:.0e} in the quotes. Figure 4 needs {fig4[-1]['n_t']} time steps: at"
        f" {fig4[0]['n_t']} the iteration diverges for gamma_T = 2e-3. One solve of Table 1 takes"
        f" {rep['solver']['seconds']:.0f} s.",
        "",
        "Table 2, 10,000 paths, seed 20261218; ours with its standard error; 'yes' if within"
        " 2 sqrt(2) standard errors of the paper (both are 10,000-path estimates):",
        "",
        "| policy | " + " | ".join(NAMES.values()) + " |",
        "|---|" + "---|" * len(NAMES),
    ]
    for policy, label in (("myopic", "baseline, paper"), ("optimal", "optimal, paper")):
        lines.append(
            f"| {label} | " + " | ".join(f"{prim['judged'][policy][k]['paper']:.2f}" for k in NAMES) + " |"
        )
        cells = [
            f"{v['ours']:.2f} ({v['se']:.2f}) {'yes' if v['reproduced'] else 'no'}"
            for v in (prim["judged"][policy][k] for k in NAMES)
        ]
        lines.append(f"| {label.split(',')[0]}, ours | " + " | ".join(cells) + " |")
    c = runs["variant_c_bounded_myopic"]["judged"]["myopic"]
    lines.append(
        "| baseline withdrawn at the bound, ours (post hoc) | "
        + " | ".join(
            f"{c[k]['ours']:.2f} ({c[k]['se']:.2f}) {'yes' if c[k]['reproduced'] else 'no'}" for k in NAMES
        )
        + " |"
    )
    a = prim["tables"]["avellaneda_stoikov"]
    lines.append(
        "| Avellaneda-Stoikov, ours | "
        + " | ".join(f"{a[k]['value']:.2f} ({a[k]['se']:.2f})" for k in NAMES)
        + " |"
    )
    d = prim["paired_optimal_minus_myopic"]
    n_rep = rep["reproduced_primary"]
    held = [k for k, v in rep["statements"].items() if v["holds"]]
    failed = [k for k, v in rep["statements"].items() if not v["holds"]]
    obj = prim["objective"]
    va = runs["variant_a_exact_quotes"]["judged"]["optimal"]
    vb = runs["variant_b_half_step"]["judged"]["optimal"]
    po = prim["judged"]["optimal"]
    lines += [
        "",
        f"Primary run: {n_rep} of 10 numbers reproduced. The optimal row matches, though all five of ours lie above"
        f" the paper's and only {sum(v['inside_our_interval'] for v in po.values())} of five pass the stricter test"
        " (the paper's number inside our 95% interval); with exact maximisers instead of the quote grid"
        f" {sum(v['reproduced'] for v in va.values())} of five match, with half the time step"
        f" {sum(v['reproduced'] for v in vb.values())} of five. The baseline row matches only in"
        f" its mean. Read as footnote 4 says (myopic quotes, no inventory bound), {prim['myopic_paths_beyond_Q']:,} of"
        " 10,000 baseline paths pass the bound, not 'very rarely'; with the quotes withdrawn at the bound (a variant"
        " added after seeing the primary run, and counted) all five baseline numbers match. Optimal minus baseline on"
        f" the same paths: mean {d['mean']['diff']:.2f} (95% interval {d['mean']['lo']:.2f} to {d['mean']['hi']:.2f}),"
        f" std {d['std']['diff']:.1f} ({d['std']['lo']:.1f} to {d['std']['hi']:.1f}). Table 2 was run"
        f" {rep['table2_variants_run']} ways (primary; exact maximisers; half time step; bounded baseline).",
        "",
        f"The solver's value at t = 0, p = 1/2, q = 0 is {prim['value_V0']:.3f}; the simulated objective of the"
        f" optimal policy is {obj['optimal']['mean']:.3f} ({obj['optimal']['se']:.3f}), of the baseline"
        f" {obj['myopic']['mean']:.2f}, of Avellaneda-Stoikov {obj['avellaneda_stoikov']['mean']:.2f}.",
        "",
        f"Figures: {len(held)} of {len(rep['statements'])} statements of the rule hold. Fail: "
        + "; ".join(f"{k} ({WHAT[k]}{detail(rep['statements'], k)})" for k in failed)
        + ".",
        END2,
    ]
    return "\n".join(lines)


def synthetic() -> str:
    """Part A of docs/replay-rule.md: the paper's flow on the engine, from the bridge to a book with queues."""
    st = json.loads((ROOT / "results" / "synthetic_study.json").read_text())
    worst = max(
        (abs(c["diff"]) / c["se"], name, key)
        for name, b in st["bridge"].items()
        if name != "passed"
        for key, c in b["checks"].items()
        if "within_3_se" in c
    )
    n_checks = sum(
        "within_3_se" in c
        for name, b in st["bridge"].items()
        if name != "passed"
        for c in b["checks"].values()
    )
    held = sum(
        bool(c.get("within_3_se"))
        for name, b in st["bridge"].items()
        if name != "passed"
        for c in b["checks"].values()
    )
    lines = [
        START3,
        f"{st['paths']:,} paths of the paper's model (Table 1, prices as in the Monte Carlo above), seed "
        f"{st['seed_prices']}; {st['seconds'] / 60:.0f} minutes on four cores. Bridge (engine with zero latency, "
        "optimistic queue, tick 0.000001, no fees, against the Monte Carlo on the same paths): "
        f"{held} of {n_checks} checks within 3 standard errors (largest {worst[0]:.1f} SE: {worst[2]}, {worst[1]}).",
        "",
        "Mean PnL with its standard error, std of PnL in brackets, mean fills per path of the optimal policy:",
        "",
        "| setup | fills | " + " | ".join(SHORT.values()) + " | optimal minus myopic, mean (95%) |",
        "|---|---|" + "---|" * len(SHORT) + "---|",
    ]
    for name, v in st["setups"].items():
        pol = v["policies"]
        cells = []
        for key in SHORT:
            t = pol[key]["table"]
            cells.append(f"{t['mean']['value']:.2f} ({t['mean']['se']:.2f}) [{t['std']['value']:.1f}]")
        d = v["optimal_minus"]["myopic_unbounded"]["mean_pnl"]
        lines.append(
            f"| {name} | {pol['optimal']['fills']['mean']:.1f} | "
            + " | ".join(cells)
            + f" | {d['diff']:.2f} ({d['lo']:.2f} to {d['hi']:.2f}) |"
        )
    a2 = st["setups"]["A2 pro rata"]["policies"]
    a0 = st["setups"]["A0 bridge"]["policies"]
    ratios = [
        v["policies"]["optimal"]["table"]["std"]["value"]
        / v["policies"]["myopic_unbounded"]["table"]["std"]["value"]
        for v in st["setups"].values()
    ]
    lines += [
        "",
        "A0' re-quotes after each fill instead of waiting for the next step; A1 rounds quotes away from the "
        "middle to the tick; A2 puts the others' 100 shares on each of ten levels per side, "
        "from one tick around p outwards, so that a quote waits behind the others at its price and is reached "
        "only by orders that sweep whole levels; A3 adds feed, order and cancel latency to A2 pro rata; A4 adds the "
        "taker fee 0.01 and a maker rebate of a quarter of it (no fee is ever paid: the quotes are post-only and part A "
        "does not unwind, so A4 measures the rebate). The paper's flow carries no information, so the book can only "
        "take fills away; adverse selection is not tested here. Behind the book the optimal policy earns "
        f"{a2['optimal']['table']['mean']['value']:.2f} instead of {a0['optimal']['table']['mean']['value']:.2f}, "
        "the myopic one "
        f"{a2['myopic_unbounded']['table']['mean']['value']:.2f} instead of "
        f"{a0['myopic_unbounded']['table']['mean']['value']:.2f}; the std of the optimal policy's PnL is "
        f"{min(ratios):.2f} to {max(ratios):.2f} of the myopic one's across the setups.",
        END3,
    ]
    return "\n".join(lines)


def _f(x: float) -> str:
    """Two decimals, never a negative zero."""
    text = f"{x:.2f}"
    return text.lstrip("-") if float(text) == 0 else text


def _ci(x: dict) -> str:
    lo, hi = x["ci95"]
    return f"{_f(x['value'])} ({_f(lo)} to {_f(hi)})"


def replay() -> str:
    """Part B of docs/replay-rule.md: captured books of one evening, markets chosen by the rule."""
    st = json.loads((ROOT / "results" / "replay_study.json").read_text())
    mk = json.loads((ROOT / "results" / "replay_markets.json").read_text())
    ad = json.loads((ROOT / "results" / "replay_adapter.json").read_text())["totals"]
    summary = st["summary"]
    n = st["markets"]
    failed = mk["failed_first_at"]
    ticks = [m["tick"] for m in mk["chosen"]]
    fees = sum(m["fee_rates"] != ["0"] for m in mk["chosen"])
    lines = [
        START4,
        f"Development capture of one evening, 16:00 to 24:00 UTC on 17 December 2026 (warm-up from 15:02). Of "
        f"{mk['markets_listed']:,} listed markets, {n} meet the rule's conditions (open, ending after the "
        "evening, book trusted for 90% of the window, at least 50 trades, one tick); the others failed first at: "
        + ", ".join(f"{k} {v:,}" for k, v in failed.items() if v)
        + f". Ticks: {ticks.count('0.01')} at 0.01, {ticks.count('0.001')} at 0.001; {fees} of the {n} charge a "
        f"taker fee. **{n} markets, {st['episodes_per_market']} one-hour episodes each, on one evening: a small "
        "sample**, and the intervals below (bootstrap over markets) are wide for that reason.",
        "",
        f"Adapter: {ad['events']:,} events, {ad['trades']:,} trades; "
        f"{ad.get('trades_reordered', 0):,} trades arrived after a book change of the same venue millisecond "
        f"and were put first; {ad.get('trades_late', 0):,} arrived after the facts of their millisecond "
        f"had gone out (sent at once, counted); {ad.get('time_raised', 0):,} facts had their time raised to keep the "
        f"clock monotone; {ad['gaps']:,} gaps (lost connection until the next book); "
        f"{ad.get('level_sizes_rounded', 0):,} level sizes and {ad.get('trade_sizes_rounded', 0):,} trade sizes "
        "rounded to the engine's lot of 0.01 share.",
        "",
        "Mean executable PnL per one-hour episode in dollars, 95% interval in brackets; std of episode PnL; "
        "verdict on the paper's claim against the myopic quoter (unbounded / bounded):",
        "",
        "| cell | "
        + " | ".join(SHORT.values())
        + " | std optimal / myopic | verdict | median fills (optimal) |",
        "|---|" + "---|" * len(SHORT) + "---|---|---|",
    ]
    for cell, v in summary.items():
        pol = v["policies"]
        means = " | ".join(
            f"{_ci(pol[k]['executable'])} [{pol[k]['std_executable']['value']:.2f}]" for k in SHORT
        )
        om = v["optimal_minus"]
        ratio = om["myopic_unbounded"]["std_ratio"]
        rtext = _ci(ratio) if ratio["value"] is not None and ratio["ci95"] is not None else "none"
        verdict = f"{om['myopic_unbounded']['verdict']} / {om['myopic_bounded']['verdict']}"
        lines.append(f"| {cell} | {means} | {rtext} | {verdict} | {pol['optimal']['median_fills']:g} |")
    primary = [c for c in summary if "/" in c]
    first = summary[primary[0]]["policies"]["optimal"]
    fills = [summary[c]["policies"]["optimal"]["fills"]["value"] for c in primary]
    lines[1:1] = [
        f"**First: the policies hardly trade.** The optimal policy's median number of fills per one-hour "
        f"episode is {first['median_fills']:g} in every primary cell (mean {min(fills):.2f} to {max(fills):.2f}); "
        "the other policies trade as little. What follows is therefore mostly the PnL of not trading, and "
        "the queue model and the rebate hardly matter.",
        "",
    ]
    verdicts = [
        summary[c]["optimal_minus"][o]["verdict"]
        for c in primary
        for o in ("myopic_unbounded", "myopic_bounded")
    ]
    lines += [
        "",
        f"Primary cells (queue model / maker rebate): {verdicts.count('kept')} of {len(verdicts)} verdicts "
        f"'kept', {verdicts.count('lost')} 'lost', {verdicts.count('not decided')} 'not decided'. Latency 100 ms "
        "each way in the primary cells; the last four rows are the rule's sensitivity runs at pro rata, no "
        "rebate (latency 0 and 1 s, quotes rounded to the nearest tick, one eight-hour episode per market).",
    ]
    window_trades = sum(m["trades"] for m in mk["chosen"])
    hours = n * st["episodes_per_market"]
    syn = json.loads((ROOT / "results" / "synthetic_study.json").read_text())
    fills_a0 = syn["setups"]["A0 bridge"]["policies"]["optimal"]["fills"]["mean"]
    episodes = json.loads((ROOT / "results" / "replay_episodes.json").read_text())
    cell = primary[0]
    opt = {
        (e["market"], e["episode"]): e["executable"]
        for e in episodes
        if e["cell"] == cell and e["policy"] == "optimal"
    }
    myo = {
        (e["market"], e["episode"]): e["executable"]
        for e in episodes
        if e["cell"] == cell and e["policy"] == "myopic_unbounded"
    }
    same = sum(opt[k] == myo[k] for k in opt)
    lines += [
        "",
        f"The comparison is nearly empty: in the cell {cell} the optimal and the unbounded myopic quoter end {same} of "
        f"{len(opt)} episodes with exactly the same PnL, so the ratio of standard deviations rests on the remaining "
        "few, and the upper end of its interval (1.00) comes from resamples that contain only markets where the two "
        f"coincide. With {n} markets the percentile bootstrap over markets is likely to give intervals that are too narrow.",
    ]
    desc_path = ROOT / "results" / "replay_describe.json"
    if desc_path.exists():
        desc = json.loads(desc_path.read_text())
        rows = desc["markets"]
        lines += [
            "",
            "Why, measured after the primary run (rule, Changes 3 and 4; no PnL): once a second, the optimal "
            "quotes at zero inventory against the best prices of the others. Before rounding, the model quotes a "
            f"median spread of {desc['model_spread_median_of_markets']:.3f} (median over markets; "
            f"{desc['model_spread_rounded_median_of_markets']:.3f} after rounding away from the middle), the captured "
            f"books {desc['others_spread_median_of_markets']:.3f} (per market "
            f"{min(r['others_spread_median'] for r in rows):.3f} to {max(r['others_spread_median'] for r in rows):.3f}); "
            f"the rounded bid sits a median of {min(r['bid_ticks_behind_median'] for r in rows):g} to "
            f"{max(r['bid_ticks_behind_median'] for r in rows):g} ticks behind the best bid, and at least one "
            f"quote is at or inside the best prices {100 * desc['share_at_or_inside_touch']:.1f}% of the time "
            f"(in {sum(r['share_at_or_inside_touch'] > 0 for r in rows)} of the {len(rows)} markets at all). From "
            f"counts already reported: the {n} markets print {window_trades:,} trades in {hours} market-hours, about "
            f"{window_trades / hours:.0f} an hour of any size at any price, while in the paper's model the optimal "
            f"policy alone is filled {fills_a0:.1f} times an hour. Table 1 of the paper describes a market with a "
            "wider optimal spread and more activity than these books show.",
        ]
    lines.append(END4)
    return "\n".join(lines)


def main() -> None:
    text = README.read_text()
    before, rest = text.split(START)
    _, after = rest.split(END)
    text = before + block() + after
    if START2 in text:
        before, rest = text.split(START2)
        _, after = rest.split(END2)
        text = before + reproduction() + after
    for start, end, make in ((START3, END3, synthetic), (START4, END4, replay)):
        if start in text and (ROOT / "results" / f"{make.__name__}_study.json").exists():
            before, rest = text.split(start)
            _, after = rest.split(end)
            text = before + make() + after
    README.write_text(text)


if __name__ == "__main__":
    main()
