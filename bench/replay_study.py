"""Part B of docs/replay-rule.md: the four policies on the development capture.

python bench/replay_study.py survey   # choice of markets (section 4.2) -> results/replay_markets.json
python bench/replay_study.py extract  # engine events of the chosen tokens -> data/derived/queuesim/
python bench/replay_study.py run      # the runs of section 4.7 -> results/replay_study.json
python bench/replay_study.py describe # where the model's quotes sit in the captured books (Changes 3)

Reads only sealed segments of the development period (2026-12-17 15:02 to 24:00 UTC) through
`queuesim.capture`, which refuses anything after the cut. The extracted events stay outside the
repository (venue data).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent.parent
RAW = PROJECT / "data" / "raw"
DERIVED = PROJECT / "data" / "derived" / "queuesim"
MARKETS = ROOT / "results" / "replay_markets.json"

PERIOD_START = datetime(2026, 12, 17, 15, 2, tzinfo=UTC)
WINDOW_START = datetime(2026, 12, 17, 16, 0, tzinfo=UTC)
WINDOW_END = datetime(2026, 12, 18, 0, 0, tzinfo=UTC)
NOT_RESOLVED_BEFORE = "2026-12-18T00:00:00Z"
MIN_TRUSTED = 0.90
MIN_TRADES = 50


def survey() -> None:
    from queuesim.capture import Survey, run

    began = time.monotonic()
    s = Survey(WINDOW_START, WINDOW_END)
    run(s, RAW, WINDOW_END)
    s.close()
    window_ns = (WINDOW_END - WINDOW_START).total_seconds() * 1e9
    chosen, failed = [], {}
    reasons = ("listing", "end date", "trusted time", "trades", "tick")
    for market, entry in sorted(s.listed.items()):
        token = entry.tokens[0]
        why = None
        if not entry.accepting_and_open:
            why = "listing"
        elif min(entry.end_dates) < NOT_RESOLVED_BEFORE:
            why = "end date"
        elif s.trusted_ns.get(token, 0) < MIN_TRUSTED * window_ns:
            why = "trusted time"
        elif s.trades_in_window.get(token, 0) < MIN_TRADES:
            why = "trades"
        elif len(entry.ticks) != 1:
            why = "tick"
        if why is None:
            chosen.append(
                {
                    "market": market,
                    "token": token,
                    "question": entry.question,
                    "tick": next(iter(entry.ticks)),
                    "fee_rates": sorted(entry.fee_rates),
                    "end_dates": sorted(entry.end_dates),
                    "trades": s.trades_in_window.get(token, 0),
                    "trusted": s.trusted_ns.get(token, 0) / window_ns,
                }
            )
        else:
            failed[why] = failed.get(why, 0) + 1
    record = {
        "rule": "docs/replay-rule.md, section 4.2",
        "window": [WINDOW_START.isoformat(), WINDOW_END.isoformat()],
        "markets_listed": len(s.listed),
        "chosen": chosen,
        "failed_first_at": {r: failed.get(r, 0) for r in reasons},
        "checker": {k: v for k, v in sorted(s.counts.items()) if not k.startswith("changes_skipped")},
        "seconds": time.monotonic() - began,
    }
    MARKETS.write_text(json.dumps(record, indent=1) + "\n")
    print(f"{len(chosen)} markets chosen of {len(s.listed)}; failed first at {record['failed_first_at']}")


def tick_of(text: str) -> int:
    """'0.01' -> 10,000 millionths, exactly."""
    from fractions import Fraction

    tick = Fraction(text) * 1_000_000
    if tick.denominator != 1:
        raise ValueError(f"tick {text}")
    return int(tick)


def extract() -> None:
    import numpy as np

    from queuesim.adapter import Adapter
    from queuesim.capture import Feed, run

    began = time.monotonic()
    chosen = json.loads(MARKETS.read_text())["chosen"]
    adapters = {c["token"]: Adapter(tick_of(c["tick"])) for c in chosen}
    feed = Feed(adapters)
    run(feed, RAW, WINDOW_END)
    DERIVED.mkdir(parents=True, exist_ok=True)
    report = {}
    for k, c in enumerate(chosen):
        a = adapters[c["token"]]
        a.finish()
        gaps = [(s, e if e != -1 else ns(WINDOW_END)) for s, e in a.gaps]
        np.savez_compressed(
            DERIVED / f"market{k:02d}.npz",
            events=np.asarray(a.events, dtype=np.int64).reshape(-1, 5),
            gaps=np.asarray(gaps, dtype=np.int64).reshape(-1, 2),
        )
        report[f"market{k:02d}"] = {
            "token": c["token"],
            "events": len(a.events),
            "gaps": len(gaps),
            **a.counts,
        }
    totals: dict[str, int] = {}
    for row in report.values():
        for key, value in row.items():
            if isinstance(value, int):
                totals[key] = totals.get(key, 0) + value
    out = {
        "rule": "docs/replay-rule.md, section 4.3",
        "markets": report,
        "totals": totals,
        "seconds": time.monotonic() - began,
    }
    (ROOT / "results" / "replay_adapter.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(totals))


def ns(moment: datetime) -> int:
    return int(moment.timestamp()) * 1_000_000_000


HOUR = 3_600 * 1_000_000_000
TAIL = 10 * 1_000_000_000
LATENCY = 100_000_000
WORKERS = 4
RESAMPLES = 10_000
BOOT_SEED = 20261218
QUEUES = {"pessimistic": 0, "pro_rata": 1, "optimistic": 2}
REBATES = {"rebate_0": 0, "rebate_0.25": 250_000}
PRIMARY = [f"{q}/{r}" for q in QUEUES for r in REBATES]
SENSITIVITY = ["latency_0", "latency_1s", "nearest_tick", "eight_hours"]
MEASURES = (
    "executable",
    "marked",
    "spread",
    "inventory",
    "rebates",
    "unwinding",
    "fills",
    "volume",
    "q_T",
    "left_over",
)


def fee_of(rates: list[str]) -> int:
    from fractions import Fraction

    if len(rates) != 1:
        raise ValueError(f"fee rate changed in the period: {rates}")
    fee = Fraction(rates[0]) * 1_000_000
    if fee.denominator != 1:
        raise ValueError(f"fee {rates}")
    return int(fee)


_solution = None


def _market_job(k: int) -> tuple[list[dict[str, object]], float]:
    import numpy as np

    from queuesim.adapter import cut_episode
    from queuesim.hjb import solve
    from queuesim.model import Params
    from queuesim.quoting import policies
    from queuesim.replay import run_episode
    from queuesim.spec import Config

    global _solution
    if _solution is None:
        _solution = solve(Params(), 2000, 800, quotes=10**5)
    sol = _solution
    began = time.monotonic()
    market = json.loads(MARKETS.read_text())["chosen"][k]
    data = np.load(DERIVED / f"market{k:02d}.npz")
    events = [tuple(int(x) for x in e) for e in data["events"]]
    gaps = [(int(a), int(b)) for a, b in data["gaps"]]
    tick, fee = tick_of(market["tick"]), fee_of(market["fee_rates"])
    cut = ns(WINDOW_END)

    def config(queue: int, rebate: int, latency: int) -> Config:
        return Config(
            tick=tick,
            feed_latency=latency,
            order_latency=latency,
            cancel_latency=latency,
            queue_model=queue,
            fee_rate=fee,
            rebate_rate=rebate,
        )

    runs: list[tuple[str, int, int, Config, bool]] = []  # cell, episode, horizon, config, away
    for e in range(8):
        for qn, q in QUEUES.items():
            for rn, r in REBATES.items():
                runs.append((f"{qn}/{rn}", e, HOUR, config(q, r, LATENCY), True))
        runs.append(("latency_0", e, HOUR, config(1, 0, 0), True))
        runs.append(("latency_1s", e, HOUR, config(1, 0, 1_000_000_000), True))
        runs.append(("nearest_tick", e, HOUR, config(1, 0, LATENCY), False))
    runs.append(("eight_hours", 0, 8 * HOUR, config(1, 0, LATENCY), True))
    rows: list[dict[str, object]] = []
    episodes = {}
    for cell, e, horizon, cfg, away in runs:
        start = ns(WINDOW_START) + e * HOUR
        end = start + horizon
        key = (e, horizon)
        if key not in episodes:
            episodes[key] = cut_episode(events, gaps, start, end, min(TAIL, cut - end))
        for pol in policies(sol):
            r = run_episode(episodes[key], pol, sol, cfg, horizon, away)
            row: dict[str, object] = {"market": k, "episode": e, "cell": cell, "policy": pol.name}
            for m in MEASURES:
                row[m] = getattr(r, m)
            row["markouts"] = {
                str(h): [sum(v * w for v, w in rs), sum(w for _, w in rs), len(rs)]
                for h, rs in r.markouts.items()
            }
            row["counts"] = dict(r.counts)
            rows.append(row)
    return rows, time.monotonic() - began


def _boot_indices(n_markets: int):  # type: ignore[no-untyped-def]
    import numpy as np

    rng = np.random.default_rng(BOOT_SEED)
    return rng.integers(0, n_markets, size=(RESAMPLES, n_markets))


def _interval(draws) -> list[float]:  # type: ignore[no-untyped-def]
    import numpy as np

    lo, hi = np.quantile(draws, [0.025, 0.975])
    return [float(lo), float(hi)]


def summarize(rows: list[dict[str, object]], n_markets: int) -> dict[str, object]:
    """Means over market-episodes, intervals by resampling whole markets (rule, section 4.6)."""
    import numpy as np

    idx = _boot_indices(n_markets)
    cells = sorted({str(r["cell"]) for r in rows}, key=lambda c: (c not in PRIMARY, c))
    names = ["optimal", "myopic_unbounded", "myopic_bounded", "avellaneda_stoikov"]
    out: dict[str, object] = {}
    for cell in cells:
        by: dict[str, dict[int, list[dict[str, object]]]] = {
            n: {m: [] for m in range(n_markets)} for n in names
        }
        for r in rows:
            if r["cell"] == cell:
                by[str(r["policy"])][int(r["market"])].append(r)  # type: ignore[call-overload]

        def per_market(name: str, f, by=by) -> tuple:  # type: ignore[no-untyped-def,type-arg]
            """Per market: sum, sum of squares, count of f over its episodes."""
            s = np.array([sum(f(r) for r in by[name][m]) for m in range(n_markets)], dtype=float)
            s2 = np.array([sum(f(r) ** 2 for r in by[name][m]) for m in range(n_markets)], dtype=float)
            c = np.array([len(by[name][m]) for m in range(n_markets)], dtype=float)
            return s, s2, c

        def mean_ci(s, c) -> dict[str, object]:  # type: ignore[no-untyped-def]
            point = float(s.sum() / c.sum())
            draws = s[idx].sum(axis=1) / c[idx].sum(axis=1)
            return {"value": point, "ci95": _interval(draws)}

        def std_parts(s, s2, c):  # type: ignore[no-untyped-def]
            n = c.sum(axis=-1)
            return np.sqrt(np.maximum(s2.sum(axis=-1) - s.sum(axis=-1) ** 2 / n, 0.0) / (n - 1))

        policies_out: dict[str, object] = {}
        for name in names:
            entry: dict[str, object] = {"episodes": int(sum(len(v) for v in by[name].values()))}
            for m in MEASURES:
                s, _, c = per_market(name, lambda r, m=m: float(r[m]))  # type: ignore[misc]
                entry[m] = mean_ci(s, c)
            s, _, c = per_market(name, lambda r: abs(float(r["q_T"])))  # type: ignore[arg-type]
            entry["abs_q_T"] = mean_ci(s, c)
            s, s2, c = per_market(name, lambda r: float(r["executable"]))  # type: ignore[arg-type]
            entry["std_executable"] = {
                "value": float(std_parts(s, s2, c)),
                "ci95": _interval(std_parts(s[idx], s2[idx], c[idx])),
            }
            fills = [int(r["fills"]) for v in by[name].values() for r in v]  # type: ignore[call-overload]
            entry["median_fills"] = float(np.median(fills)) if fills else 0.0
            marks = {}
            for h in ("1", "10", "60", "300"):
                num = np.array([sum(r["markouts"][h][0] for r in by[name][m]) for m in range(n_markets)])  # type: ignore[index]
                den = np.array([sum(r["markouts"][h][1] for r in by[name][m]) for m in range(n_markets)])  # type: ignore[index]
                if den.sum() == 0:
                    marks[h] = None
                    continue
                with np.errstate(invalid="ignore", divide="ignore"):
                    draws = num[idx].sum(axis=1) / den[idx].sum(axis=1)
                draws = draws[np.isfinite(draws)]
                marks[h] = {
                    "per_share": float(num.sum() / den.sum()),
                    "ci95": _interval(draws),
                    "shares": float(den.sum()),
                }
            entry["markouts"] = marks
            counts: dict[str, int] = {}
            for v in by[name].values():
                for r in v:
                    for key, value in r["counts"].items():  # type: ignore[attr-defined]
                        counts[key] = counts.get(key, 0) + value
            entry["counts"] = counts
            policies_out[name] = entry
        paired: dict[str, object] = {}
        for other in names[1:]:
            s = np.zeros(n_markets)
            c = np.zeros(n_markets)
            for m in range(n_markets):
                a = sorted(by["optimal"][m], key=lambda r: int(r["episode"]))  # type: ignore[call-overload]
                b = sorted(by[other][m], key=lambda r: int(r["episode"]))  # type: ignore[call-overload]
                s[m] = sum(float(x["executable"]) - float(y["executable"]) for x, y in zip(a, b, strict=True))  # type: ignore[arg-type]
                c[m] = len(a)
            mean = mean_ci(s, c)
            so, so2, co = per_market("optimal", lambda r: float(r["executable"]))  # type: ignore[arg-type]
            sx, sx2, cx = per_market(other, lambda r: float(r["executable"]))  # type: ignore[arg-type]
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio_draws = std_parts(so[idx], so2[idx], co[idx]) / std_parts(sx[idx], sx2[idx], cx[idx])
            ratio_draws = ratio_draws[np.isfinite(ratio_draws)]
            sd_x = float(std_parts(sx, sx2, cx))
            ratio = {
                "value": float(std_parts(so, so2, co)) / sd_x if sd_x > 0 else None,
                "ci95": _interval(ratio_draws) if len(ratio_draws) else None,
            }
            # Rule, section 4.6: kept if the mean difference's interval reaches 0 or lies above it and the
            # std ratio's interval lies below 1; lost if the first lies below 0 or the second above 1.
            verdict = "not decided"
            _, hi = mean["ci95"]  # type: ignore[misc]
            r_lo, r_hi = ratio["ci95"] if ratio["ci95"] is not None else (None, None)  # type: ignore[misc]
            if hi < 0 or (r_lo is not None and r_lo > 1):
                verdict = "lost"
            elif r_hi is not None and r_hi < 1:
                verdict = "kept"
            paired[other] = {"mean_executable_difference": mean, "std_ratio": ratio, "verdict": verdict}
        out[cell] = {"policies": policies_out, "optimal_minus": paired}
    return out


def run_study() -> None:
    from concurrent.futures import ProcessPoolExecutor

    began = time.monotonic()
    chosen = json.loads(MARKETS.read_text())["chosen"]
    n = len(chosen)
    rows: list[dict[str, object]] = []
    seconds = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for k, (part, sec) in enumerate(pool.map(_market_job, range(n))):
            rows += part
            seconds[k] = sec
            print(f"market {k}: {sec:.0f} s", flush=True)
    (ROOT / "results" / "replay_episodes.json").write_text(json.dumps(rows) + "\n")
    record = {
        "rule": "docs/replay-rule.md, part B",
        "markets": n,
        "episodes_per_market": 8,
        "cells": PRIMARY + SENSITIVITY,
        "latency_ns": LATENCY,
        "summary": summarize(rows, n),
        "seconds": time.monotonic() - began,
        "seconds_per_market": seconds,
    }
    (ROOT / "results" / "replay_study.json").write_text(json.dumps(record, indent=1) + "\n")
    print("done", f"{record['seconds']:.0f} s")


def describe() -> None:
    """Descriptive, added after the primary run (rule, Changes 3): once a second in the window, where the
    optimal policy's quotes at q = 0, rounded away from the middle, sit against the best prices of the
    others' book. No PnL is computed here."""
    import numpy as np

    from queuesim.hjb import solve
    from queuesim.model import Params
    from queuesim.period import before_cut
    from queuesim.quoting import policies
    from queuesim.replay import MAX_SPREAD
    from queuesim.spec import ASK, BID, LEVEL, ONE

    sol = solve(Params(), 2000, 800, quotes=10**5)
    optimal = policies(sol)[0]
    n_t = len(sol.t) - 1
    chosen = json.loads(MARKETS.read_text())["chosen"]
    start = ns(WINDOW_START)
    rows = []
    for k, market in enumerate(chosen):
        tick = tick_of(market["tick"])
        data = np.load(DERIVED / f"market{k:02d}.npz")
        events = data["events"]
        if len(events) and not before_cut(int(events[-1][0])):
            raise SystemExit("extracted events reach past the cut")
        gaps = [(int(a), int(b)) for a, b in data["gaps"]]
        book: dict[tuple[int, int], int] = {}
        cleared = 0  # opposite levels removed because a newer level crossed them (engine rule L)
        samples = []  # (second of the window, best bid, best ask)
        i = 0
        for sec in range(8 * 3_600):
            now = start + sec * 1_000_000_000
            while i < len(events) and events[i][0] <= now:
                _, kind, side, price, size = (int(x) for x in events[i])
                i += 1
                if kind == LEVEL:
                    if size:
                        book[(side, price)] = size
                        crossed = [
                            key
                            for key in book
                            if key[0] != side and (key[1] <= price if side == BID else key[1] >= price)
                        ]
                        for key in crossed:
                            del book[key]
                        cleared += len(crossed)
                    else:
                        book.pop((side, price), None)
                else:
                    left = book.get((1 - side, price), 0) - size
                    if left > 0:
                        book[(1 - side, price)] = left
                    else:
                        book.pop((1 - side, price), None)
            if any(a <= now <= b for a, b in gaps):
                continue
            bids = [p for s, p in book if s == BID]
            asks = [p for s, p in book if s == ASK]
            if bids and asks and min(asks) - max(bids) <= MAX_SPREAD:
                samples.append((sec, max(bids), min(asks)))
        arr = np.array(samples, dtype=np.int64)
        sec, b, a = arr[:, 0], arr[:, 1], arr[:, 2]
        mid = (b + a) / 2 / ONE
        p = np.clip(mid, sol.params.p_min, sol.params.p_max)
        qb = np.empty(len(arr))
        qa = np.empty(len(arr))
        for second in np.unique(sec % 3_600):
            at = (sec % 3_600) == second
            tt = float(second) / 3_600
            x, y = optimal.quote(tt * n_t, tt, p[at], np.zeros(int(at.sum())))
            qb[at], qa[at] = x, y
        rb = np.floor(qb * ONE / tick + 1e-9).astype(np.int64) * tick  # rounded away from the middle
        ra = np.ceil(qa * ONE / tick - 1e-9).astype(np.int64) * tick
        rows.append(
            {
                "market": k,
                "tick": tick / ONE,
                "seconds": len(arr),
                "others_spread_median": float(np.median(a - b)) / ONE,
                "model_spread_median": float(np.median(qa - qb)),
                "bid_ticks_behind_median": float(np.median((b - rb) / tick)),
                "ask_ticks_behind_median": float(np.median((ra - a) / tick)),
                "share_at_or_inside_touch": float(np.mean((rb >= b) | (ra <= a))),
                "crossed_levels_cleared": cleared,
                "model_spread_rounded_median": float(np.median(ra - rb)) / ONE,
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    seconds = sum(r["seconds"] for r in rows)
    out = {
        "rule": "docs/replay-rule.md, Changes 3 and 4 (descriptive, after the primary run)",
        "markets": rows,
        "share_at_or_inside_touch": sum(r["share_at_or_inside_touch"] * r["seconds"] for r in rows) / seconds,
        "others_spread_median_of_markets": float(np.median([r["others_spread_median"] for r in rows])),
        "model_spread_median_of_markets": float(np.median([r["model_spread_median"] for r in rows])),
        "model_spread_rounded_median_of_markets": float(
            np.median([r["model_spread_rounded_median"] for r in rows])
        ),
        "crossed_levels_cleared": sum(r["crossed_levels_cleared"] for r in rows),
    }
    (ROOT / "results" / "replay_describe.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    {"survey": survey, "extract": extract, "run": run_study, "describe": describe}[sys.argv[1]]()
