"""The statistics and the reading of the advantage in bench/replay_study.py, on invented rows."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import replay_study  # noqa: E402

NAMES = ["optimal", "myopic_unbounded", "myopic_bounded", "avellaneda_stoikov"]


def rows(offset: float, scale: float, markets: int = 12, seed: int = 0) -> list[dict[str, object]]:
    """Invented episode PnLs: the others 1 + z, the optimal policy 1 + offset + scale z, with z centred
    exactly. So the mean difference is `offset` and the ratio of stds `scale` in every resample."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 3.0, (markets, 8))
    z -= z.mean()
    out = []
    for m in range(markets):
        for e in range(8):
            for name in NAMES:
                x = 1.0 + offset + scale * z[m, e] if name == "optimal" else 1.0 + z[m, e]
                row: dict[str, object] = {
                    "market": m,
                    "episode": e,
                    "cell": "pro_rata/rebate_0",
                    "policy": name,
                }
                for key in replay_study.MEASURES:
                    row[key] = 0.0
                row["executable"] = float(x)
                row["fills"] = 3
                row["markouts"] = {h: [0.01 * x, 1.0, 1] for h in ("1", "10", "60", "300")}
                row["counts"] = {"fills": 3}
                out.append(row)
    return out


def verdicts(r: list[dict[str, object]], markets: int = 12) -> dict[str, str]:
    summary = replay_study.summarize(r, markets)["pro_rata/rebate_0"]
    return {k: v["verdict"] for k, v in summary["optimal_minus"].items()}  # type: ignore[index]


def test_same_mean_and_much_less_risk_is_kept() -> None:
    assert set(verdicts(rows(0.0, 0.2)).values()) == {"kept"}
    assert set(verdicts(rows(0.5, 0.2)).values()) == {"kept"}


def test_a_clearly_lower_mean_is_lost() -> None:
    assert set(verdicts(rows(-4.0, 0.2)).values()) == {"lost"}


def test_more_risk_is_lost_and_equal_risk_is_not_decided() -> None:
    assert set(verdicts(rows(0.0, 5.0)).values()) == {"lost"}
    assert set(verdicts(rows(0.0, 1.0)).values()) == {"not decided"}


def test_means_and_intervals_are_over_episodes_and_markets() -> None:
    r = rows(1.0, 0.3)
    s = replay_study.summarize(r, 12)["pro_rata/rebate_0"]["policies"]["optimal"]  # type: ignore[index]
    values = [float(x["executable"]) for x in r if x["policy"] == "optimal"]  # type: ignore[arg-type]
    assert abs(s["executable"]["value"] - np.mean(values)) < 1e-12
    assert abs(s["std_executable"]["value"] - np.std(values, ddof=1)) < 1e-9
    lo, hi = s["executable"]["ci95"]
    assert lo < np.mean(values) < hi and hi - lo < 1.5
    assert s["episodes"] == 96 and s["median_fills"] == 3
