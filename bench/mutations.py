"""Plants errors in a copy of the code and checks that the tests notice.

python bench/mutations.py results/mutations.json [engine.hpp reference.py ...]

Each error is planted alone in a fresh copy (C++ errors are compiled into that copy's module). The
tests run first without the golden replays; an error that gets through is then tried against the
golden replays alone, so the table says which errors only the stored hashes catch. The number of tests
that pass without any planted error goes to results/tests.json. With file names, only their errors
are planted and nothing is written.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKERS = 4
LIMIT = 300  # seconds; the tests take about 10 alone
H = "engine.hpp"
ERRORS = [
    # fees
    (H, "(exact + step - 1) / step", "exact / step", "fee rounded down"),
    (H, "* (ONE - price) * size;", "* size;", "fee not falling towards 1"),
    (H, "taker_fee(rate, price, size) / ONE);", "taker_fee(rate, price, size) / (ONE / 2));", "rebate doubled"),
    (H, "acc_.cash += rebate - paid;", "acc_.cash += rebate + paid;", "maker pays with the wrong sign"),
    (H, "acc_.others_cash += paid - fee_of_taker;", "acc_.others_cash += paid;", "taker on the other side pays no fee"),
    (H, "acc_.cash -= paid + fee_of_taker;", "acc_.cash -= paid;", "our taker fee not charged"),
    (H, "{FILL, o.id, price, size, net_fee, maker ? 1 : 0}", "{FILL, o.id, price, size, net_fee, maker ? 0 : 1}", "maker and taker swapped in reports"),
    # queue models
    (H, "o.ahead = std::min(o.ahead, size);", "o.ahead = std::max<std::int64_t>(0, o.ahead - gone);", "pessimistic acts as optimistic"),
    (H, "static_cast<i128>(o.ahead) * gone / old)", "(static_cast<i128>(o.ahead) * gone + old - 1) / old)", "pro rata rounded in our favour"),
    (H, "o.ahead = std::max<std::int64_t>(0, o.ahead - gone);", "o.ahead = std::max<std::int64_t>(0, o.ahead - gone / 2);", "optimistic counts half the cancels"),
    (H, "if (size < old) {", "if (size > old) {", "growth taken for cancels"),
    (H, "o.ahead = at(side, price);", "o.ahead = 0;", "new order jumps the queue"),
    # book
    (H, "if (b == 0 || !at_least_as_good(side, b, price)) b = price;", "if (b == 0) b = price;", "better level does not become best"),
    (H, "for (std::size_t i = index(price) + 1; i < levels_; ++i)", "for (std::size_t i = index(price) + 2; i < levels_; ++i)", "next ask skips a level"),
    (H, "for (std::size_t i = index(price); i-- > 1;)", "for (std::size_t i = index(price) - 1; i-- > 1;)", "next bid skips a level"),
    (H, "while (best(other) != 0 && at_least_as_good(e.side, e.price, best(other)))", "while (false)", "newer level does not clear crossed ones"),
    # trades
    (H, "set_depth(passive, e.price, left > 0 ? left : 0);", "set_depth(passive, e.price, at(passive, e.price));", "trade leaves the level as it was"),
    (H, "const std::int64_t passive = 1 - e.side;", "const std::int64_t passive = e.side;", "trade hits the aggressor's side"),
    (H, "const std::int64_t in_front = o.price == e.price ? o.ahead : 0;", "const std::int64_t in_front = o.ahead;", "queue counted at better prices"),
    (H, "std::max<std::int64_t>(0, e.size - in_front - taken));", "std::max<std::int64_t>(0, e.size - in_front));", "own orders share no trade"),
    (H, "o.ahead = std::max<std::int64_t>(0, o.ahead - e.size);", "o.ahead = o.ahead;", "trade does not move the queue"),
    # crossing
    (H, "std::max<std::int64_t>(0, crossing - taken));", "std::max<std::int64_t>(0, crossing));", "crossing depth used twice"),
    (H, "                    o.remaining = 0;\n", "", "crossed order keeps resting"),
    (H, "for (std::size_t i = 1; i <= index(price) && i < levels_; ++i) sum += d[i];", "for (std::size_t i = 1; i < index(price) && i < levels_; ++i) sum += d[i];", "crossing depth misses the touching level"),
    # arrivals
    (H, "if (ids_.contains(id)) return DUPLICATE_ID;", "", "ids may repeat"),
    (H, "        ids_.insert(id);\n", "        if (reason == 0) ids_.insert(id);\n", "refused ids may be used again"),
    (H, "if (o.side == 1 - side && at_least_as_good(side, price, o.price)) return SELF_CROSS;", "if (o.side == side && at_least_as_good(side, price, o.price)) return SELF_CROSS;", "self-cross checked on the wrong side"),
    (H, "if (post_only && b != 0 && at_least_as_good(side, price, b)) return WOULD_TAKE;", "", "post-only ignored"),
    (H, "if (price <= 0 || price >= ONE || price % c_.tick != 0) return BAD_PRICE;", "if (price <= 0 || price >= ONE) return BAD_PRICE;", "orders off the tick accepted"),
    (H, "set_depth(other, level, at(other, level) - take);", "set_depth(other, level, at(other, level) - take / 2);", "taking leaves half the size"),
    (H, "if (o.remaining > 0) send(time, origin, part, {CANCELED, id, o.remaining, TOOK, 0, 0});", "if (o.remaining > 0) orders_.push_back(o);", "rest of a crossing order rests"),
    (H, "orders_.erase(orders_.begin() + static_cast<std::ptrdiff_t>(i));", "", "cancelled order keeps resting"),
    (H, "return side == BID ? pa > pb : pa < pb;", "return side == BID ? pa < pb : pa > pb;", "worst own order first"),
    # settlement
    (H, "acc_.cash += acc_.position * e.size * ONE;", "acc_.cash += acc_.position * ONE;", "settlement ignores the outcome"),
    (H, "            orders_.clear();\n", "", "orders survive settlement"),
    (H, "            settled_ = true;\n", "", "orders accepted after settlement"),
    # clock and latencies
    (H, "push({now_ + c_.order_latency, ARRIVAL", "push({now_, ARRIVAL", "orders arrive at once"),
    (H, "push({now_ + c_.cancel_latency, ARRIVAL", "push({now_ + c_.order_latency, ARRIVAL", "cancels take the order latency"),
    (H, "push({time + c_.feed_latency, DELIVERY, origin, part, message});", "push({time, DELIVERY, origin, part, message});", "reports arrive at once"),
    (H, "const Key k{events_[fed_].time + c_.feed_latency, DELIVERY,", "const Key k{events_[fed_].time, DELIVERY,", "market data arrive at once"),
    (H, "MARKET_CLASS = 0, ARRIVAL = 1,", "MARKET_CLASS = 1, ARRIVAL = 0,", "orders before the market at equal times"),
    (H, "return part < o.part;", "return part > o.part;", "messages of one moment reversed"),
    (H, "if (at < now_) return false;", "if (at < now_ - 1) return false;", "timer a moment in the past accepted"),
    # checks of the input
    (H, "if (e.time < last) return i;", "", "core accepts time going back"),
    (H, "|| i != n - 1) return i;", ") return i;", "core accepts events after settlement"),
    (H, "if (e.price <= 0 || e.price >= ONE || e.price % c.tick != 0) return i;", "if (e.price <= 0 || e.price >= ONE) return i;", "core accepts events off the tick"),
    (H, "if (e.size < 0 || (e.kind == TRADE && e.size == 0)) return i;", "if (e.size < 0) return i;", "core accepts empty trades"),
    # the quoting strategy of the benchmark, in C++ and in Python
    ("quote.hpp", "const std::int64_t passive = 1 - m.f[1];", "const std::int64_t passive = m.f[1];", "C++ strategy: trade taken off the wrong side"),
    ("quote.hpp", "if (o.remaining == 0) o.on = false;", "if (o.remaining < 0) o.on = false;", "C++ strategy: filled order still believed live"),
    ("quote.hpp", "e.place(next_id_, side, target, size_, true);", "e.place(next_id_, side, target, size_, false);", "C++ strategy: not post-only"),
    ("generate.py", "self.view[(passive, price)] = max(0, self.view.get((passive, price), 0) - size)", "self.view[(passive, price)] = self.view.get((passive, price), 0)", "Python strategy: trades ignored"),
    # the reference
    ("reference.py", "o.ahead = min(o.ahead, size)", "o.ahead = min(o.ahead, old)", "reference: pessimistic never moves"),
    ("reference.py", "o.ahead = min(o.ahead - o.ahead * gone // old, size)", "o.ahead = min(o.ahead - o.ahead * gone // size if size else 0, size)", "reference: pro rata by the new size"),
    ("reference.py", "in_front = o.ahead if o.price == price else 0", "in_front = 0", "reference: no queue at the trade price"),
    ("reference.py", "size = min(o.remaining, max(0, crossing - taken))", "size = o.remaining", "reference: crossed orders filled in full"),
    ("reference.py", "self.cash += self.position * size * ONE", "self.cash += self.position * ONE", "reference: settlement ignores the outcome"),
    ("reference.py", "return max(prices) if side == BID else min(prices)", "return min(prices) if side == BID else max(prices)", "reference: worst price taken as best"),
    ("reference.py", "_MARKET, _ARRIVAL, _DELIVERY, _TIMER = 0, 1, 2, 3", "_MARKET, _ARRIVAL, _DELIVERY, _TIMER = 0, 1, 3, 2", "reference: timers before messages"),
    ("reference.py", "at = self.now + self.config.cancel_latency", "at = self.now", "reference: cancels arrive at once"),
    ("reference.py", "            return Reason.WOULD_TAKE\n", "            return None\n", "reference: post-only ignored"),
    # shared rules and the data cut
    ("spec.py", "return -(-exact // 10**15) * FEE_STEP", "return exact // 10**15 * FEE_STEP", "Python fee rounded down"),
    ("spec.py", "return rebate_rate * taker_fee(rate, price, size) // ONE", "return rebate_rate * taker_fee(rate, price, size) // ONE + 1", "Python rebate one unit too high"),
    ("spec.py", "        if time < last:\n", "        if False:\n", "Python accepts time going back"),
    ("period.py", "if _ns(end) <= _ns(TEST_START):", "if _ns(end) <= _ns(TEST_START) + 3_600_000_000_000:", "reads an hour into the test period"),
    ("period.py", "    if not after_test_start:\n", "    if False:\n", "test period open by default"),
    ("period.py", "if _ns(now or datetime.now(UTC)) < _ns(TEST_RUN_FROM):", "if False:", "test period open before the other test"),
    ("period.py", "return wall_ns < _ns(TEST_START)", "return wall_ns <= _ns(TEST_START)", "record at the cut kept"),
    # the model, the maximisers and the HJB solver (session 012)
    ("model.py", "return a * shape_bid(par, t, p, pi) * (p - pi - z)", "return a * shape_bid(par, t, p, pi) * (p - pi + z)", "H^b with the sign of z flipped"),
    ("model.py", "return a * shape_ask(par, t, p, pi) * (pi - p - z)", "return a * shape_ask(par, t, p, pi) * (p - pi - z)", "H^a with the bid's gain"),
    ("model.py", "return par.k0 + (par.k1 - par.k0) * np.expm1", "return par.k0 + (par.k0 - par.k1) * np.expm1", "k(t) falling instead of rising"),
    ("model.py", "return level * np.sqrt(p * (1.0 - p))", "return level * p * (1.0 - p)", "activity without the square root"),
    ("model.py", "(2.0 * (1.0 - pi) / (2.0 - pi - p)) ** par.nu", "(2.0 * (1.0 - pi) / (2.0 - pi + p)) ** par.nu", "ask shape with a wrong denominator"),
    ("model.py", "a1 = c * k * p - par.nu * p - p", "a1 = c * k * p - par.nu * p", "cubic coefficient dropped"),
    ("model.py", "at_zero = z >= p  #", "at_zero = z >= p - 0.01  #", "bid withdrawn too early"),
    ("model.py", "at_one = z >= 1.0 - p  #", "at_one = z >= 1.0 - p - 0.01  #", "ask withdrawn too early"),
    ("model.py", "return np.where(value(hi) > value(lo), hi, lo)", "return lo", "quote grid always rounds down"),
    ("model.py", "right = value > 0  #", "right = value < 0  #", "root bracket the wrong way round"),
    ("model.py", "return p * (1.0 - p) * sigma_latent(par, t, logit(p))", "return p * sigma_latent(par, t, logit(p))", "price volatility without 1 - p"),
    ("model.py", "par.sigma2 / (1.0 + x * x)", "par.sigma2 * x * x / (1.0 + x * x)", "uncertainty term inverted"),
    ("hjb.py", "upper[0] = 2.0  # ghost u_{-1} = u_1", "upper[0] = 1.0  # ghost u_{-1} = u_1", "Neumann row at p_min lost"),
    ("hjb.py", "lower[-1] = 2.0  # ghost u_{n+1} = u_{n-1}", "lower[-1] = 1.0  # ghost u_{n+1} = u_{n-1}", "Neumann row at p_max lost"),
    ("hjb.py", "zb = (V[:, :-1] - V[:, 1:]) / d", "zb = (V[:, 1:] - V[:, :-1]) / d", "z^b with the sign of z^a"),
    ("hjb.py", "za = (V[:, 1:] - V[:, :-1]) / d", "za = (V[:, :-1] - V[:, 1:]) / d", "z^a with the sign of z^b"),
    ("hjb.py", "hb[:, :-1] = hb_in  # no bid at q = Q", "hb[:, 1:] = hb_in  # no bid at q = Q", "bid allowed at Q, not at -Q"),
    ("hjb.py", "ha[:, 1:] = ha_in  # no ask at q = -Q", "ha[:, :-1] = ha_in  # no ask at q = -Q", "ask allowed at -Q, not at Q"),
    ("hjb.py", "return -par.gamma_T * np.outer(p * (1.0 - p), q * q)", "return -par.gamma_T * np.outer(p, q * q)", "terminal penalty without 1 - p"),
    ("hjb.py", "return -par.gamma_T * np.outer(", "return par.gamma_T * np.outer(", "terminal penalty a reward"),
    ("hjb.py", "base = V_next - h * np.outer(s2, penalty)", "base = V_next + h * np.outer(s2, penalty)", "running penalty a reward"),
    ("hjb.py", "lu = splu((eye - (h / 2.0) * sp.diags(s2) @ D2).tocsc())", "lu = splu((eye - h * sp.diags(s2) @ D2).tocsc())", "diffusion doubled"),
    ("hjb.py", "V_new = lu.solve(base + h * (hb + ha))", "V_new = lu.solve(base + h * (hb + 0.5 * ha))", "ask Hamiltonian halved"),
    ("hjb.py", "L = sp.diags(0.5 * sig**2 * np.tanh(x / 2.0)) @ D1", "L = sp.diags(-0.5 * sig**2 * np.tanh(x / 2.0)) @ D1", "latent drift with the wrong sign"),
    ("hjb.py", "return (1.0 - w) * V[:, i] + w * V[:, i + 1]", "return V[:, i]", "no interpolation in q"),
    ("hjb.py", "slots = [(hi - 1, 1.0 - w), (hi, w)]", "slots = [(hi - 1, w), (hi, 1.0 - w)]", "interpolation in t reversed"),
    # the Monte Carlo of section 4.4
    ("paper_mc.py", "return float(-np.max(worst)), float(-np.mean(worst))", "return float(np.max(worst)), float(-np.mean(worst))", "VaR with the wrong sign"),
    ("paper_mc.py", "return float(-np.max(worst)), float(-np.mean(worst))", "return float(-np.min(worst)), float(-np.mean(worst))", "VaR is the worst loss"),
    ("paper_mc.py", "k = int(np.ceil(level * len(pnl)))", "k = int(np.ceil(level * len(pnl))) + 1", "tail one path too long"),
    ("paper_mc.py", "st.X += par.Delta * (np.nan_to_num(ask) * na - np.nan_to_num(bid) * nb)", "st.X += par.Delta * (np.nan_to_num(ask) * nb - np.nan_to_num(bid) * na)", "cash from the wrong side's fills"),
    ("paper_mc.py", "st.q = q + par.Delta * (nb - na)", "st.q = q + par.Delta * (na - nb)", "inventory moves the wrong way"),
    ("paper_mc.py", "nb, na = np.minimum(nb, room_b), np.minimum(na, room_a)", "nb, na = nb, na", "fills not cut at the bound"),
    ("paper_mc.py", "st.run += par.gamma * q * q * s * s * h", "st.run += par.gamma * q * q * s * h", "running penalty with varsigma not squared"),
    ("paper_mc.py", "p + s * np.sqrt(h) * prices.standard_normal(n_paths)", "p + s * h * prices.standard_normal(n_paths)", "price step h instead of sqrt h"),
    ("paper_mc.py", "y = (outcome.random(n_paths) < p).astype(np.float64)", "y = (outcome.random(n_paths) < 0.5).astype(np.float64)", "outcome a fair coin"),
    ("paper_mc.py", "zero = np.zeros_like(p)", "zero = np.full_like(p, 0.01)", "myopic quotes off z = 0"),
    ("paper_mc.py", "zb = (v[up] - _interp_rows(sol, m, p[up], i[up] + 1)) / par.Delta", "zb = (v[up] - _interp_rows(sol, m, p[up], i[up] - 1)) / par.Delta", "Monte Carlo bid from z^a"),
    ("paper_mc.py", "r = p - q * g * s2 * left", "r = p + q * g * s2 * left", "Avellaneda-Stoikov reservation price the wrong way"),
    ("paper_mc.py", "se = point[\"std\"] / np.sqrt(n)", "se = point[\"std\"] / n", "standard error of the mean too small"),
    ("paper_mc.py", "\"std\": float(np.std(pnl, ddof=1))", "\"std\": float(np.var(pnl, ddof=1))", "variance reported as std"),
    # the generators: tests must notice when their random runs stop reaching the rules
    ("generate.py", "if r < (0.12 if calm else 0.30) and (bids or asks):", "if False:", "streams without trades"),
    ("generate.py", "        if r < 0.03:  # the middle jumps by a few ticks\n", "        if False:\n", "streams without jumps"),
    ("generate.py", "rng.random() < 0.5))", "False))", "schedules never post-only"),
    ("generate.py", "        if placed and rng.random() < 0.3:\n", "        if False:\n", "schedules never cancel"),
]  # fmt: skip


def build(source: Path) -> None:
    """Compiles the module of a copy, quickly (-O1)."""
    include = subprocess.run(
        [sys.executable, "-m", "pybind11", "--includes"], capture_output=True, text=True, check=True
    ).stdout.split()
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    command = ["c++", "-O1", "-std=c++20", "-shared", "-fPIC", *include, f"-I{source / 'cpp' / 'include'}"]
    if sys.platform == "darwin":
        command += ["-undefined", "dynamic_lookup"]
    command += [str(source / "cpp" / "bindings.cpp"), "-o", str(source / "queuesim" / f"_core{suffix}")]
    subprocess.run(command, check=True, capture_output=True)


def passing(source: Path, golden: bool) -> int:
    """How many tests pass; 0 if any fails or they take far longer than usual.

    Hypothesis gets a fixed seed and a store of its own; with a shared store, one stored failure would
    be replayed in every later run and all errors would look noticed.
    """
    env = {**os.environ, "HYPOTHESIS_STORAGE_DIRECTORY": str(source / "hypothesis")}
    command = [sys.executable, str(ROOT / "bench" / "tests_from.py"), str(source)]
    command += ["-q", "-x", "-p", "no:cacheprovider", "--hypothesis-seed=0"]
    command += ["tests/test_golden.py"] if golden else ["tests", "--deselect", "tests/test_golden.py"]
    try:
        run = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=LIMIT)
    except subprocess.TimeoutExpired:
        return 0
    found = re.search(r"(\d+) passed", run.stdout)
    return int(found[1]) if run.returncode == 0 and found else 0


def plant(folder: Path, number: int, error: tuple[str, str, str, str] | None, module: Path) -> Path:
    """A copy of the package with one error, or none. C++ errors get their own build of the module."""
    source = folder / str(number)
    skip = shutil.ignore_patterns("__pycache__", "*.so")
    shutil.copytree(ROOT / "src" / "queuesim", source / "queuesim", ignore=skip)
    shutil.copytree(ROOT / "cpp", source / "cpp", ignore=skip)
    if error is not None:
        name, old, new, _ = error
        cpp = name.endswith(".hpp")
        path = source / "cpp" / "include" / "queuesim" / name if cpp else source / "queuesim" / name
        text = path.read_text()
        if text.count(old) != 1:
            raise SystemExit(f"{name}: {old!r} occurs {text.count(old)} times")
        path.write_text(text.replace(old, new))
    if error is not None and error[0].endswith(".hpp"):
        build(source)
    else:
        shutil.copy(module, source / "queuesim" / module.name)
    return source


def main(out: Path, only: tuple[str, ...] = ()) -> None:
    errors = [e for e in ERRORS if not only or e[0] in only]
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        clean = folder / "clean"
        shutil.copytree(ROOT / "src" / "queuesim", clean / "queuesim", ignore=shutil.ignore_patterns("*.so"))
        shutil.copytree(ROOT / "cpp", clean / "cpp")
        build(clean)
        module = next((clean / "queuesim").glob("_core*"))
        first = plant(folder, 0, None, module)
        tests, golden_tests = passing(first, False), passing(first, True)
        if tests == 0 or golden_tests == 0:
            raise SystemExit("the tests fail without any planted error")

        def judge(k: int) -> tuple[bool, bool]:
            source = plant(folder, k + 1, errors[k], module)
            if passing(source, False) == 0:
                return True, False
            return False, passing(source, True) == 0

        rows = []
        with ThreadPoolExecutor(WORKERS) as pool:
            for (file, *_, what), (noticed, by_golden) in zip(
                errors, pool.map(judge, range(len(errors))), strict=True
            ):
                rows.append({"file": file, "error": what, "noticed": noticed, "only_by_golden": by_golden})
                state = "noticed" if noticed else "golden " if by_golden else "MISSED "
                print(state, file, what, flush=True)
        last = plant(folder, len(errors) + 1, None, module)
        if passing(last, False) != tests or passing(last, True) != golden_tests:
            raise SystemExit("the tests now fail without any planted error: the run proves nothing")
    noticed = sum(r["noticed"] for r in rows)
    golden = sum(r["only_by_golden"] for r in rows)
    print(
        f"{noticed} of {len(rows)} noticed by the tests, {golden} more only by the golden replays; {tests} tests"
    )
    if not only:
        out.write_text(json.dumps(rows, indent=1) + "\n")
        out.with_name("tests.json").write_text(json.dumps({"tests": tests + golden_tests}) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), tuple(sys.argv[2:]))
