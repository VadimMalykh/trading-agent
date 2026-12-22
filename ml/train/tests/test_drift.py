"""WALKFORWARD_PROTOCOL §9.12 (X31, X31-B) — the drift harness on planted data, before any real bar.

Runs under pytest in `ml_trainer`, or directly: `./scripts/m3.sh tests/test_drift.py`.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from m3 import backtest, dumps  # noqa: E402
from m3 import drift as D  # noqa: E402
from m3 import magsize as ms  # noqa: E402
from m3 import pairkey as P  # noqa: E402

BAR = 300 * 1_000_000_000
DAY = 288 * BAR
T0 = pd.Timestamp("2026-01-01 00:00", tz="UTC").value
PAIRS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ZECUSDT")

SIZED = dict(coverage=0.05, signal_horizon=240, hold_horizon=240, regime_col="btc_absret_1d",
             regime_quantile=None, regime_min=None, size_by_regime=True, max_concurrent=None,
             sides="both", side_from="model")


def _dump(seed: str = "F0s1", days: int = 20, pairs=PAIRS, rng_seed: int = 0, drift: float = 0.0,
          skill: float = 0.0, long_only: tuple = (), noise: float = 1.0) -> dumps.Dump:
    """5m bars over `days` days. fwd_ret = drift + noise; the side is right with a tilt `skill`
    on confident bars; pairs in `long_only` never signal short."""
    rng = np.random.default_rng(rng_seed)
    n = days * 288
    ts = T0 + np.arange(n) * BAR
    rows = []
    for p in pairs:
        for h, scale in ((60, 2e-3), (240, 4e-3), (1440, 1e-2)):
            ret = drift + rng.normal(0.0, scale * noise, n)
            conf = rng.uniform(0.5, 1.0, n)
            side = rng.choice([-1.0, 1.0], n)
            if skill:
                side = np.where(rng.random(n) < 0.5 + skill, np.sign(ret - drift), -np.sign(ret - drift))
            if p in long_only:
                side = np.ones(n)
            rows.append(pd.DataFrame({
                "ts": ts, "pair": p, "horizon": h, "side": side, "conf": conf,
                "p_up": 0.5, "fwd_ret": ret, "y3": 1, "has_book": 0}))
    return dumps.Dump(seed=seed, run_id=f"synthetic_{seed}", df=pd.concat(rows, ignore_index=True))


def test_window_mean_equals_brute_force_and_is_half_open():
    rng = np.random.default_rng(1)
    ts = T0 + np.arange(5 * 288) * BAR
    ret = rng.normal(0, 1e-3, ts.size)
    ret[100] = np.nan                                              # a NaN return is not a bar
    t = np.array([T0, T0 + 2 * DAY, T0 + 5 * DAY - BAR, T0 + 150 * BAR])
    half = DAY
    m, n = D.window_mean(ts, ret, t, half)
    for i, ti in enumerate(t):
        sel = (ts >= ti - half) & (ts < ti + half) & ~np.isnan(ret)
        assert n[i] == sel.sum() and np.isclose(m[i], ret[sel].mean())
    assert n[0] == 288 - 1 and n[1] == 576 and n[2] == 289       # edges are one-sided; [t−h, t+h)
    m_all, n_all = D.window_mean(ts, ret, t, None)
    assert (n_all == ts.size - 1).all() and np.allclose(m_all, np.nanmean(ret))


def test_controls_by_hand_on_a_constant_drift():
    # every bar of every pair returns exactly +10 bps: a long's control is +10·size, a short's −10·size
    d = _dump(days=10)
    df = d.df.copy()
    df["fwd_ret"] = 10e-4
    d = dumps.Dump(seed=d.seed, run_id=d.run_id, df=df)
    r = D.score_seed(d, SIZED, with_b=True)
    t = r["incumbent"]
    assert len(t) > 50 and (t["side"] < 0).any() and (t["side"] > 0).any()
    for w in D.WINDOWS:
        assert np.allclose(t[f"ctrl_{w}"], t["side"] * t["size"] * 10e-4)
    assert np.allclose(t["signed_ret"], t["ctrl_7d"])             # no timing at all
    g = D.gpt(t)
    assert abs(g["T"]["mean_bps"]) < 1e-9 and np.isclose(g["P"]["mean_bps"], g["G"]["mean_bps"])
    assert D.verdict_a(g) == "NOT DISTINGUISHED FROM DRIFT"
    assert r["fold_identity"][0]
    assert np.allclose(np.nan_to_num(r["mc"]), np.nan_to_num((t["side"] * t["size"] * 10e-4).to_numpy()[:, None]))


def test_a_skilled_rule_in_a_flat_market_reads_timing_and_a_lucky_long_reads_drift():
    # skill, no drift -> T ≈ G, TIMING
    d = _dump(days=30, skill=0.25, rng_seed=3)
    t = D.score_seed(d, SIZED, with_b=False)["incumbent"].assign(seed="F0s1")
    g = D.gpt(t)
    assert g["T"]["lo95_bps"] > 0 and abs(g["P"]["mean_bps"]) < 0.2 * g["G"]["mean_bps"]
    assert D.verdict_a(g) == "TIMING"
    # no skill, long-only, a rising market -> G > 0 and all of it is the control
    # (quiet noise, so the planted +8 bps of drift is what the trades earn)
    d = _dump(days=30, drift=8e-4, long_only=PAIRS, rng_seed=4, noise=0.1)
    t = D.score_seed(d, SIZED, with_b=False)["incumbent"]
    g = D.gpt(t)
    assert abs(g["P"]["mean_bps"] - 8.0) < 0.3 and g["G"]["mean_bps"] > 6.0
    assert abs(g["T"]["mean_bps"]) < 0.25 * g["G"]["mean_bps"]
    assert D.verdict_a(g) != "TIMING"


def test_verdict_words():
    def r(g, t, lo):
        return {"G": {"mean_bps": g}, "T": {"mean_bps": t, "lo95_bps": lo}}
    assert D.verdict_a(r(40.0, 30.0, 5.0)) == "TIMING"
    assert D.verdict_a(r(40.0, 20.0, 0.1)) == "TIMING"                       # exactly half counts
    assert D.verdict_a(r(40.0, 19.0, 0.1)) == "TIMING, BUT HALF OR MORE IS DRIFT"
    assert D.verdict_a(r(40.0, 30.0, 0.0)) == "NOT DISTINGUISHED FROM DRIFT"
    assert D.verdict_a(r(40.0, 30.0, float("nan"))) == "NOT DISTINGUISHED FROM DRIFT"


def test_a_trade_without_a_day_of_bars_has_no_control_and_is_counted():
    d = _dump(days=10)
    t = D.score_seed(d, SIZED, with_b=False)["incumbent"]
    t.loc[t.index[:3], "nb_7d"] = D.MIN_BARS - 1
    g = D.gpt(t)
    assert g["no_control"] == 3 and g["n"] == len(t) - 3


def test_mc_check_agrees_and_catches_a_wrong_exact_control():
    d = _dump(days=20, drift=5e-4, rng_seed=5)
    r = D.score_seed(d, SIZED, with_b=False)
    c = D.mc_check(r["incumbent"], r["mc"])
    assert c["ok"], c
    bad = r["incumbent"].copy()
    bad["ctrl_7d"] = bad["ctrl_7d"] + 3e-4 * bad["size"]         # +3 bps per notional off
    assert not D.mc_check(bad, r["mc"])["ok"]


def test_long_arm_is_resimulated_and_checked():
    d = _dump(days=20, long_only=("SOLUSDT",), rng_seed=6)
    r = D.score_seed(d, SIZED, with_b=True)
    inc, lng = r["incumbent"].assign(seed="F0s1"), r["long"].assign(seed="F0s1")
    assert (lng["side"] > 0).all() and (inc["side"] < 0).any()
    ok, msg = D.check_long(inc, lng)
    assert ok, msg
    # the pair that never shorts is untouched
    a = inc[inc["pair"].astype(str) == "SOLUSDT"]
    b = lng[lng["pair"].astype(str) == "SOLUSDT"]
    assert ms._check_identical(a, b)[0]
    # LONG is the re-simulation: it takes longs the incumbent could not (a short held the slot)
    dec = D.decompose(inc, lng)
    assert dec["freed longs (LONG only)"][0] > 0
    assert dec["inc shorts"][0] == int((inc["side"] < 0).sum())
    n_kept = int((inc["side"] > 0).sum()) - dec["inc longs LONG did not take"][0]
    assert len(lng) == n_kept + dec["freed longs (LONG only)"][0]
    # the check catches a LONG that is merely the deleted-rows ledger with one long removed
    broken = lng[~((lng["pair"].astype(str) == "SOLUSDT") & (lng["entry_ts"] == b["entry_ts"].iloc[0]))]
    assert not D.check_long(inc, broken)[0]
    assert not D.check_long(inc, inc)[0]                          # a short in LONG


def test_contrast_b_and_gates_and_constants():
    day1, day2 = T0 + 48 * BAR, T0 + DAY + 48 * BAR
    c = P.PAIR_COST_BPS
    inc = pd.DataFrame({"seed": "F0s1", "pair": ["SOLUSDT", "ZECUSDT", "SOLUSDT"],
                        "entry_ts": [T0, T0, T0 + DAY], "exit_ts": [day1, day1, day2],
                        "side": [1.0, -1.0, 1.0], "size": [1.0, 1.0, 2.0],
                        "signed_ret": [30e-4, -20e-4, 40e-4]})
    lng = inc[inc["side"] > 0]
    inc_rate = (30 - 20 + 40 - c["SOLUSDT"] - c["ZECUSDT"] - 2 * c["SOLUSDT"]) / 4.0
    lng_rate = (30 + 40 - 3 * c["SOLUSDT"]) / 3.0
    got = D.contrast_b(lng, inc)
    assert np.isclose(got["diff_bps"], lng_rate - inc_rate) and got["clusters"] == 2
    seeds = {"s1": 1.0, "s2": -1.0, "s3": 3.0}
    assert D.gate_explore_b({"diff_bps": 1.0}, seeds) and not D.gate_explore_b({"diff_bps": -1.0}, seeds)
    assert not D.gate_explore_b({"diff_bps": 1.0}, {"s1": -1.0, "s2": -2.0, "s3": 3.0})
    assert D.gate_confirm_b({"lo95_bps": 0.1}, seeds) and not D.gate_confirm_b({"lo95_bps": -0.1}, seeds)
    assert D.Z_CONFIRM_B == 2.241 and D.MIN_BARS == 288 and D.HALF_WINDOW_NS == int(3.5 * DAY)
    assert D.RECORDED_INC == {"F0": 2080, "F1": 1441, "F2": 2090, "F3": 2064}
    assert D.RECORDED_SIDES == {("F0", "F1"): (2666, 855), ("F2", "F3"): (3778, 376)}
    assert backtest.PolicySpec(**D.long_fields(SIZED)).sides == "long"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
