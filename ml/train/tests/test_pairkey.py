"""WALKFORWARD_PROTOCOL §9.10 (X25) — the pairkey harness on planted data, before any real bar.

Runs under pytest in `ml_trainer`, or directly: `./scripts/m3.sh tests/test_pairkey.py`.
The cost-table test needs the repository's `apps/` tree beside `ml/` — under m3.sh's mount
(`ml/train` only) it reports SKIPPED; run it with the repository mounted:
  docker run --rm -v "$PWD":/repo -w /repo/ml/train trading_agent-ml_analysis:latest python tests/test_pairkey.py
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from m3 import backtest, dumps, regime  # noqa: E402
from m3 import magsize as ms  # noqa: E402
from m3 import pairkey as P  # noqa: E402

BAR = 300 * 1_000_000_000
HOUR = 3600 * 1_000_000_000
T0 = pd.Timestamp("2026-01-01 00:00", tz="UTC").value

SIZED = dict(coverage=0.10, signal_horizon=240, hold_horizon=240, regime_col="btc_absret_1d",
             regime_quantile=None, regime_min=None, size_by_regime=True, max_concurrent=None,
             sides="both", side_from="model")


def _dump(seed: str = "F0s1", days: int = 8, pairs=("BTCUSDT", "ETHUSDT", "SOLUSDT", "ZECUSDT"),
          rng_seed: int = 0) -> dumps.Dump:
    """5m bars over `days` days, three horizons per pair; random conf, side and small returns.
    Enough history that regime.build yields btc_absret_1d from day 2 on."""
    rng = np.random.default_rng(rng_seed)
    n = days * 288
    ts = T0 + np.arange(n) * BAR
    rows = []
    for p in pairs:
        for h, scale in ((60, 2e-3), (240, 4e-3), (1440, 1e-2)):
            rows.append(pd.DataFrame({
                "ts": ts, "pair": p, "horizon": h,
                "side": rng.choice([-1.0, 1.0], n), "conf": rng.uniform(0.5, 1.0, n),
                "p_up": 0.5, "fwd_ret": rng.normal(0.0, scale, n), "y3": 1, "has_book": 0}))
    return dumps.Dump(seed=seed, run_id=f"synthetic_{seed}", df=pd.concat(rows, ignore_index=True))


def _dvol(days: int = 9, start_before_h: int = 24) -> pd.DataFrame:
    """Hourly candles from `start_before_h` hours before T0; close = 40 + the hour index."""
    n = days * 24 + start_before_h
    t = (T0 - start_before_h * HOUR) // 1_000_000 + np.arange(n) * 3_600_000
    c = 40.0 + np.arange(n)
    return pd.DataFrame({"ts_ms": t, "open": c, "high": c, "low": c, "close": c})


def test_cost_table_matches_exec_cost():
    path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "apps", "fluxtrader", "lib",
                        "fluxtrader", "trading", "exec_cost.ex")
    if not os.path.exists(path):
        print("  (SKIPPED: apps/ is not mounted — see the module docstring)")
        return
    src = open(path).read()
    block = src[src.index("@measured %{"):]
    block = block[:block.index("}")]
    measured = {m.group(1): float(m.group(2)) for m in re.finditer(r'"([0-9A-Z]+)" => ([0-9.]+)', block)}
    assert len(measured) == 12
    verified = float(re.search(r"@verified_taker_fee_bps_per_side ([0-9.]+)", src).group(1))
    assumed = float(re.search(r"@measured_fee_bps_per_side ([0-9.]+)", src).group(1))
    assert np.isclose(2.0 * (verified - assumed), P.FEE_CORRECTION_BPS)
    assert set(measured) == set(P.PAIR_COST_BPS)
    for pair, c in measured.items():
        assert np.isclose(P.PAIR_COST_BPS[pair], c + P.FEE_CORRECTION_BPS), pair


def test_dvol_key_uses_only_candles_that_have_ended():
    dv = _dvol(days=2, start_before_h=2)          # candles start at T0-2h, T0-1h, T0, T0+1h, ...
    c = dv["close"].to_numpy()
    ts = np.array([T0 - 2 * HOUR,                  # the first candle has not ended -> NaN
                   T0 - HOUR,                      # the first candle ended exactly now -> c[0]
                   T0 - 1,                         # second candle still open -> c[0]
                   T0,                             # second candle ended exactly now -> c[1]
                   T0 + 55 * 60 * 1_000_000_000,   # 00:55: the 00:00 candle is still open -> c[1]
                   T0 + HOUR])                     # 01:00 -> c[2]
    k = P.dvol_key(ts, dv)
    assert np.isnan(k[0])
    assert np.allclose(k[1:], [c[0], c[0], c[1], c[1], c[2]])


def test_dvol_coverage_counts_hours_and_gaps():
    dv = _dvol(days=3, start_before_h=1)
    full = P.dvol_coverage(dv, T0, T0 + 2 * 24 * HOUR)
    assert full["share"] >= 0.99 and full["longest_gap_h"] == 1.0
    holed = dv.drop(index=range(10, 30)).reset_index(drop=True)
    cov = P.dvol_coverage(holed, T0, T0 + 2 * 24 * HOUR)
    assert cov["share"] < 0.99 and cov["longest_gap_h"] == 21.0


def test_conf_overlay_is_quintiles_of_the_gated_bars():
    d = _dump()
    reg = regime.build(d.df)
    sig = d.at(240)
    thr = backtest.coverage_threshold(sig["conf"].to_numpy(np.float64), SIZED["coverage"])
    ov = P.conf_overlay(d, reg, thr)
    m = ov.merge(sig[["pair", "ts", "conf"]], on=["pair", "ts"]).merge(
        reg[["pair", "ts", "btc_absret_1d"]], on=["pair", "ts"])
    gated = (m["conf"] >= thr) & m["btc_absret_1d"].notna()
    assert gated.sum() > 100
    assert m.loc[~gated, "xsize"].isna().all() and m.loc[gated, "xsize"].notna().all()
    g = m[gated]
    assert set(np.round(g["xsize"].unique() * 3).astype(int)) == {1, 2, 3, 4, 5}
    assert np.isclose(g.loc[g["conf"].idxmax(), "xsize"], 5 / 3)
    assert np.isclose(g.loc[g["conf"].idxmin(), "xsize"], 1 / 3)
    # monotone: a higher confidence never gets a smaller size; rungs are near-equal fifths
    s = g.sort_values("conf")["xsize"].to_numpy()
    assert (np.diff(s) >= -1e-12).all()
    share = g["xsize"].value_counts(normalize=True)
    assert share.min() > 0.17 and share.max() < 0.23


def test_score_seed_same_entries_three_arms_and_checks():
    d = _dump()
    r = P.score_seed(d, SIZED, _dvol(), ("A", "B", "C"))
    inc = r["incumbent"]
    assert len(inc) > 50
    ok, msg = ms._check_identical(r["check"], inc)
    assert ok, msg
    ok, msg = P.check_partition(inc, r["A"], r["A_dropped"])
    assert ok, msg
    assert set(r["A_dropped"]["pair"].astype(str)) <= set(P.DROPPED) and len(r["A_dropped"]) > 0
    key = ["pair", "entry_ts"]
    for q in ("B", "C"):
        a = r[q].sort_values(key).reset_index(drop=True)
        b = inc.sort_values(key).reset_index(drop=True)
        assert len(a) == len(b)
        assert (a["pair"].to_numpy() == b["pair"].to_numpy()).all()
        assert (a["entry_ts"].to_numpy() == b["entry_ts"].to_numpy()).all()
        # same trade, same raw return: signed_ret / size agrees
        assert np.allclose(a["signed_ret"] / a["size"], b["signed_ret"] / b["size"])
        assert not np.allclose(a["size"], b["size"])              # ... and a different ladder
    assert r["fallback_C"] == (0, len(inc))
    # C's size is the bar-quintile of the DVOL key: the planted series rises with time
    c = r["C"].sort_values("entry_ts")
    assert c["size"].iloc[-1] >= c["size"].iloc[0]


def test_c_falls_back_to_the_incumbent_size_without_a_key():
    d = _dump()
    far = _dvol(days=1, start_before_h=0)
    far["ts_ms"] += 40 * 24 * 3_600_000              # a series that starts after the dump ends
    r = P.score_seed(d, SIZED, far, ("C",))
    ok, msg = ms._check_identical(r["C"], r["incumbent"])
    assert ok, msg
    assert r["fallback_C"] == (len(r["incumbent"]), len(r["incumbent"]))


def test_contrast_a_is_net_of_the_per_pair_cost_by_hand():
    day1, day2 = T0 + 48 * BAR, T0 + (288 + 48) * BAR
    inc = pd.DataFrame({
        "pair": ["BTCUSDT", "SOLUSDT", "ETHUSDT", "ZECUSDT"],
        "entry_ts": [T0, T0, T0 + 288 * BAR, T0 + 288 * BAR],
        "exit_ts": [day1, day1, day2, day2], "side": 1.0, "size": [1.0, 2.0, 1.0, 1.0],
        "signed_ret": [10e-4, 60e-4, 5e-4, 30e-4], "seed": "F0s1"})
    kept, dropped = P.split_pairs(inc)
    assert list(kept["pair"]) == ["SOLUSDT", "ZECUSDT"] and list(dropped["pair"]) == ["BTCUSDT", "ETHUSDT"]
    c = P.PAIR_COST_BPS
    # net per notional: Σ(signed_ret·1e4 − cost·size) / Σ size
    inc_rate = (10 + 60 + 5 + 30 - c["BTCUSDT"] - 2 * c["SOLUSDT"] - c["ETHUSDT"] - c["ZECUSDT"]) / 5.0
    kept_rate = (60 + 30 - 2 * c["SOLUSDT"] - c["ZECUSDT"]) / 3.0
    d = P.contrast("A", kept, inc)
    assert np.isclose(d["diff_bps"], kept_rate - inc_rate)
    assert d["clusters"] == 2
    # B/C contrasts are gross: the same ledgers through the uniform path differ by the cost mix
    g = P.contrast("B", kept, inc)
    assert np.isclose(g["diff_bps"], (60 + 30) / 3.0 - (10 + 60 + 5 + 30) / 5.0)
    assert not np.isclose(g["diff_bps"], d["diff_bps"])


def test_gates():
    d_pos = {"diff_bps": 2.0, "lo95_bps": 0.5}
    assert P.gate_explore(d_pos, {"s1": 1.0, "s2": -1.0, "s3": 3.0})
    assert not P.gate_explore(d_pos, {"s1": -1.0, "s2": -0.5, "s3": 3.0})        # median seed <= 0
    assert not P.gate_explore({"diff_bps": -0.1}, {"s1": 1.0, "s2": 1.0, "s3": 1.0})
    assert P.gate_confirm(d_pos, {"s1": 1.0, "s2": 2.0, "s3": -3.0})
    assert not P.gate_confirm({"diff_bps": 2.0, "lo95_bps": -0.1}, {"s1": 1.0, "s2": 2.0, "s3": 3.0})
    assert P.Z_CONFIRM > 1.96 and P.CONFIRM_CLUSTERS == 304
    assert P.DROPPED == ("BTCUSDT", "ETHUSDT")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
