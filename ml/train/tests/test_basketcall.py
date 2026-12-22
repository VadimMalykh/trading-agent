"""WALKFORWARD_PROTOCOL §9.11 (X30) — the basketcall harness on planted data, before any real bar.

Runs under pytest in `ml_trainer`, or directly: `./scripts/m3.sh tests/test_basketcall.py`.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from m3 import backtest, dumps, metrics  # noqa: E402
from m3 import basketcall as B  # noqa: E402
from m3 import magsize as ms  # noqa: E402
from m3 import pairkey as P  # noqa: E402

BAR = 300 * 1_000_000_000
T0 = pd.Timestamp("2026-01-01 00:00", tz="UTC").value
PAIRS = tuple(P.PAIR_COST_BPS)                      # the twelve

SIZED = dict(coverage=0.02, signal_horizon=240, hold_horizon=240, regime_col="btc_absret_1d",
             regime_quantile=None, regime_min=None, size_by_regime=True, max_concurrent=None,
             sides="both", side_from="model")


def _dump(seed: str = "F0s1", days: int = 8, pairs=PAIRS, rng_seed: int = 0,
          market: float = 0.0, late: dict | None = None) -> dumps.Dump:
    """5m bars over `days` days, three horizons per pair. p_up = 0.5 + a common (market) part +
    a pair part; side/conf are the model's own two-way gate on that p_up. `late` = {pair: first
    bar index} drops a pair's early rows (a pair that lists inside the window)."""
    rng = np.random.default_rng(rng_seed)
    n = days * 288
    ts = T0 + np.arange(n) * BAR
    common = rng.normal(0.0, 0.05, n) * market
    rows = []
    for p in pairs:
        for h, scale in ((60, 2e-3), (240, 4e-3), (1440, 1e-2)):
            p_up = np.clip(0.5 + common + rng.normal(0.0, 0.05, n), 0.01, 0.99).astype(np.float32)
            f = pd.DataFrame({
                "ts": ts, "pair": p, "horizon": h,
                "side": np.where(p_up > 0.5, 1.0, -1.0), "conf": np.maximum(p_up, 1.0 - p_up).astype(np.float64),
                "p_up": p_up, "fwd_ret": rng.normal(0.0, scale, n), "y3": 1, "has_book": 0})
            if late and p in late:
                f = f.iloc[late[p]:]
            rows.append(f)
    return dumps.Dump(seed=seed, run_id=f"synthetic_{seed}", df=pd.concat(rows, ignore_index=True))


def test_basket_call_by_hand():
    ts = np.repeat(T0 + np.arange(3) * BAR, 10)
    pairs = np.tile(np.array(PAIRS[:10]), 3)
    p = np.concatenate([np.full(10, 0.6), np.r_[np.full(5, 0.9), np.full(5, 0.0)], np.full(10, 0.5)])
    df = pd.DataFrame({"ts": ts, "pair": pairs, "horizon": 240, "side": 1.0, "conf": 0.9,
                       "p_up": p.astype(np.float32), "fwd_ret": 0.0, "y3": 1, "has_book": 0})
    # a fourth bar with eight members only
    short = df.iloc[:8].assign(ts=T0 + 3 * BAR, p_up=np.float32(0.99))
    d = dumps.Dump(seed="F0s1", run_id="x", df=pd.concat([df, short], ignore_index=True))
    c = B.basket_call(d)
    assert list(c["n"]) == [10, 10, 10, 8]
    assert np.allclose(c["p_bar"], [0.6, 0.45, 0.5, 0.99], atol=1e-6)
    assert list(c["side"]) == [1.0, -1.0, -1.0, 1.0]            # long iff the mean is ABOVE 0.5
    assert np.allclose(c["conf"][:3], [0.6, 0.55, 0.5], atol=1e-6)
    assert c["conf"].iloc[3] == 0.0                              # under nine members: unenterable
    a = B.averaged_dump(d).df
    assert (a.groupby("ts")["conf"].nunique() == 1).all() and (a.groupby("ts")["side"].nunique() == 1).all()
    assert (a["fwd_ret"].to_numpy() == d.df["fwd_ret"].to_numpy()).all()
    assert (a["p_up"].to_numpy() == d.df["p_up"].to_numpy()).all()


def test_averaged_dump_touches_only_the_240m_side_and_conf():
    d = _dump(days=3)
    a = B.averaged_dump(d)
    other = d.df["horizon"] != 240
    for col in d.df.columns:
        assert (a.df.loc[other, col].to_numpy() == d.df.loc[other, col].to_numpy()).all(), col
    for col in ("ts", "pair", "p_up", "fwd_ret", "y3", "has_book"):
        assert (a.df[col].to_numpy() == d.df[col].to_numpy()).all(), col
    assert not (a.df.loc[~other, "conf"].to_numpy() == d.df.loc[~other, "conf"].to_numpy()).all()


def test_score_seed_checks_pass_and_arms_are_what_the_registration_says():
    d = _dump(market=1.0)
    r = B.score_seed(d, SIZED)
    assert r["check2"]["ok"] and r["check3"]["ok"] and r["check4"]["ok"], (r["check2"], r["check3"], r["check4"])
    own, avg, avg_all = r["own"], r["avg"], r["avg_all"]
    ref = P.score_seed(d, SIZED, None, ("A",))["A"]
    ok, msg = ms._check_identical(own, ref)
    assert ok, msg
    assert not avg["pair"].astype(str).isin(B.DROPPED).any()
    assert avg_all["pair"].astype(str).isin(B.DROPPED).any()     # BTC and ETH were signalled, then dropped
    # every AVG entry bar is a gated basket bar; at each such bar every free pair enters
    call = B.basket_call(d).set_index("ts")
    assert (call["conf"].reindex(avg["entry_ts"]).to_numpy() >= r["thr"][1]).all()
    assert (avg["side"].to_numpy() == call["side"].reindex(avg["entry_ts"]).to_numpy()).all()
    first = avg["entry_ts"].min()
    assert set(avg.loc[avg["entry_ts"] == first, "pair"].astype(str)) == set(PAIRS) - set(B.DROPPED)
    # serial per pair: no overlapping positions on one pair
    for _, g in avg.sort_values("entry_ts").groupby(avg["pair"].astype(str)):
        assert (g["entry_ts"].to_numpy()[1:] >= g["exit_ts"].to_numpy()[:-1]).all()
    # the gated pair-bars are the top 2 % within the tie rule
    c2 = r["check2"]
    assert c2["k"] == round(c2["rows"] * 0.02) and c2["k"] <= c2["gated"] < c2["k"] + 12
    # the own-cut count at gated bars is one number per gated basket bar, between 0 and 10
    assert len(r["n_clear"]) == c2["bars"] and r["n_clear"].min() >= 0 and r["n_clear"].max() <= 10


def test_a_bar_with_fewer_than_nine_members_is_never_entered():
    # four pairs list only on day 5: before it there are 8 members
    late = {p: 4 * 288 for p in PAIRS[-4:]}
    d = _dump(market=1.0, late=late)
    r = B.score_seed(d, SIZED)
    assert r["check2"]["ok"]
    assert r["avg_all"]["entry_ts"].min() >= T0 + 4 * 288 * BAR
    assert r["own"]["entry_ts"].min() < T0 + 4 * 288 * BAR       # the per-pair arm has no such rule


def test_check3_catches_a_side_that_is_not_the_averaged_one():
    d = _dump(market=1.0)
    call = B.basket_call(d)
    call["side"] = -call["side"]                                 # a planted bug
    bad = B.averaged_dump(d, call)
    orig = B.averaged_dump
    try:
        B.averaged_dump = lambda dd, c=None: bad
        r = B.score_seed(d, SIZED)
    finally:
        B.averaged_dump = orig
    assert not r["check3"]["ok"]


def _trades(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["seed", "pair", "entry_ts", "exit_ts", "side", "size", "signed_ret"])


def test_contrast_and_daily_guard_by_hand():
    d1, d2 = T0 + 48 * BAR, T0 + (288 + 48) * BAR
    c = P.PAIR_COST_BPS
    own = _trades([("F0s1", "SOLUSDT", T0, d1, 1.0, 1.0, 30e-4),
                   ("F0s1", "ZECUSDT", T0 + 288 * BAR, d2, 1.0, 2.0, 80e-4)])
    avg = _trades([("F0s1", "SOLUSDT", T0, d1, 1.0, 1.0, 30e-4),
                   ("F0s1", "ADAUSDT", T0, d1, 1.0, 1.0, 50e-4),
                   ("F0s1", "WLDUSDT", T0 + 288 * BAR, d2, -1.0, 1.0, -10e-4)])
    own_rate = (30 + 80 - c["SOLUSDT"] - 2 * c["ZECUSDT"]) / 3.0
    avg_rate = (30 + 50 - 10 - c["SOLUSDT"] - c["ADAUSDT"] - c["WLDUSDT"]) / 3.0
    got = B.contrast(avg, own)
    assert np.isclose(got["diff_bps"], avg_rate - own_rate) and got["clusters"] == 2
    # the guard: three calendar days (the third empty), seed-numbers averaged (÷ 3)
    win = [(T0, T0 + 3 * 288 * BAR - BAR)]
    g = B.daily_guard(avg, own, win)
    assert g["days"] == 3
    own_tot = 30 + 80 - c["SOLUSDT"] - 2 * c["ZECUSDT"]
    avg_tot = 30 + 50 - 10 - c["SOLUSDT"] - c["ADAUSDT"] - c["WLDUSDT"]
    assert np.isclose(g["own"], own_tot / 3 / 3) and np.isclose(g["avg"], avg_tot / 3 / 3)
    assert np.isclose(g["d"], (avg_tot - own_tot) / 9) and g["holds"] == (avg_tot >= own_tot)
    assert not g["holds"]
    # better per notional but less money per day fails the guard, and so the gate
    rich = _trades([("F0s1", "SOLUSDT", T0, d1, 1.0, 0.1, 9e-4)])
    assert B.contrast(rich, own)["diff_bps"] > 0
    g2 = B.daily_guard(rich, own, win)
    assert not g2["holds"]
    assert not B.gate_explore({"diff_bps": 5.0}, {"s1": 1.0, "s2": 1.0, "s3": 1.0}, g2)
    # an exit just past the window's last day is booked on the last day, not dropped
    edge = _trades([("F0s1", "SOLUSDT", T0 + 3 * 288 * BAR - BAR, T0 + 3 * 288 * BAR + 47 * BAR, 1.0, 1.0, 30e-4)])
    assert np.isclose(B.daily_guard(edge, own, win)["avg"], (30 - c["SOLUSDT"]) / 9)


def test_overlap_by_hand():
    own = _trades([("F0s1", "SOLUSDT", T0, T0 + 48 * BAR, 1.0, 1.0, 30e-4),
                   ("F0s1", "ZECUSDT", T0, T0 + 48 * BAR, 1.0, 1.0, 20e-4)])
    avg = _trades([("F0s1", "SOLUSDT", T0, T0 + 48 * BAR, 1.0, 1.0, 30e-4),
                   ("F0s2", "ZECUSDT", T0, T0 + 48 * BAR, 1.0, 1.0, 20e-4),      # another seed: not shared
                   ("F0s1", "ADAUSDT", T0, T0 + 48 * BAR, 1.0, 1.0, 10e-4)])
    o = B.overlap(avg, own)
    assert o["shared"] == 1 and np.isclose(o["share_of_avg"], 1 / 3)
    assert o["avg_shared"][0] == 1 and o["avg_only"][0] == 2 and o["own_shared"][0] == 1 and o["own_only"][0] == 1
    assert np.isclose(o["avg_shared"][1], 30 - P.PAIR_COST_BPS["SOLUSDT"])


def test_gates_and_constants():
    hold, fail = {"holds": True}, {"holds": False}
    pos = {"diff_bps": 2.0, "lo95_bps": 0.5}
    seeds = {"s1": 1.0, "s2": -1.0, "s3": 3.0}
    assert B.gate_explore(pos, seeds, hold) and not B.gate_explore(pos, seeds, fail)
    assert not B.gate_explore(pos, {"s1": -1.0, "s2": -0.5, "s3": 3.0}, hold)
    assert not B.gate_explore({"diff_bps": -0.1}, seeds, hold)
    assert B.gate_confirm(pos, seeds, hold) and not B.gate_confirm(pos, seeds, fail)
    assert not B.gate_confirm({"diff_bps": 2.0, "lo95_bps": -0.1}, seeds, hold)
    assert B.Z_CONFIRM == 2.241 and B.MIN_MEMBERS == 9 and B.COVERAGE == 0.02
    assert B.DROPPED == ("BTCUSDT", "ETHUSDT") and B.CONFIRM_CLUSTERS == 304
    assert B.RECORDED_OWN == {"F0": 1648, "F1": 968, "F2": 1785, "F3": 1788}
    assert metrics.BPS == 1e4 and backtest.HORIZON_BARS[240] == 48


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
