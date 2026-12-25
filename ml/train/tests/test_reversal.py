"""WALKFORWARD_PROTOCOL §9.13 (X34) — the model-free reversal harness on planted data, before any real bar.

Runs under pytest in `ml_trainer`, or directly: `./scripts/m3.sh tests/test_reversal.py`.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from m3 import backtest, dumps, regime  # noqa: E402
from m3 import drift as D  # noqa: E402
from m3 import reversal as R  # noqa: E402

BAR = 300 * 1_000_000_000
DAY = 288 * BAR
T0 = pd.Timestamp("2026-01-01 00:00", tz="UTC").value
PAIRS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ZECUSDT")
HB = {60: 12, 240: 48, 1440: 288}

SIZED = dict(coverage=0.02, signal_horizon=240, hold_horizon=240, regime_col="btc_absret_1d",
             regime_quantile=None, regime_min=None, size_by_regime=True, max_concurrent=None,
             sides="both", side_from="model")


def _paths(days: int, pairs=PAIRS, rng_seed: int = 0, pull: float = 0.0, sigma: float = 1e-3) -> dict:
    """Log-price paths on 5m bars. `pull` > 0 plants a reversal: each bar's expected move is
    −pull/48 of the last 288 bars' move, so over the next 48 bars about −pull of it comes back;
    `pull` < 0 plants a continuation."""
    rng = np.random.default_rng(rng_seed)
    n = days * 288
    out = {}
    for p in pairs:
        e = rng.normal(0.0, sigma, n)
        x = np.zeros(n)
        for i in range(1, n):
            back = x[i - 1] - x[i - 289] if i >= 289 else 0.0
            x[i] = x[i - 1] + e[i] - pull / 48.0 * back
        out[p] = np.exp(x)
    return out


def _dump(paths: dict, seed: str = "F0s1", rng_seed: int = 0) -> dumps.Dump:
    """A dump from price paths: fwd_ret at each horizon is the path's own return; the 'model'
    is a coin (uniform conf, random side). Only bars with every horizon's future are rows, as
    in a real dump."""
    rng = np.random.default_rng(1000 + rng_seed)
    rows = []
    for p, px in paths.items():
        n = len(px) - 288
        ts = T0 + np.arange(n) * BAR
        for h, b in HB.items():
            rows.append(pd.DataFrame({
                "ts": ts, "pair": p, "horizon": h, "side": rng.choice([-1.0, 1.0], n),
                "conf": rng.uniform(0.5, 1.0, n), "p_up": 0.5,
                "fwd_ret": px[b:b + n] / px[:n] - 1.0, "y3": 1, "has_book": 0}))
    return dumps.Dump(seed=seed, run_id=f"synthetic_{seed}", df=pd.concat(rows, ignore_index=True))


def test_r24_is_the_brute_force_trailing_return_and_the_side_is_its_opposite():
    paths = _paths(12, rng_seed=1)
    d = _dump(paths)
    s = R.signal(d)
    assert len(s) == len(d.at(240))
    for p, px in paths.items():
        g = s[s["pair"] == p].sort_values("ts")
        i = ((g["ts"].to_numpy() - T0) // BAR).astype(int)
        r = g["r"].to_numpy()
        assert np.isnan(r[i < 288]).all() and not g["ok"].to_numpy()[i < 288].any()   # the first day
        late = i >= 288
        assert np.allclose(r[late], px[i[late]] / px[i[late] - 288] - 1.0, atol=1e-12)
        assert g["ok"].to_numpy()[late].all()
    rd, s2 = R.rev_dump(d)
    h = rd.at(240)
    ok = s2["ok"].to_numpy()
    assert np.allclose(h["conf"].to_numpy()[ok], np.abs(s2["r"].to_numpy()[ok]))
    assert (h["side"].to_numpy()[ok] == -np.sign(s2["r"].to_numpy()[ok])).all()
    assert (h["conf"].to_numpy()[~ok] == -1.0).all() and (h["side"].to_numpy()[~ok] == 0.0).all()
    # nothing else moved: every fwd_ret, the other heads' conf and side, and the original dump
    assert np.array_equal(rd.df["fwd_ret"].to_numpy(), d.df["fwd_ret"].to_numpy())
    other = (d.df["horizon"] != 240).to_numpy()
    assert np.array_equal(rd.df["conf"].to_numpy()[other], d.df["conf"].to_numpy(np.float64)[other])
    assert d.at(240)["conf"].min() >= 0.5


def test_the_signal_uses_no_bar_after_the_entry():
    paths = _paths(12, rng_seed=2)
    cut = 8 * 288                                                   # change every price after this bar
    moved = {p: np.concatenate([px[:cut + 1], px[cut + 1:] * 1.5]) for p, px in paths.items()}
    a, b = R.signal(_dump(paths)), R.signal(_dump(moved))
    upto = (a["ts"].to_numpy() <= T0 + cut * BAR)
    assert upto.sum() > 0 and np.array_equal(a["r"].to_numpy()[upto], b["r"].to_numpy()[upto], equal_nan=True)
    after = ~upto & a["ok"].to_numpy()
    assert not np.allclose(a["r"].to_numpy()[after], b["r"].to_numpy()[after])


def test_the_cut_is_the_kth_largest_over_all_bars_and_trades_are_the_rule():
    d = _dump(_paths(15, rng_seed=3))
    regimes = {d.seed: regime.build(d.df)}
    t, thr, s = R.run_rev(d, SIZED, regimes)
    n = len(s)
    k = int(round(n * 0.02))
    assert np.isclose(thr, np.sort(s["rank"].to_numpy())[n - k]) and thr > 0
    key = s.set_index(["pair", "ts"])
    got = key.loc[list(zip(t["pair"].astype(str), t["entry_ts"]))]
    assert (got["rank"].to_numpy() >= thr).all() and got["ok"].all()
    assert (t["side"].to_numpy() == -np.sign(got["r"].to_numpy())).all()
    assert (t["entry_ts"].to_numpy() >= T0 + DAY).all()            # none in the first 24 hours
    assert (t["exit_ts"] - t["entry_ts"] == 48 * BAR).all()
    for _, g in t.groupby(t["pair"].astype(str)):                  # serial per pair
        g = g.sort_values("entry_ts")
        assert (g["entry_ts"].to_numpy()[1:] >= g["exit_ts"].to_numpy()[:-1]).all()
    assert set(np.round(t["size"].to_numpy() * 3).astype(int)) <= {1, 2, 3, 4, 5}


def test_rev_does_not_depend_on_the_model_so_seeds_agree():
    paths = _paths(15, rng_seed=4)
    a, b = _dump(paths, "F0s1", rng_seed=1), _dump(paths, "F0s2", rng_seed=2)
    assert not np.array_equal(a.at(240)["conf"].to_numpy(), b.at(240)["conf"].to_numpy())
    ra, rb = R.score_seed(a, SIZED), R.score_seed(b, SIZED)
    assert R.same_ledger(ra["rev"], rb["rev"])[0]
    assert not R.same_ledger(ra["incumbent"], rb["incumbent"])[0]
    broken = rb["rev"].copy()
    broken.loc[broken.index[0], "size"] += 1.0
    assert not R.same_ledger(ra["rev"], broken)[0]
    assert not R.same_ledger(ra["rev"], rb["rev"].iloc[1:])[0]
    rep = R.replicate(ra["rev"], ["F0s1", "F0s2", "F0s3"])
    assert len(rep) == 3 * len(ra["rev"]) and set(rep["seed"]) == {"F0s1", "F0s2", "F0s3"}


def test_a_planted_reversal_is_found_a_continuation_loses_and_noise_gives_neither_word():
    # reversal: about a fifth of the last day's move comes back over four hours
    d = _dump(_paths(60, rng_seed=5, pull=0.2))
    r = R.score_seed(d, SIZED)
    g = D.gpt(r["rev"])
    assert g["G"]["mean_bps"] > 20 and R.word_1(g) == "A PLAIN REVERSAL IS PAID"
    dd = R.contrast(r["incumbent"], r["rev"])                       # the coin-flip "model" against it
    assert dd["diff_bps"] < 0 and R.word_2(dd) == "THE PLAIN RULE DOES BETTER"
    assert R.net_rate(r["rev"])["mean_bps"] < g["G"]["mean_bps"]    # a cost was charged
    # continuation: the rule is on the wrong side
    d = _dump(_paths(60, rng_seed=6, pull=-0.1))
    g = D.gpt(R.score_seed(d, SIZED)["rev"])
    assert g["G"]["mean_bps"] < -10 and R.word_1(g) == "NOT SEEN WITHOUT THE MODEL"
    # noise: neither word
    d = _dump(_paths(60, rng_seed=7))
    r = R.score_seed(d, SIZED)
    g = D.gpt(r["rev"])
    assert abs(g["T"]["mean_bps"]) < 3 * g["T"]["se_bps"] and R.word_1(g) == "NOT SEEN WITHOUT THE MODEL"
    assert R.word_2(R.contrast(r["incumbent"], r["rev"], net=False)) == "NOT DISTINGUISHED"


def test_words():
    def g(lo):
        return {"T": {"lo95_bps": lo}}
    assert R.word_1(g(0.1)) == "A PLAIN REVERSAL IS PAID"
    assert R.word_1(g(0.0)) == R.word_1(g(float("nan"))) == "NOT SEEN WITHOUT THE MODEL"
    assert R.word_2({"lo95_bps": 0.1, "hi95_bps": 9.0}) == "THE MODEL ADDS TO THE PLAIN RULE"
    assert R.word_2({"lo95_bps": -9.0, "hi95_bps": -0.1}) == "THE PLAIN RULE DOES BETTER"
    assert R.word_2({"lo95_bps": -1.0, "hi95_bps": 1.0}) == "NOT DISTINGUISHED"
    assert R.word_2({"lo95_bps": 0.0, "hi95_bps": 0.0}) == "NOT DISTINGUISHED"
    assert R.word_2({"lo95_bps": float("nan"), "hi95_bps": float("nan")}) == "NOT DISTINGUISHED"


def test_contrast_by_hand_and_constants():
    from m3 import pairkey as P
    c = P.PAIR_COST_BPS
    day1, day2 = T0 + 48 * BAR, T0 + DAY + 48 * BAR
    inc = pd.DataFrame({"seed": "F0s1", "pair": ["SOLUSDT", "ZECUSDT"], "entry_ts": [T0, T0 + DAY],
                        "exit_ts": [day1, day2], "side": [1.0, -1.0], "size": [1.0, 2.0],
                        "signed_ret": [30e-4, 40e-4]})
    rev = pd.DataFrame({"seed": "F0s1", "pair": ["SOLUSDT"], "entry_ts": [T0], "exit_ts": [day1],
                        "side": [-1.0], "size": [1.0], "signed_ret": [-10e-4]})
    inc_net = (30 + 40 - c["SOLUSDT"] - 2 * c["ZECUSDT"]) / 3.0
    rev_net = -10 - c["SOLUSDT"]
    got = R.contrast(inc, rev)
    assert np.isclose(got["diff_bps"], inc_net - rev_net) and got["clusters"] == 2
    assert np.isclose(R.contrast(inc, rev, net=False)["diff_bps"], 70 / 3.0 + 10)
    assert np.isclose(R.net_rate(rev)["mean_bps"], rev_net)
    assert R.LOOKBACK == 1440 and R.HORIZON == 240 and SIZED["coverage"] == 0.02
    assert R.EXPLORE_FOLDS == ("F0", "F1") and R.CONFIRM_FOLDS == ("F2", "F3")
    assert R.RECORDED_GPT == {("F0", "F1"): (40.75, -13.97, 54.72), ("F2", "F3"): (43.74, -1.46, 45.20)}
    assert set(R.VARIANTS) == {"signal one bar stale", "coverage 0.05", "coverage 0.10", "every enterable bar",
                               "cut per pair (2 % of each)", "lookback 240 minutes"}


def test_the_largest_day_is_found_and_dropped():
    t = pd.DataFrame({"pair": "SOLUSDT", "entry_ts": [T0, T0 + DAY, T0 + DAY + BAR, T0 + 2 * DAY],
                      "exit_ts": [T0 + 48 * BAR, T0 + DAY + 48 * BAR, T0 + DAY + 49 * BAR, T0 + 2 * DAY + 48 * BAR],
                      "side": 1.0, "size": 1.0, "signed_ret": [50e-4, -40e-4, -30e-4, 60e-4]})
    day = R.largest_day(t)                                          # day 2: |−40 − 30| beats 50 and 60
    assert pd.Timestamp(day) == pd.Timestamp(T0 + DAY, tz="UTC")
    rest = R.drop_day(t, day)
    assert len(rest) == 2 and np.allclose(rest["signed_ret"], [50e-4, 60e-4])


def test_variants_are_what_their_names_say():
    paths = _paths(20, rng_seed=8)
    d = _dump(paths)
    regimes = {d.seed: regime.build(d.df)}
    base = R.signal(d)
    # one bar stale: the value attached to t is the one known at t − 5 min
    lag = R.signal(d, lag_bars=1)
    m = base.merge(lag, on=["pair", "ts"], suffixes=("", "_lag"))
    prev = base.assign(ts=base["ts"] + BAR)[["pair", "ts", "r"]].rename(columns={"r": "r_prev"})
    m = m.merge(prev, on=["pair", "ts"], how="left")
    both = m["ok_lag"].to_numpy()
    assert both.sum() > 1000 and np.array_equal(m["r_lag"].to_numpy()[both], m["r_prev"].to_numpy()[both])
    # every enterable bar: no trade without a side, and the pairs are busy back to back
    t, thr, s = R.run_rev(d, SIZED, regimes, coverage="all")
    assert thr > 0 and (t["side"] != 0).all()
    n_days_tradable = 20 - 1 - 1                                    # a day of future, a day of lookback
    assert len(t) >= len(PAIRS) * (n_days_tradable * 6 - 2)
    # wider coverage takes more bars
    t2, thr2, _ = R.run_rev(d, SIZED, regimes)
    t5, thr5, _ = R.run_rev(d, SIZED, regimes, coverage=0.05)
    assert thr5 < thr2 and len(t5) > len(t2)
    # the per-pair cut takes about 2 % of each pair's own bars; the pooled one need not
    _, thr_pp, s_pp = R.run_rev(d, SIZED, regimes, per_pair=True)
    share = (s_pp.assign(g=s_pp["rank"] >= thr_pp).groupby("pair")["g"].mean())
    assert (np.abs(share - 0.02) < 0.004).all()
    # the 240-minute lookback is the D3 mirror: the trailing 4-hour return
    s4 = R.signal(d, lookback=240)
    px = paths["SOLUSDT"]
    g = s4[(s4["pair"] == "SOLUSDT") & s4["ok"]].sort_values("ts")
    i = ((g["ts"].to_numpy() - T0) // BAR).astype(int)
    assert np.allclose(g["r"].to_numpy(), px[i] / px[i - 48] - 1.0, atol=1e-12)


def test_annotate_reads_the_incumbents_ledger_against_the_move():
    d = _dump(_paths(20, rng_seed=9))
    r = R.score_seed(d, SIZED, variants=True)
    inc = r["incumbent"]
    assert set(r["variants"]) == set(R.VARIANTS)
    h = inc[inc["has_r24"]]
    assert len(h) > 50
    assert (h["against"] == (np.sign(h["side"]) == -np.sign(h["r24"]))).all()
    assert np.allclose(h["rev_signed"], -np.sign(h["r24"]) * h["size"] * h["fwd_ret"])
    # with the model's side against the move the two signed returns agree; with it, they are opposite
    assert np.allclose(h.loc[h["against"], "rev_signed"], h.loc[h["against"], "signed_ret"])
    assert np.allclose(h.loc[~h["against"], "rev_signed"], -h.loc[~h["against"], "signed_ret"])
    assert (h["in_top"] == (h["r24"].abs() >= r["thr"])).all()
    assert r["gated"] >= int(round(r["bars"] * 0.02)) and r["compound"] < R.COMPOUND_TOL
    assert r["enterable"] == r["bars"] - len(PAIRS) * 288


def test_report_refuses_the_decision_folds_without_the_flag(capsys=None):
    import m3.walkforward as wf
    saved = (dumps.ERA, wf.require_walkforward_era, wf.registry_state, dumps.missing_runs)
    try:
        dumps.ERA = "walkforward_x8"
        wf.require_walkforward_era = lambda: None
        wf.registry_state = lambda: "(registry)"
        dumps.missing_runs = lambda: []
        assert R.report(SIZED, stage="confirm", exploration_recorded=False) == 2
        dumps.ERA = "walkforward"
        assert R.report(SIZED, stage="explore") == 2
    finally:
        dumps.ERA, wf.require_walkforward_era, wf.registry_state, dumps.missing_runs = saved


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
