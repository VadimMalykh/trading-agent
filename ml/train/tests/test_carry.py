"""C1 (docs/CARRY_STUDY.md) — the carry accounting on made-up series, before any real number.

Runs under pytest in `ml_trainer`, or directly: `./scripts/m3.sh tests/test_carry.py`.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from m3 import carry as C  # noqa: E402

T0 = pd.Timestamp("2026-01-01", tz="UTC")


def _grid(days: int, pairs=("AUSDT",), price=100.0, rate=1e-4, every=8) -> C.Grid:
    """Flat prices, `rate` settled every `every` hours on every pair, from hour 0."""
    H = 24 * days
    shape = (len(pairs), H)
    r = np.zeros(shape)
    r[:, ::every] = rate
    return C.Grid(T0, list(pairs), np.full(shape, price), np.full(shape, price), np.full(shape, price),
                  r, np.zeros(len(pairs), dtype=np.int64))


def test_flat_baseline_gross_and_fees():
    g = _grid(60)
    A = C.always_on(g)
    assert abs(A["gross_ann"].iloc[0] - 0.1095) < 1e-12            # 0.01 % × 3 × 365
    prm = C.Params(enter=0.10, slots=1)
    res = C.simulate(g, prm)
    tr = res["trades"]
    assert len(tr) == 1 and tr["reason"].iloc[0] == "end"
    assert res["entries"] == [(7, "AUSDT")]                        # the first day with 7 days of history
    assert abs(tr["fees"].iloc[0] - 38e-4) < 1e-15                 # per dollar of spot: 2×(10+2) + 2×(5+2) bps
    assert abs(tr["gap"].iloc[0]) < 1e-15
    n_settle = len(range(24 * 7 + 8, 24 * 59 + 1 + 1, 8))          # stamped after entry (07d 01:00), ≤ exit (59d 01:00)
    assert abs(tr["funding"].iloc[0] - n_settle * 1e-4) < 1e-12
    want = 0.5 * (n_settle * 1e-4 - 38e-4)                         # one slot, two dollars of capital per dollar of spot
    assert abs(res["daily"].sum() - want) < 1e-12
    t = res["totals"]
    assert abs(res["daily"].sum() - (t["funding"] + t["gap"] - t["fees"])) < 1e-12


def test_gap_zero_when_legs_move_together():
    g = _grid(40)
    path = 100.0 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, g.hours)))
    path = np.minimum(path, 140.0)                                 # keep the stop out of this test
    g.spot[0], g.perp[0], g.high[0] = path, path + 0.0, path
    tr = C.simulate(g, C.Params(enter=0.10, slots=1))["trades"]
    assert len(tr) == 1 and abs(tr["gap"].iloc[0]) < 1e-12
    g.perp[0] = path + 1.0                                         # a constant spot–perp gap is no P&L either
    tr = C.simulate(g, C.Params(enter=0.10, slots=1, stop_mult=9.0))["trades"]
    assert abs(tr["gap"].iloc[0]) < 1e-12


def test_gap_sign():
    g = _grid(20)
    g.perp[0, 24 * 10:] = 101.0                                    # the perp ends 1 % above spot: the short loses it
    tr = C.simulate(g, C.Params(enter=0.10, slots=1))["trades"]
    assert abs(tr["gap"].iloc[0] - (-0.01)) < 1e-12


def test_negative_rate_is_a_cost():
    g = _grid(30)
    g.rate[0, 24 * 10:] = np.where(g.rate[0, 24 * 10:] != 0, -1e-4, 0.0)
    res = C.simulate(g, C.Params(enter=0.10, exit=-9.0, slots=1))  # never exits by the rule
    d = res["daily"]
    assert d.iloc[9] > 0 and d.iloc[12] < 0
    assert abs(d.iloc[12] - 0.5 * (-3e-4)) < 1e-12


def test_rule_exit_and_reentry_thresholds():
    g = _grid(40)
    g.rate[0, 24 * 12:] = 0.0                                      # funding stops on day 12
    res = C.simulate(g, C.Params(enter=0.10, exit=0.05, slots=1))
    tr = res["trades"]
    assert len(tr) == 1 and tr["reason"].iloc[0] == "rule"
    # a7 at day d sums the 168 h ending d 00:00; it falls under 5 % once fewer than 10 of 21 remain
    d_exit = tr["exit_h"].iloc[0] // 24
    assert C.a7(g, 0, d_exit, C.Params()) < 0.05 <= C.a7(g, 0, d_exit - 1, C.Params())


def test_no_lookahead():
    rng = np.random.default_rng(1)
    g = _grid(40, pairs=("AUSDT", "BUSDT", "CUSDT"))
    g.rate[:] = np.where(g.rate != 0, rng.normal(3e-4, 3e-4, g.rate.shape), 0.0)
    prm = C.Params(slots=2)
    cut = 20
    base = C.simulate(g, prm)
    g2 = C.Grid(g.t0, g.pairs, g.spot.copy(), g.perp.copy(), g.high.copy(), g.rate.copy(), g.first.copy())
    T = 24 * cut + prm.decision_hour
    g2.rate[:, T + 1:] = 5e-3                                      # every settlement after the decision
    g2.spot[:, T + 1:] *= 1.2
    g2.perp[:, T + 1:] *= 1.2
    g2.high[:, T:] *= 1.2
    alt = C.simulate(g2, prm)
    assert [e for e in base["entries"] if e[0] <= cut] == [e for e in alt["entries"] if e[0] <= cut]
    assert np.allclose(base["daily"].iloc[:cut + 1], alt["daily"].iloc[:cut + 1], atol=1e-15)
    assert any(e[0] <= cut for e in base["entries"])
    g2.rate[:, 24 * cut + 1:] = 5e-3                               # a7 itself: nothing stamped after cut 00:00
    assert all(C.a7(g, i, cut, prm) == C.a7(g2, i, cut, prm) for i in range(3))


def test_margin_stop_fires_the_bar_after():
    g = _grid(30)
    hh = 24 * 12 + 5
    g.high[0, hh] = 149.9
    res = C.simulate(g, C.Params(enter=0.10, slots=1))
    assert (res["trades"]["reason"] == "stop").sum() == 0
    g.high[0, hh] = 150.0
    g.perp[0, hh + 1:] = 150.0
    g.spot[0, hh + 1:] = 150.0
    res = C.simulate(g, C.Params(enter=0.10, slots=1))
    tr = res["trades"]
    first = tr.iloc[0]
    assert first["reason"] == "stop" and first["exit_h"] == hh + 1
    assert abs(first["gap"]) < 1e-12 and abs(first["max_rise"] - 0.5) < 1e-12
    assert len(tr) == 2 and tr.iloc[1]["entry_h"] == 24 * 13 + 1  # re-entry by the rule at the next decision


def test_slots_highest_first_and_never_replaced():
    g = _grid(40, pairs=("AUSDT", "BUSDT", "CUSDT"))
    for i, r in enumerate((2e-4, 3e-4, 4e-4)):                     # a7 ≈ 22 %, 33 %, 44 %
        g.rate[i] = np.where(g.rate[i] != 0, r, 0.0)
    g.rate[0, 24 * 15:] = np.where(g.rate[0, 24 * 15:] != 0, 9e-4, 0.0)   # A becomes the richest later
    res = C.simulate(g, C.Params(slots=2))
    assert res["entries"] == [(7, "CUSDT"), (7, "BUSDT")]
    assert set(res["trades"]["pair"]) == {"BUSDT", "CUSDT"} and (res["trades"]["reason"] == "end").all()
    assert int(res["used"].iloc[10]) == 2


def test_summary_and_verdict():
    g = _grid(400)
    res = C.simulate(g, C.Params(enter=0.10, slots=1))
    sm = C.summary(res)
    assert abs(sm["per_deployed"] - sm["full"] / sm["days_in"]) < 5e-3
    assert 0.045 < sm["per_deployed"] < 0.0548                     # ≈ 10.95 % ÷ 2 less one round trip
    assert C.verdict(0.30, 0.07) == "NOT WORTH BUILDING"
    assert C.verdict(0.20, 0.15) == "WORTH BUILDING"
    assert C.verdict(0.14, 0.20) == "MARGINAL" and C.verdict(0.20, 0.10) == "MARGINAL"


def test_parsers():
    raw = b"calc_time,funding_interval_hours,last_funding_rate\n1704067200004,8,0.00010000\n1704096000000,8,-0.00002\n"
    f = C.parse_funding(raw, "XUSDT")
    assert list(f["rate"]) == [1e-4, -2e-5] and f["ts"].iloc[0].year == 2024
    k = b"1704067200000,1,2,0.5,1.5,10,1704070799999,15,3,5,7,0\n"
    p = C.parse_klines(k, "XUSDT", factor=1000.0)
    assert p["open"].iloc[0] == 1000.0 and p["high"].iloc[0] == 2000.0
    k_us = b"1735689600000000,1,2,0.5,1.5,10,1735693199999999,15,3,5,7,0\n"
    assert C.parse_klines(k_us, "XUSDT")["open_time"].iloc[0] == pd.Timestamp("2025-01-01", tz="UTC")
    g = C.build_grid(f, p.assign(open_time=f["ts"].iloc[0].floor("h")), p.assign(open_time=f["ts"].iloc[0].floor("h")), ["XUSDT"])
    assert g.rate[0, 0] == 1e-4                                    # a stamp 4 ms past the hour lands in it


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
