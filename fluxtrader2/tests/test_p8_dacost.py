"""Decision DA2's arithmetic (`ft2/dacost.py`) on planted books: a window's leg is CY1's cell arithmetic; a book half as deep in the
first ten minutes reads the ratio a hand computes; a thin window falls back to the day's half-spread and says so; the verdict needs
an outside tier holding a quarter of a read's positions; the 24-hour move is D − 1's last close over D − 2's; the ladder check
recovers a planted entry / day ratio."""
import numpy as np
import pandas as pd

from ft2 import cxcost, dacost, ladder

K = pd.Series([0.58, 0.91, 0.67, 0.83, 0.96, 1.01], index=cxcost.F_LABELS)


def depth(day="2026-03-06", u02=40_000.0, u1=300_000.0, entry_scale=1.0):
    """A 30 s book for a day: every band constant, the first ten minutes scaled by `entry_scale`."""
    ts = pd.date_range(day, periods=2880, freq="30s")
    s = np.where(np.arange(2880) < 20, entry_scale, 1.0)
    return pd.DataFrame({-1.0: u1 * s, -0.2: u02 * s, 0.2: u02 * s, 1.0: u1 * s}, index=ts.strftime("%Y-%m-%d %H:%M:%S"))


def tape(day="2026-03-06", bps=3.6, entry_bps=None, entry_flips=1):
    ts = pd.date_range(day, periods=1440, freq="1min", tz="UTC")
    e = np.full(1440, bps)
    f = np.ones(1440, dtype=int)
    if entry_bps is not None:
        e[:10] = entry_bps
    f[:10] = entry_flips
    return pd.DataFrame({"ts": ts, "eff_spread_bps": e, "n_flips": f})


def test_leg_is_cy1s_cell_arithmetic_and_bounds_a_side_above_its_band():
    b = {"bid_02": 40_000.0, "ask_02": 25_000.0, "bid_1": 300_000.0, "ask_1": 200_000.0}
    h = 2.0
    o = dacost.leg(b, h, K)
    for n in cxcost.NOTIONALS:
        want = np.mean([float(cxcost.est_impact(n, u02, u1, h)) / K[cxcost.F_LABELS[np.searchsorted(cxcost.F_EDGES, n / u02, side="right") - 1]]
                        for u02, u1 in ((40_000.0, 300_000.0), (25_000.0, 200_000.0))])
        assert np.isclose(o[f"imp_{n}"], want) and np.isclose(o[f"leg_{n}"], h + want) and not o[f"cens_{n}"]
    thin = dacost.leg({"bid_02": 2_000.0, "ask_02": 40_000.0, "bid_1": 6_000.0, "ask_1": 300_000.0}, h, K, [10_000])
    assert thin["cens_10000"] and np.isfinite(thin["leg_10000"])                 # the bid side enters at its band's end, flagged
    side = float(cxcost.est_impact(6_000, 2_000.0, 6_000.0, h)) / K[">3"]
    assert np.isclose(thin["imp_10000"], np.mean([side, float(cxcost.est_impact(10_000, 40_000.0, 300_000.0, h)) / K["0.1-0.3"]]))


def test_a_book_half_as_deep_at_the_entry_reads_the_hand_ratio():
    # the day's median book is the constant one (20 of 2,880 snapshots are thinner); N = 10,000 ≤ U02 in both windows and the fill
    # fraction stays in one calibration bin (0.25 → 0.5 crosses 0.3: choose 60,000 → 0.167 and 0.333 … keep both inside 0.1–0.3)
    w, tp = depth(u02=80_000.0, u1=600_000.0, entry_scale=0.5), tape(bps=3.6)
    r = dacost.windows(w, tp, K)
    h = 3.6 / cxcost.TAPE_CAL / 2
    imp_day = 10_000 * (20 - h) / (2 * 80_000) / K["0.1-0.3"]
    imp_entry = 10_000 * (20 - h) / (2 * 40_000) / K["0.1-0.3"]
    assert np.isclose(r["day_leg_10000"], h + imp_day) and np.isclose(r["entry_leg_10000"], h + imp_entry)
    assert r["has_entry"] and r["entry_snaps"] == 20 and r["entry_own_spread"]              # all ten minutes carry a flip: its own spread, the same number
    assert np.isclose(r["hour_05"], h + imp_day) and np.isclose(r["hour_00"], h + imp_day)  # the hour's median is the constant book (20 of 120 thinner)


def test_the_entry_window_uses_its_own_spread_when_three_minutes_flip_else_the_days():
    w = depth(u02=80_000.0, u1=600_000.0)
    own = dacost.windows(w, tape(bps=3.6, entry_bps=7.2), K)
    assert own["entry_own_spread"] and np.isclose(own["entry_h"], 7.2 / cxcost.TAPE_CAL / 2) and own["entry_leg_10000"] > own["day_leg_10000"]
    none = dacost.windows(w, tape(bps=3.6, entry_bps=7.2, entry_flips=0), K)
    assert not none["entry_own_spread"] and np.isclose(none["entry_h"], none["day_h"]) and np.isclose(none["entry_leg_10000"], none["day_leg_10000"])
    assert dacost.windows(w.iloc[:50], tape(), K) is None                                  # under CX1's 100 snapshots: no day
    assert not dacost.windows(w.iloc[30:], tape(), K)["has_entry"]                         # the first quarter hour missing: no entry window


def test_verdict_needs_an_outside_tier_with_a_quarter_of_the_positions():
    assert [dacost.word(x) for x in (0.79, 0.81, 1.0, 1.25, 1.26)] == ["THICKER", "STANDS", "STANDS", "STANDS", "THINNER"]
    t = pd.DataFrame({"verdict": ["THINNER", "STANDS", "THINNER", "STANDS", "THICKER"]}, index=["<5M", "5-15M", "15-30M", "30-60M", ">60M"])
    sh = pd.DataFrame({"R100 base": [0.5, 0.2, 0.2, 0.05, 0.05], "R90": [0.0, 0.1, 0.24, 0.3, 0.36]}, index=t.index)
    assert dacost.verdict(t, sh) == ("DEFECTIVE FOR A 00:05 ENTRY", [">60M"])     # <5M is described only; 15-30M holds under a quarter of both
    sh.loc[">60M", "R90"] = 0.2
    assert dacost.verdict(t, sh) == ("STANDS", [])


def test_tiers_take_the_median_ratio_and_the_validity_compares_the_day_with_cy1():
    rows = []
    for i, (sym, dv, e) in enumerate([("A", 2e7, 6.0), ("B", 2e7, 9.0), ("C", 2e7, 7.5), ("D", 2e7, 7.0), ("E", 2e7, 8.0), ("F", 8e7, 3.0)]):
        rows.append({"list": "members", "symbol": sym, "day": f"2026-03-{i + 1:02d}", "day_leg_10000": 5.0, "entry_leg_10000": e, "day_imp_10000": 4.0, "entry_imp_10000": e - 1,
                     "day_h": 1.0, "entry_h": 1.0, "entry_own_spread": i % 2 == 0, "entry_cens_10000": False, "day_cens_10000": False,
                     "dollar_vol": dv, "spread_cal_bps": 2.0, "imp_10000": 4.0, **{f"{w}_leg_{n}": 1.0 for w in ("day", "entry") for n in (1_000, 2_500, 5_000)}})
    c = dacost.ratios(pd.DataFrame(rows))
    t = dacost.tiers(c)
    assert np.isclose(t.loc["15-30M", "ratio_10000"], 1.5) and t.loc["15-30M", "verdict"] == "THINNER" and t.loc["15-30M", "cells"] == 5
    assert np.isclose(t.loc[">60M", "ratio_10000"], 0.6) and t.loc[">60M", "verdict"] == "THICKER"
    assert np.isclose(t.loc["15-30M", "day_over_rebuilt_row"], 1.0) and np.isclose(dacost.tiers(c, divide=1.2).loc["15-30M", "ratio_10000"], 1.25)
    cy = c[["symbol", "day"]].assign(leg_meas_10000=5.0)
    assert dacost.validity_a(c, cy)["ok"]
    assert not dacost.validity_a(c, cy.assign(leg_meas_10000=5.0 + 1e-6))["ok"]            # not CY1's arithmetic
    assert not dacost.validity_a(c, cy.iloc[1:])["ok"]                                     # a cell only one side holds
    assert dacost.validity_b(c)["ok"] and not dacost.validity_b(c.assign(entry_leg_10000=[np.nan] * 2 + [1.0] * 4))["ok"]


def test_the_move_is_the_last_close_of_the_day_before_over_the_one_before_that():
    t = pd.date_range("2026-03-01", "2026-03-05 23:55", freq="5min", tz="UTC")
    px = 100.0 + np.arange(len(t)) * 0.0                                                   # flat, then planted last closes
    c = pd.DataFrame({"symbol": "AUSDT", "open_time": t, "close": px})
    c.loc[c["open_time"] == pd.Timestamp("2026-03-02 23:55", tz="UTC"), "close"] = 110.0
    c.loc[c["open_time"] == pd.Timestamp("2026-03-03 23:55", tz="UTC"), "close"] = 99.0
    c = c[c["open_time"].dt.day != 4]                                                      # the 4th has no bar
    lc = dacost.last_closes(c)
    cells = pd.DataFrame({"symbol": ["AUSDT"] * 3 + ["BUSDT"], "day": ["2026-03-04", "2026-03-03", "2026-03-05", "2026-03-04"]})
    m = dacost.moves(lc, cells)
    assert np.isclose(m[0], 99.0 / 110.0 - 1) and np.isclose(m[1], 110.0 / 100.0 - 1) and np.isnan(m[2]) and np.isnan(m[3])
    f = dacost.falling(pd.DataFrame({"symbol": [f"S{i}" for i in range(20)], "ratio_10000": np.linspace(1, 2, 20), "move": np.linspace(-0.2, 0.2, 20),
                                     "day_model": 1.0, "entry_model": 1.0, "day_leg_10000": 5.0}))
    assert f.loc["falling tenth", "n"] == 2 and f.loc["the other nine", "n"] == 18


def test_the_ladder_check_recovers_a_planted_entry_ratio():
    ts = pd.date_range("2026-08-06", periods=2 * 2880, freq="30s", tz="UTC")
    first = (np.arange(len(ts)) % 2880) < 20
    d = pd.DataFrame({"symbol": "XUSDT", "ts": ts, "spread_bps": 2.0, "usd_bid_02": np.where(first, 3e5, 6e5), "usd_ask_02": np.where(first, 3e5, 6e5),
                      "usd_bid_1": np.where(first, 3e6, 6e6), "usd_ask_1": np.where(first, 3e6, 6e6)})
    for n in dacost.LADDER_N:                                                              # the TRUE walk of an even book: h + N (20 − h) / (2 U02)
        for s in ("buy", "sell"):
            d[ladder.slip_col(s, n)] = 1.0 + n * 19.0 / (2 * d["usd_ask_02"])
    k1 = pd.Series(1.0, index=cxcost.F_LABELS)
    v = dacost.ladder_days(d, k1)
    assert len(v) == 2 * len(dacost.LADDER_N) and np.allclose(v["est_ratio"], v["true_ratio"])
    x = v[v["n"] == 250_000].iloc[0]
    assert np.isclose(x["true_ratio"], (1.0 + 250_000 * 19 / 6e5) / (1.0 + 250_000 * 19 / 12e5)) and np.isclose(x["f_day"], 250_000 / 6e5)
