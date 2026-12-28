"""R129 (ft2/tradfi.py, `wncheck | wnread`): R109's rule on the US stock perpetuals' weeknights before F6 — the night calendar against
a hand list, the feature's cut at T1 (book A) and at the open (book B), the rule and the funding mask, the dividend line, the shuffle,
a planted comeback that clears and confirms and none that does not, and C locked behind E's line — on planted bars. And R130 (`wcread`):
the same rule with the side turned round on half C alone — the mirror, a planted continuation that confirms, a planted comeback that does
not, the void before any mean on a cell mismatch, the guards."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ft2 import tradfi as tf

NAMES = [f"N{i:02d}USDT" for i in range(12)]
START, STOP = pd.Timestamp("2026-05-25", tz="UTC"), pd.Timestamp("2026-07-18", tz="UTC")


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_the_night_calendar_against_a_hand_list():
    n = tf.wn_nights()
    assert len(n) == 124 and n.day.min() == date(2026, 1, 28) and n.day.max() == date(2026, 9, 10)
    assert all(d.weekday() < 4 for d in n.day)                                                   # Monday … Thursday evenings only
    days = set(n.day)
    # a holiday takes the night that would open on it and the night that closes on it
    for gone in (date(2026, 4, 2), date(2026, 5, 25), date(2026, 6, 18), date(2026, 7, 2), date(2026, 9, 7), date(2026, 2, 16), date(2026, 2, 13)):
        assert gone not in days
    for there in (date(2026, 5, 26), date(2026, 6, 30), date(2026, 7, 1), date(2026, 9, 8)):
        assert there in days
    assert n[n.half == "E"].day.max() == date(2026, 6, 30) and n[n.half == "C"].day.min() == date(2026, 7, 1)
    assert n.half.value_counts().to_dict() == {"E": 84, "C": 40}
    s = n.set_index("day").loc[date(2026, 6, 30)]                                                # summer clock: New York = UTC − 4
    assert s.t0 == ts("2026-06-30 20:00") and s.open == ts("2026-07-01 13:30") and s.t1A == s.teA == ts("2026-07-01 11:30") and s.txA == ts("2026-07-01 14:30")
    assert s.t1B == s.teB == ts("2026-07-01 13:30") and s.txB == ts("2026-07-01 19:55")
    w = n.set_index("day").loc[date(2026, 1, 28)]                                                # winter clock: UTC − 5
    assert w.t0 == ts("2026-01-28 21:00") and w.open == ts("2026-01-29 14:30") and w.txB == ts("2026-01-29 20:55")
    assert (n.txB + tf.BAR + tf.WN_MARGIN <= tf.END).all()                                       # nothing of F6
    # E's last exit bar closes exactly where C's first night begins: E's frame holds no bar of a C night's hold
    assert n[n.half == "E"].txB.max() + tf.BAR == n[n.half == "C"].t0.min()


def test_the_dividend_twin_and_the_funding_hole():
    grid = pd.date_range("2026-06-01", "2026-06-10", freq="4h", tz="UTC")
    a, z = ts("2026-06-09 11:35"), ts("2026-06-09 14:35")
    assert tf.wn_fund_ok(grid, a, z)
    assert not tf.wn_fund_ok(grid.delete(grid.get_loc(ts("2026-06-09 12:00"))), a, z)             # the stamp due inside the hold is missing
    assert not tf.wn_fund_ok(grid[grid < ts("2026-06-08 12:00")], a, z)                          # the rows stop a day before the entry
    assert not tf.wn_fund_ok(grid[:2], a, z)
    twin = grid.insert(0, ts("2026-06-09 00:00:01")).sort_values()                               # a dividend's second stamp, the evening before
    assert tf.wn_dividend(twin, ts("2026-06-08 20:00"), ts("2026-06-09 20:00")) and not tf.wn_dividend(grid, ts("2026-06-08 20:00"), ts("2026-06-09 20:00"))
    assert not tf.wn_dividend(twin, ts("2026-06-09 04:00"), ts("2026-06-09 20:00"))               # outside the window: not this night's
    assert tf.wn_fund_ok(twin, a, z)                                                             # the twin does not break the interval
    eight = pd.date_range("2026-06-01", "2026-06-10", freq="8h", tz="UTC")
    assert tf.wn_fund_ok(eight, a, z)                                                            # an 8-hour name: nothing is due inside (A)'s hold


def planted(comeback: float, seed: int = 7):
    """Twelve names on 5m bars: a common walk × the name's beta + a little noise; each night every name gets an own shock between T0 and
    T1, of which `comeback` returns — half between (A)'s entry and the open, half in the hour after it."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(START, STOP, freq="5min", tz="UTC", inclusive="left")
    common = np.cumsum(rng.normal(0, 3e-4, len(t)))
    beta = np.linspace(0.6, 1.6, len(NAMES))
    lp = {s: np.log(100.0) + beta[i] * common + np.cumsum(rng.normal(0, 1e-4, len(t))) for i, s in enumerate(NAMES)}
    nights = tf.wn_nights()
    nights = nights[(nights.t0 >= START) & (nights.txB + tf.BAR <= STOP)]
    pos = pd.Series(np.arange(len(t)), index=t)
    for n in nights.itertuples():
        shock = rng.normal(0, 1e-2, len(NAMES))
        i0, i1 = pos[n.t0 + pd.Timedelta(hours=1)], pos[n.t1A - pd.Timedelta(hours=1)]
        ja, jo, jb = pos[n.teA + tf.BAR], pos[n.open], pos[n.open + pd.Timedelta(hours=1)]
        for i, s in enumerate(NAMES):
            add = np.zeros(len(t))
            add[i0:i1] = np.linspace(0, shock[i], i1 - i0)
            add[i1:] = shock[i]
            back = np.zeros(len(t))
            back[ja:jo] = np.linspace(0, -comeback * shock[i] / 2, jo - ja)
            back[jo:jb] = np.linspace(-comeback * shock[i] / 2, -comeback * shock[i], jb - jo)
            back[jb:] = -comeback * shock[i]
            lp[s] = lp[s] + add + back
    perp = pd.concat([pd.DataFrame({"symbol": s, "open_time": t, "close": np.exp(v), "high": np.exp(v) * 1.0005, "low": np.exp(v) * 0.9995, "volume": 1e3, "quote_volume": 1e5})
                      for s, v in lp.items()], ignore_index=True)
    stamps = pd.date_range(START, STOP, freq="4h", tz="UTC")
    fund = pd.concat([pd.DataFrame({"symbol": s, "ts": stamps, "rate": 1e-5}) for s in NAMES], ignore_index=True)
    nm = pd.DataFrame({"symbol": NAMES, "utype": "EQUITY", "onboard": START})
    return nm, perp, fund, nights


def wire(monkeypatch, tmp_path, world):
    nm, perp, fund, nights = world
    calls = []

    def frames(cut=None):
        calls.append(cut)
        p, f = perp, fund
        if cut is not None:
            p, f = perp[perp.open_time <= cut].reset_index(drop=True), fund[fund.ts <= cut + tf.BAR].reset_index(drop=True)
        return nm, p, f, tf.closures("EQUITY", date(2025, 12, 1), tf.END.date())

    def costs(p, coef=None):
        d = p.assign(day=p.open_time.dt.normalize())[["symbol", "day"]].drop_duplicates()
        return d.assign(leg=1.3)

    plan_md = tmp_path / "PLAN.md"
    plan_md.write_text("### R129 — REGISTERED 2026-12-28 (a planted heading)\n")
    monkeypatch.setattr(tf, "wn_frames", frames)
    monkeypatch.setattr(tf, "cost_rows", costs)
    monkeypatch.setattr(tf, "wn_nights", lambda end=tf.END: nights.reset_index(drop=True))
    monkeypatch.setattr(tf, "R129", tmp_path / "r129")
    monkeypatch.setattr(tf, "PLAN_MD", plan_md)
    monkeypatch.setenv("FT2_COMMIT", "planted")
    return calls


@pytest.fixture(scope="module")
def world_back():
    return planted(0.6)


@pytest.fixture(scope="module")
def world_none():
    return planted(0.0)


def test_the_feature_is_cut_at_t1_and_at_the_open_and_the_check_reads_no_exit_price(world_back):
    nm, perp, fund, nights = world_back
    cal = tf.closures("EQUITY", date(2025, 12, 1), tf.END.date())
    n = nights[nights.day == date(2026, 6, 23)]
    plan = tf.wn_plan(nm, n)
    c, dropped = tf.wn_cells(plan, perp, cal, fund, labels=False)
    assert len(c) == 12 and not dropped and not ({"pxA", "pxB", "rA", "rB", "hA", "hB"} & set(c.columns))
    n0 = n.iloc[0]
    p2 = perp.copy()
    after_t1 = p2.open_time >= n0.t1A                                 # a bar that OPENS at T1 closes after it: it may not move x of book A
    p2.loc[after_t1, "close"] *= 1.07
    c2, _ = tf.wn_cells(plan, p2, cal, fund, labels=False)
    assert np.allclose(c2.xA, c.xA) and not np.allclose(c2.xB, c.xB)
    p3 = perp.copy()
    p3.loc[(p3.open_time >= n0.open) & (p3.symbol == NAMES[3]), "close"] *= 1.07
    c3, _ = tf.wn_cells(plan, p3, cal, fund, labels=False)
    assert np.allclose(c3.xA, c.xA) and np.allclose(c3.xB, c.xB)
    # the labels: entry at the close of the bar that opens at T1 / at the open, exit at the close of the bar that opens at open + 1 h / 15:55
    cl, _ = tf.wn_cells(plan, perp, cal, fund, labels=True)
    P = perp[perp.symbol == NAMES[0]].set_index("open_time").close
    r0 = cl[cl.symbol == NAMES[0]].iloc[0]
    assert np.isclose(r0.rA, np.log(P[n0.txA] / P[n0.teA]) * 1e4) and np.isclose(r0.rB, np.log(P[n0.txB] / P[n0.teB]) * 1e4)
    assert np.isclose(r0.mA, np.log(P[n0.t1A - tf.BAR] / P[n0.t0 - tf.BAR]) * 1e4) and np.isclose(r0.mB, np.log(P[n0.open - tf.BAR] / P[n0.t0 - tf.BAR]) * 1e4)
    others = cl[cl.symbol != NAMES[0]]
    assert np.isclose(r0.hA, r0.rA - r0.beta * others.rA.mean()) and np.isclose(r0.xA, r0.mA - r0.beta * others.mA.mean())


def test_the_rule_the_hole_and_the_dividend(world_back):
    nm, perp, fund, nights = world_back
    cal = tf.closures("EQUITY", date(2025, 12, 1), tf.END.date())
    n = nights[nights.day == date(2026, 6, 23)]
    n0 = n.iloc[0]
    plan = tf.wn_plan(nm, n)
    legs = perp.assign(day=perp.open_time.dt.normalize())[["symbol", "day"]].drop_duplicates().assign(leg=1.3)
    c, _ = tf.wn_cells(plan, perp, cal, fund, labels=True)
    c = tf.wn_price(c, legs, fund)
    s = tf.wn_sides(c, "A")
    assert (s == -1).sum() == (s == 1).sum() == 2                                                # twelve cells: k = 2 a side
    assert set(c.symbol[s == -1]) == set(c.sort_values("xA").symbol.iloc[-2:]) and set(c.symbol[s == 1]) == set(c.sort_values("xA").symbol.iloc[:2])
    assert np.allclose(c.legsA, 2.6) and np.allclose(c.fundA, 0.1) and np.allclose(c.fundB, 0.2) and c.fokA.all() and (c.nocostA == 0).all()      # (A): the 12:00 stamp; (B): 16:00 and 20:00 — R109's (a, z], the stamp AT the exit bar's close is charged
    top = c.sort_values("xA").symbol.iloc[-1]
    f2 = fund[~((fund.symbol == top) & (fund.ts == ts("2026-06-24 12:00")))]                     # the stamp inside (A)'s hold of the highest x is missing
    c2 = tf.wn_price(tf.wn_cells(plan, perp, cal, f2, labels=True)[0], legs, f2)
    s2 = tf.wn_sides(c2, "A")
    assert s2[(c2.symbol == top).to_numpy()][0] == 0 and (s2 == -1).sum() == 1 and (s2 == 1).sum() == 2      # out after the ranking — nobody takes its place
    f3 = pd.concat([fund, pd.DataFrame({"symbol": [NAMES[5]], "ts": [ts("2026-06-24 00:00:01")], "rate": [-2e-3]})], ignore_index=True)
    c3, d3 = tf.wn_cells(plan, perp, cal, f3, labels=False)
    assert NAMES[5] not in set(c3.symbol) and d3 == [{"symbol": NAMES[5], "night": "2026-06-23", "why": "dividend adjustment"}] and len(c3) == 11
    p4 = perp.copy()
    p4.loc[(p4.symbol == NAMES[7]) & (p4.open_time == n0.txB), "quote_volume"] = 0.0             # an untraded exit bar: not a cell, for either book
    c4, d4 = tf.wn_cells(plan, p4, cal, fund, labels=False)
    assert NAMES[7] not in set(c4.symbol) and d4[0]["why"] == "a bar missing or untraded"
    nine = tf.wn_price(c[c.symbol.isin(NAMES[:9])].reset_index(drop=True), legs, fund)
    assert not tf.wn_sides(nine, "A").any()                                                      # under the floor of ten: no book that night


def test_a_planted_comeback_clears_e_and_confirms_on_c(world_back, monkeypatch, tmp_path, capsys):
    calls = wire(monkeypatch, tmp_path, world_back)
    with pytest.raises(SystemExit, match="no passed label-free check"):
        tf.wnread()
    tf.wncheck()
    chk = json.loads((tmp_path / "r129" / "check.json").read_text())
    assert chk["pass"] and set(chk["halves"]) == {"E", "C"} and chk["mde_E"]["A"]["mde"] > 0
    assert chk["halves"]["E"]["book_A"]["positions"] == 4 * chk["halves"]["E"]["nights_that_enter (n >= 10)"]
    assert chk["halves"]["E"]["book_A"]["share_of_entry_bars_under_the_order"] == 0.0 and chk["halves"]["E"]["book_A"]["positions_out_for_a_funding_hole"] == []
    assert not (tmp_path / "r129" / "read.json").exists()
    out = capsys.readouterr().out
    assert "M_net" not in out and "net of all" not in out                                        # the check prints no mean
    tf.wnread()
    rec = json.loads((tmp_path / "r129" / "read.json").read_text())
    assert rec["E"]["books"]["A"]["verdict"] == "CLEARS" and rec["E"]["books"]["A"]["M_gross"] > 30 and "A" in rec["cleared_E"]
    assert rec["verdict"] == "CONFIRMED" and rec["C"]["books"]["A"]["verdict"] == "CONFIRMED" and set(rec["C"]["books"]) == set(rec["cleared_E"])
    assert (tmp_path / "r129" / "c_cells.parquet").exists()
    e = pd.read_parquet(tmp_path / "r129" / "e_cells.parquet")
    assert set(e.half) == {"E"} and e.night.max() == "2026-06-30"
    with pytest.raises(SystemExit, match="is READ"):
        tf.wnread()
    with pytest.raises(SystemExit, match="is READ"):
        tf.wncheck()


def test_no_comeback_does_not_clear_and_c_is_never_computed(world_none, monkeypatch, tmp_path):
    calls = wire(monkeypatch, tmp_path, world_none)
    halves = []
    real = tf._wn_half
    monkeypatch.setattr(tf, "_wn_half", lambda half, nights, books: (halves.append(half), real(half, nights, books))[1])
    tf.wncheck()
    n_check = len(calls)
    tf.wnread()
    rec = json.loads((tmp_path / "r129" / "read.json").read_text())
    assert halves == ["E"] and rec["cleared_E"] == [] and isinstance(rec["C"], str) and rec["C"].startswith("NOT READ")
    assert rec["verdict"] in ("NOT DETECTABLE", "UNDER THE BAR") and all(rec["E"]["books"][b]["verdict"] != "CLEARS" for b in "AB")
    assert not (tmp_path / "r129" / "c_cells.parquet").exists()
    assert calls[n_check:] == [ts("2026-07-01 19:55")]                                           # the read loaded ONE frame, and it ends with E's last exit bar


def test_the_guards(monkeypatch, tmp_path):
    monkeypatch.setattr(tf, "R129", tmp_path / "r129")
    monkeypatch.delenv("FT2_COMMIT", raising=False)
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        tf.wncheck()
    monkeypatch.setenv("FT2_COMMIT", "x")
    draft = tmp_path / "PLAN.md"
    draft.write_text("### R129 — DRAFT (not registered)\n")
    monkeypatch.setattr(tf, "PLAN_MD", draft)
    with pytest.raises(SystemExit, match="no '### R129 — REGISTERED' heading"):
        tf.wnread()
    assert tf.verdict129c({"M_net": 5.0, "t_w": 1.7, "p_net": 0.04}) == "CONFIRMED" and tf.verdict129c({"M_net": 5.0, "t_w": 1.6, "p_net": 0.01}) == "NOT CONFIRMED"
    assert tf.verdict129c({"M_net": -1.0, "t_w": 3.0, "p_net": 0.0}) == "NOT CONFIRMED" and tf.verdict129c({"M_net": 5.0, "t_w": 3.0, "p_net": 0.06}) == "NOT CONFIRMED"


# ----- R130 (`wcread`): R129's rule with the side turned round, once, on R129's unread half C -----

@pytest.fixture(scope="module")
def world_on():
    return planted(-0.6)                                                                         # the night's own move goes ON after the entry


def wire130(monkeypatch, tmp_path, world):
    """R129's planted wiring, its label-free check run, then R130's heading and folder; the registration's counts taken from that check."""
    calls = wire(monkeypatch, tmp_path, world)
    tf.wncheck()
    tf.PLAN_MD.write_text("### R129 — READ ONCE (planted). REGISTERED (planted)\n### R130 — REGISTERED 2026-12-28 (a planted heading)\n")
    monkeypatch.setattr(tf, "R130", tmp_path / "r130")
    cc = json.loads((tmp_path / "r129" / "check.json").read_text())["halves"]["C"]
    plan = {"cells": cc["cells_on_entering_nights"], "nights": cc["nights_that_enter (n >= 10)"], "positions_A": cc["book_A"]["positions"], "positions_B": cc["book_B"]["positions"]}
    monkeypatch.setattr(tf, "PLAN130", plan)
    return calls, plan


def test_the_turned_side_is_the_fades_mirror(world_back):
    nm, perp, fund, nights = world_back
    cal = tf.closures("EQUITY", date(2025, 12, 1), tf.END.date())
    n = nights[nights.day == date(2026, 7, 7)]
    plan = tf.wn_plan(nm, n)
    legs = perp.assign(day=perp.open_time.dt.normalize())[["symbol", "day"]].drop_duplicates().assign(leg=1.3)
    c = tf.wn_price(tf.wn_cells(plan, perp, cal, fund, labels=True)[0], legs, fund)
    for b in "AB":
        fade, on = tf.wn_sides(c, b), tf.wn_sides(c, b, turn=tf.TURN130)
        assert np.array_equal(on, -fade) and (on == 1).sum() == (on == -1).sum() == 2
        assert set(c.symbol[on == 1]) == set(c.sort_values(f"x{b}").symbol.iloc[-2:]) and set(c.symbol[on == -1]) == set(c.sort_values(f"x{b}").symbol.iloc[:2])   # BUY the highest x
        kf, ko = tf.book(c, b, fade), tf.book(c, b, on)
        assert np.allclose(ko["gross"], -kf["gross"]) and np.allclose(ko["net"] + kf["net"], -2 * (2 * tf.FEE_BPS + 2.6 + tf.HEDGE_BPS))        # the costs do not turn; the funding does
    top = c.sort_values("xA").symbol.iloc[-1]
    f2 = fund[~((fund.symbol == top) & (fund.ts == ts("2026-07-08 12:00")))]                     # a funding hole in (A)'s hold of the highest x: out under either side
    c2 = tf.wn_price(tf.wn_cells(plan, perp, cal, f2, labels=True)[0], legs, f2)
    s2 = tf.wn_sides(c2, "A", turn=tf.TURN130)
    assert s2[(c2.symbol == top).to_numpy()][0] == 0 and (s2 == 1).sum() == 1 and (s2 == -1).sum() == 2


def test_a_planted_continuation_confirms_under_the_turned_side(world_on, monkeypatch, tmp_path, capsys):
    calls, plan = wire130(monkeypatch, tmp_path, world_on)
    n_check = len(calls)
    capsys.readouterr()                                                                          # the check's own lines are not the read's
    assert plan["nights"] == 9 and plan["cells"] == 108 and plan["positions_A"] == plan["positions_B"] == 36
    tf.wcread()
    rec = json.loads((tmp_path / "r130" / "read.json").read_text())
    a = rec["C"]["books"]["A"]
    assert rec["verdict"] == "CONFIRMS" and a["verdict"] == "CONFIRMS" and a["M_gross"] > 30 and a["M_net"] > 0 and a["t_w"] >= 2.0 and a["p_net"] <= 0.025
    assert a["positions"] == 36 and a["nights"] == 9 and rec["validity_2"]["cells"] == rec["validity_2"]["check"] == plan and rec["turn"] == -1.0
    mirror = rec["C"]["described"]["A"]["the_fade_on_C (R129's side, the mirror)"]
    assert np.isclose(mirror["M_gross"], -a["M_gross"], atol=0.06) and mirror["M_net"] < 0 and mirror["positions"] == 36
    cc = pd.read_parquet(tmp_path / "r130" / "c_cells.parquet")
    assert set(cc.half) == {"C"} and cc.night.min() == "2026-07-01" and (cc.sideA != 0).sum() == 36
    assert cc[cc.sideA == 1].xA.mean() > 0 > cc[cc.sideA == -1].xA.mean()                         # long the names that rose overnight
    assert calls[n_check:] == [None]                                                             # ONE frame, the whole of it; no E frame is cut for a label
    assert not (tmp_path / "r129" / "read.json").exists() and not (tmp_path / "r129" / "e_cells.parquet").exists()      # nothing of R129's is written
    out = capsys.readouterr().out
    assert out.index("validity (2), before any mean") < out.index("MDE (2.8") < out.index("net of all")
    with pytest.raises(SystemExit, match="R130 is READ"):
        tf.wcread()
    (tmp_path / "r129" / "read.json").write_text("{}")                                           # R129's own refusal still holds
    with pytest.raises(SystemExit, match="R129 is READ"):
        tf.wnread()


def test_a_planted_comeback_does_not_confirm_under_the_turned_side(world_back, monkeypatch, tmp_path):
    wire130(monkeypatch, tmp_path, world_back)
    tf.wcread()
    rec = json.loads((tmp_path / "r130" / "read.json").read_text())
    assert rec["verdict"] == "NOT DETECTABLE"
    for b in "AB":
        s = rec["C"]["books"][b]
        assert s["verdict"] == "NOT DETECTABLE" and s["M_net"] < 0 and s["p_net"] > 0.9
    assert rec["C"]["described"]["A"]["the_fade_on_C (R129's side, the mirror)"]["M_gross"] > 30


def test_the_turned_read_voids_before_any_mean_and_its_guards(world_none, monkeypatch, tmp_path, capsys):
    calls, plan = wire130(monkeypatch, tmp_path, world_none)
    capsys.readouterr()
    monkeypatch.setattr(tf, "PLAN130", {**plan, "cells": plan["cells"] + 1})                     # the registration's count is not the check's
    with pytest.raises(SystemExit, match="VOID before M"):
        tf.wcread()
    monkeypatch.setattr(tf, "PLAN130", None)
    chk = tmp_path / "r129" / "check.json"
    ck = json.loads(chk.read_text())
    ck["halves"]["C"]["book_B"]["positions"] += 1                                               # the cells are not the check's
    chk.write_text(json.dumps(ck))
    with pytest.raises(SystemExit, match="VOID before M"):
        tf.wcread()
    out = capsys.readouterr().out
    assert "net of all" not in out and "MDE" not in out and not (tmp_path / "r130").exists()     # voided before the shuffle and before any mean
    ck["pass"] = False
    chk.write_text(json.dumps(ck))
    with pytest.raises(SystemExit, match="no passed label-free check of R129"):
        tf.wcread()
    tf.PLAN_MD.write_text("### R130 — DRAFT (not registered)\n")
    with pytest.raises(SystemExit, match="no '### R130 — REGISTERED' heading"):
        tf.wcread()
    monkeypatch.delenv("FT2_COMMIT", raising=False)
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        tf.wcread()
    ok = {"M_net": 5.0, "p_net": 0.02, "t_w": 2.1, "half1_gross": 1.0, "half2_gross": 1.0, "p_gross": 0.01}
    assert tf.verdict130(ok) == "CONFIRMS"
    assert tf.verdict130({**ok, "t_w": 1.9}) == tf.verdict130({**ok, "p_net": 0.03}) == tf.verdict130({**ok, "half2_gross": -0.1}) == "NOT DETECTABLE"      # a confirmation's 1.645 is not enough
    assert tf.verdict130({**ok, "M_net": -1.0}) == "UNDER THE BAR" and tf.verdict130({**ok, "M_net": -1.0, "p_gross": 0.2}) == "NOT DETECTABLE"
    assert tf.PLAN130 is None and tf.T_130 == 2.0 and tf.P_130 == 0.025 and tf.TURN130 == -1.0
