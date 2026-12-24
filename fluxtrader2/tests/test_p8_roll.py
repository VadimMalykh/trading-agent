"""R125 (ft2/roll.py): the last free hour before a roll step — the stamp rule, the cut at the entry bar, the sides, the funding
guards, the book and the statistic (a planted walk clears, a planted jump at the stamp does not), the label-free check's frame and
the read's guards, on planted bars."""
import hashlib
from datetime import date, time, timedelta

import numpy as np
import pandas as pd
import pytest

from ft2 import roll as rl
from ft2 import tradfi as T

SIDE = {"CLUSDT": -1.0, "NATGASUSDT": 1.0, "BZUSDT": -1.0}
H = pd.Timedelta(hours=1)


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def pl_of(days):
    t = [T._utc(d, time(17), T.NY) for d in days]
    return pd.DataFrame({"day": days, "t": t, "r": [x + H for x in t]})


def world(days, names=("CLUSDT",), f=12.0, base=20.0, jump=0.0, walk=0.0, sd=0.0, seed=0, roll_days=None):
    """Per name 5m bars from the first day − 1 d to the last day + 2 d, the index flat at 100. The premium, in bps and in the name's
    direction (SIDE): `base` everywhere; on a roll day `jump` more from the bar that OPENS at the stamp S = T − 1 h (so the jump is
    inside the entry bar, before its close), then `walk` more, linearly over the ten bars that open S + 5 min … T − 10 min, kept to
    T + 3 h. `sd`: iid noise a bar on the perpetual, bps. Funding every four hours: SIDE × f at S on a roll day, 0.1 bps elsewhere."""
    rng = np.random.default_rng(seed)
    roll_days = list(days) if roll_days is None else roll_days
    idx = pd.date_range(ts(str(min(days))) - pd.Timedelta(days=1), ts(str(max(days))) + pd.Timedelta(days=2), freq="5min", inclusive="left")
    stamps = idx[(idx.hour % 4 == 0) & (idx.minute == 0)]
    P, X, F = {}, {}, {}
    for n in names:
        prem = np.full(len(idx), base)
        rate = pd.Series(0.1e-4, index=stamps)
        for d in roll_days:
            t = T._utc(d, time(17), T.NY)
            S = t - H
            k = np.clip(((idx - S) / pd.Timedelta(minutes=5)).to_numpy(), 0, 10) / 10.0          # 0 at the entry bar, 1 at the exit bar
            on = (idx >= S) & (idx < t + 3 * H)
            prem = np.where(on, base + jump + walk * k, prem)
            rate[S] = SIDE[n] * f * 1e-4
        px = 100.0 * np.exp(SIDE[n] * prem * 1e-4 + rng.normal(0, sd, len(idx)) * 1e-4)
        P[n] = pd.DataFrame({"high": px * 1.0002, "low": px * 0.9998, "close": px, "volume": 500.0, "quote_volume": 5e4}, index=idx.rename("open_time"))
        X[n] = pd.Series(100.0, index=idx.rename("open_time"))
        F[n] = rate
    return P, X, F


def legs_of(P, leg=2.0):
    return pd.DataFrame([{"symbol": n, "day": d, "leg": leg} for n, p in P.items() for d in sorted(set(p.index.normalize()))])


def summer(n):
    """n Mondays … Thursdays from 2026-05-04 (EDT: T = 21:00 UTC, the stamp 20:00)."""
    out, d = [], date(2026, 5, 4)
    while len(out) < n:
        if d.weekday() < 4:
            out.append(d)
        d += timedelta(days=1)
    return out


D0 = date(2026, 5, 6)
T0 = ts("2026-05-06 21:00")


def test_stamp_rule():
    f = pd.Series([1e-4, 2e-4, 12e-4, 30e-4], index=[ts("2026-05-06 12:00"), ts("2026-05-06 16:00"), ts("2026-05-06 20:00"), ts("2026-05-06 20:40")])
    S, fb, step = rl.stamp(f, T0)
    assert S == ts("2026-05-06 20:00") and abs(fb - 12.0) < 1e-9 and step == pd.Timedelta(hours=4)      # 20:40 is after T − 30 min: not S
    S, fb, _ = rl.stamp(pd.Series([7e-4], index=[ts("2026-05-06 20:30")]), T0)
    assert S == ts("2026-05-06 20:30") and abs(fb - 7.0) < 1e-9                                         # at T − 30 min exactly: it is S
    assert pd.isna(rl.stamp(f[f.index > ts("2026-05-06 20:30")], T0)[0])


def test_cell_cut_sides_and_the_label_free_frame():
    P, X, F = world([D0], names=("CLUSDT", "NATGASUSDT"), f=12.0, jump=7.0, walk=30.0)
    c = rl.cells(pl_of([D0]), P, X, F, names=["CLUSDT", "NATGASUSDT"]).set_index("symbol")
    for n in ("CLUSDT", "NATGASUSDT"):
        r = c.loc[n]
        assert r.why_out == "" and r.S == ts("2026-05-06 20:00") and r.entry_bar == ts("2026-05-06 20:00") and r.exit_bar == ts("2026-05-06 20:50")
        assert r.entry == P[n].close[ts("2026-05-06 20:00")] and r.exit == P[n].close[ts("2026-05-06 20:50")]       # the closes at S + 5 min and at T − 5 min
        assert r.pre == P[n].close[ts("2026-05-06 19:50")] and r.through == P[n].close[ts("2026-05-06 22:05")]     # the bars ending S − 5 min and R + 10 min
        assert abs(r.f - SIDE[n] * 12.0) < 1e-9 and r.stamps_in_hold == 0 and not r.stamp_hole and r.stamp_off_grid_s == 0
        assert abs(r.prem_audit - SIDE[n] * 57.0) < 1e-6                                                             # ln(perpetual / index) at the bar ending T − 5 min
    b = rl.book(rl.price(c.reset_index(), legs_of(P)))
    assert list(b["side"]) == [-1.0, 1.0]                                    # the shorts were charged → SHORT; the longs → LONG
    assert np.allclose(b["gross"], 30.0, atol=0.06) and np.allclose(b["net"], 30.0 - 10.0 - 4.0, atol=0.06)       # the walk alone: the jump is before the entry's close
    free = rl.cells(pl_of([D0]), P, X, F, names=["CLUSDT", "NATGASUSDT"], labels=False)
    assert not any(k in free for k in rl.LABELS) and {"dv_entry", "dv_exit", "prem_audit", "f"} <= set(free)        # the check's frame: no price of the hold


def test_cells_out():
    P, X, F = world([D0], f=3.0)
    assert rl.cells(pl_of([D0]), P, X, F, names=["CLUSDT"]).why_out[0] == "|f| under 5 bps"
    assert rl.cells(pl_of([D0]), P, X, F, names=["CLUSDT"], floor=0.0).why_out[0] == ""
    P, X, F = world([D0])
    P["CLUSDT"].loc[ts("2026-05-06 20:50"), "quote_volume"] = 0.0
    assert rl.cells(pl_of([D0]), P, X, F, names=["CLUSDT"]).why_out[0] == "the entry or the exit bar did not trade"
    assert rl.cells(pl_of([D0]), P, X, {"CLUSDT": F["CLUSDT"][:0]}, names=["CLUSDT"]).why_out[0] == "no funding stamp at or before T − 30 min"


def test_funding_guards_flag_a_stamp_inside_and_a_hole():
    P, X, F = world([D0])
    f = F["CLUSDT"].copy()
    f[ts("2026-05-06 20:40")] = 1e-4                                         # a stamp strictly inside (20:05, 20:55)
    c = rl.cells(pl_of([D0]), P, X, {"CLUSDT": f.sort_index()}, names=["CLUSDT"]).iloc[0]
    assert c.S == ts("2026-05-06 20:00") and c.stamps_in_hold == 1
    hole = F["CLUSDT"].drop(ts("2026-05-06 20:00"))                          # the 20:00 stamp absent: S falls back to 16:00 and one was due before the exit
    c = rl.cells(pl_of([D0]), P, X, {"CLUSDT": hole}, names=["CLUSDT"], floor=0.0).iloc[0]
    assert c.S == ts("2026-05-06 16:00") and c.stamp_hole and c.entry_bar == ts("2026-05-06 16:00")


def priced(days, **kw):
    names = ["CLUSDT", "NATGASUSDT", "BZUSDT"]
    P, X, F = world(days, names=names, **kw)
    c = rl.cells(pl_of(days), P, X, F)
    return rl.price(c[c.why_out == ""].reset_index(drop=True), legs_of(P)), (P, X, F)


def test_a_planted_walk_clears():
    c, _ = priced(summer(20), walk=30.0, sd=4.0, seed=1)
    s = rl.stats(c, quiet=True)
    assert s["positions"] == 60 and s["dates"] == 20 and s["longs"] == 20 and s["shorts"] == 40
    assert abs(s["M_gross"] - 30.0) < 3 and abs(s["M_net"] - 16.0) < 3 and s["t_d"] > 4 and s["p"] <= 0.05 and s["verdict"] == "CLEARS"
    assert abs(s["mde"] - 2.8 * s["se_d"]) < 1e-12


def test_a_planted_jump_at_the_stamp_does_not():
    c, (P, X, F) = priced(summer(20), jump=40.0, sd=4.0, seed=2)
    s = rl.stats(c, quiet=True)
    assert abs(s["M_gross"]) < 3 and s["M_net"] < -10 and s["verdict"] == "NOT DETECTABLE"
    d = rl.described(c, c.iloc[:0], c.iloc[:0])
    pr = d["premium_for_the_position"]
    assert abs(pr["jump_across_the_stamp"] - 40.0) < 3 and abs(pr["walk_entry_to_exit"]) < 3 and abs(pr["at_the_exit"] - 60.0) < 3
    assert d["window_fridays"] == {"positions": 0} and set(d["by_name"]) == {"CLUSDT", "NATGASUSDT", "BZUSDT"}


def test_a_walk_smaller_than_the_costs_is_under_the_bar():
    c, _ = priced(summer(20), walk=9.0, sd=2.0, seed=3)
    s = rl.stats(c, quiet=True)
    assert s["t_d_gross"] >= 2 and s["M_net"] <= 0 and s["verdict"] == "UNDER THE BAR"


def test_the_date_is_the_unit():
    """Oil's two contracts are one bet a day: t_d comes from the date means, not from the positions."""
    c, _ = priced(summer(12), walk=30.0, sd=4.0, seed=4)
    s = rl.stats(c, quiet=True)
    k = rl.book(c)
    m = pd.Series(k["net"]).groupby(k["date"]).mean()
    assert abs(s["t_d"] - m.mean() / (m.std(ddof=1) / np.sqrt(len(m)))) < 1e-9 and s["dates"] == 12
    order = sorted(set(k["date"]))
    h = np.isin(k["date"], order[:6])
    assert abs(s["half1_gross"] - k["gross"][h].mean()) < 1e-9 and abs(s["half2_gross"] - k["gross"][~h].mean()) < 1e-9
    assert rl.flip_p(np.array([5.0] * 12)) < 0.01 and rl.flip_p(np.array([5.0, -5.0] * 6)) > 0.3


def test_described_rows_and_the_noise():
    days = summer(16)
    roll_days, other_days = days[:8], days[8:]
    c, (P, X, F) = priced(days, walk=30.0, sd=4.0, seed=5, roll_days=roll_days)
    gate = c[c.day.isin(roll_days)].reset_index(drop=True)                    # the other days' stamps are 0.1 bps: out by the floor
    assert len(gate) == 24 and set(c.day) == set(roll_days)
    o = rl.cells(pl_of(other_days), P, X, F, floor=0.0)
    o = rl.price(o[o.why_out == ""].reset_index(drop=True), legs_of(P))
    assert len(o) == 24
    d = rl.described(gate, gate.iloc[:0], o)
    assert abs(d["held_through_the_hour_to_R_plus_10"]["M_gross"] - 30.0) < 4 and d["floor_20"] == {"positions": 0} and d["floor_10"]["positions"] == 24
    assert abs(d["non_window_days_long"]["all"]["M_gross"]) < 4 and d["non_window_days_long"]["all"]["positions"] == 24
    n = rl.noise(gate, o)
    assert n["side_by_name"] == SIDE and n["days"] == 8 and n["gate_dates"] == 8
    by = ((o.exit / o.entry - 1) * 1e4 * o.symbol.map(SIDE)).groupby(o.day).mean()                      # the date's mean move, each name on its side
    assert abs(n["sd_date"] - by.std(ddof=1)) < 0.06 and 0.5 < n["sd_date"] < 8                          # iid 4 bps a bar → ≈ √2 × 4 / √3 a date
    assert abs(n["mde_implied"] - 2.8 * by.std(ddof=1) / np.sqrt(8)) < 0.06
    assert rl.noise(gate, o.iloc[:0]) == {"n": 0}


def test_the_plan_is_the_audits():
    pls = rl.plans()
    g = pls["gate"]
    assert len(g) == 24 and g.day.min() == date(2026, 4, 8) and g.day.max() == date(2026, 9, 14) and all(d.weekday() < 4 for d in g.day)
    assert len(pls["friday"]) == 6 and (g.r + rl.M10).max() < T.END and not set(g.day) & set(pls["other"].day)
    assert all(t == T._utc(d, time(17), T.NY) for d, t in zip(g.day, g.t))


def test_validity_lines(tmp_path, monkeypatch, capsys):
    pls = rl.plans()
    days = list(pls["gate"].day)
    P, X, F = world(days, names=rl.NAMES, walk=10.0, sd=3.0, seed=6)
    cl = rl.cells(pls["gate"], P, X, F, labels=False)
    ent = rl.price(cl[cl.why_out == ""].reset_index(drop=True), legs_of(P))
    a = cl.assign(window=True, friday=False, prem=cl.prem_audit)[["symbol", "day", "window", "friday", "prem"]]
    a.to_csv(tmp_path / "rows.csv", index=False, float_format="%.3f")
    monkeypatch.setattr(rl, "AUDIT_ROWS", tmp_path / "rows.csv")
    monkeypatch.setattr(rl, "AUDIT_ROWS_MD5", hashlib.md5((tmp_path / "rows.csv").read_bytes()).hexdigest())
    assert rl._validity(pls, cl, ent) == [] and "ENTER 72 on 24 dates" in capsys.readouterr().out
    monkeypatch.setattr(rl, "AUDIT_ROWS_MD5", "0" * 32)
    assert any("the audit's is" in b for b in rl._validity(pls, cl, ent))
    monkeypatch.setattr(rl, "AUDIT_ROWS_MD5", hashlib.md5((tmp_path / "rows.csv").read_bytes()).hexdigest())
    moved = cl.assign(prem_audit=cl.prem_audit + 0.01)
    assert any("validity (1): the premium" in b for b in rl._validity(pls, moved, ent))
    assert any("validity (1): the window days" in b for b in rl._validity(pls, cl.iloc[1:], ent))
    assert any("validity (3)" in b for b in rl._validity(pls, cl.assign(stamp_hole=[True] + [False] * 71), ent))
    assert any("validity (3)" in b for b in rl._validity(pls, cl.assign(stamps_in_hold=[1] + [0] * 71), ent))
    assert any("validity (5)" in b for b in rl._validity(pls, cl, ent.assign(leg=[np.nan] + [2.0] * 71)))


def test_guards(tmp_path, monkeypatch):
    plan = tmp_path / "PLAN.md"
    monkeypatch.setattr(rl, "PLAN_MD", plan)
    monkeypatch.setattr(rl, "R125", tmp_path / "r125")
    monkeypatch.delenv("FT2_COMMIT", raising=False)
    plan.write_text("### R125 — REGISTERED 2026-12-24\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        rl._guards()
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    assert rl._guards() == "abc1234"
    plan.write_text("### R125 — DRAFT 2026-12-24, NOT REGISTERED\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="DRAFT"):
        rl._guards()
    plan.write_text("### R125 — REGISTERED 2026-12-24\n", encoding="utf-8")
    (tmp_path / "r125").mkdir()
    (tmp_path / "r125" / "read.json").write_text("{}")
    with pytest.raises(SystemExit, match="read once"):
        rl._guards()
