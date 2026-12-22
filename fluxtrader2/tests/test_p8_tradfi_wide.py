"""R123 (ft2/tradfi.py, `wfetch | wcheck | wread`): R109's book (A), unchanged, on the US stock perpetuals outside its list — the frozen
names and the plan's counts, the volume line (dropped BEFORE the feature), September's funding by the call and its cut, the holes that
void, the bar's three words, validity (1) on R109's own sample, and the whole step rehearsed on planted bars: the label-free check, then
ONE read."""
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from ft2 import tradfi as tf
from test_p8_tradfi import _planted, _r109_world, ts

COLS = ["symbol", "open_time", "high", "low", "close", "volume", "quote_volume"]
WIDE = dict(start="2026-04-20", end="2026-09-10", weeks=17)          # bars for the weekends 2026-05-16 … 09-05: seventeen, all in order-book mode


def _funding(perp):
    idx = pd.date_range(perp.open_time.min().floor("8h"), perp.open_time.max().ceil("8h"), freq="8h")
    return pd.DataFrame({"symbol": np.repeat(sorted(perp.symbol.unique()), len(idx)), "ts": np.tile(idx, perp.symbol.nunique()), "rate": 0.0001})


def test_the_registered_names_and_the_plan(tmp_path):
    nm = tf.w_names()
    assert len(nm) == 126 and set(nm.utype) == {"EQUITY"} and not set(nm.symbol) & set(pd.read_csv(tf.TYPES).symbol)
    assert nm.onboard.max() < ts("2026-09-05") and {"AMZNUSDT", "MSFTUSDT", "TSMUSDT"} <= set(nm.symbol)
    plan = tf.w_plan(nm)
    assert (plan["mode"] == "orderbook").all() and plan.close.min() >= ts("2026-05-16") and (plan.reopen + pd.Timedelta(hours=12)).max() <= tf.END
    assert {"names": plan.symbol.nunique(), "cells": len(plan), "weekends": plan.saturday.nunique()} == tf.PLAN123
    with pytest.raises(SystemExit, match="the plan is"):                                   # another list is not the registration's
        tf.w_plan(nm.iloc[:100])
    member = pd.read_csv(tf.TYPES).query("contract_type == 'TRADIFI_PERPETUAL' and underlying_type == 'EQUITY'").symbol.iloc[0]
    bad = tmp_path / "names.csv"
    bad.write_text(tf.NAMES123.read_text() + f"{member},TRADIFI_PERPETUAL,EQUITY,1770043500000,TRADING\n")
    with pytest.raises(SystemExit, match="rows of F5's list"):                             # R109's names are in no number of this block
        tf.w_names(bad)


def test_the_volume_line_drops_a_row_before_the_feature():
    perp, plan, cal, _, _ = _planted(0.5)
    w = plan.drop_duplicates("saturday")
    a, b = w.iloc[2], w.iloc[5]
    p = perp[perp.symbol != "N07"].copy()                                                  # a name without any bar
    p.loc[(p.symbol == "N03") & (p.open_time == a.reopen - tf.LEAD), "volume"] = 0.0       # no trade in the entry bar
    p.loc[(p.symbol == "N05") & (p.open_time == b.reopen + tf.EXIT_A), "volume"] = 0.0     # none in exit (A)'s bar
    p = p[~((p.symbol == "N09") & (p.open_time == b.reopen + tf.EXIT_A))]                  # the bar is not there at all
    kept, info = tf.w_volume(plan, p)
    weeks = plan.saturday.nunique()
    assert info == {"plan_rows": len(plan), "dropped": weeks + 3, "of_them_names_without_any_bar": weeks, "share_dropped": round((weeks + 3) / len(plan), 4)}
    gone = {("N03", a.saturday), ("N05", b.saturday), ("N09", b.saturday)}
    assert not gone & set(zip(kept.symbol, kept.saturday)) and "N07" not in set(kept.symbol)
    c, _ = tf.w_cells(plan, p, tf.cost_rows(p), _funding(p))
    wk = c[c.saturday == a.saturday]
    assert "N03" not in set(wk.symbol) and len(wk) == 12                                   # 14 names less N07 and N03
    one = wk.iloc[0]
    assert abs(one.g - wk.m[wk.symbol != one.symbol].mean()) < 1e-9                        # "the others" are the cells that stayed
    full, _ = tf.w_cells(plan, perp, tf.cost_rows(perp), _funding(perp), vol_line=False)
    ref = tf.price(tf.build_cells(plan, perp, cal), tf.cost_rows(perp), _funding(perp))
    assert len(full) == len(ref) and np.allclose(full.x, ref.x) and np.allclose(full.legsA, ref.legsA)       # the line off: R109's read, call for call
    assert (full.side == tf.sides(ref.x.to_numpy(), ref.saturday.to_numpy())).all()


def test_septembers_funding_by_the_call_and_the_cut(tmp_path):
    a, z = int(ts("2026-09-01").value // 10**6), int(tf.END.value // 10**6) - 1
    asked = []

    def get(url):
        asked.append(url)
        if "BADUSDT" in url:
            raise OSError("no answer")
        return json.dumps([{"symbol": "X", "fundingTime": a + 3, "fundingRate": "0.00010000", "markPrice": "1"},
                           {"symbol": "X", "fundingTime": int(ts("2026-09-14 16:00").value // 10**6), "fundingRate": "-0.00020000", "markPrice": "1"}]).encode()

    tot = tf.w_fetch_sep_funding(["AAAUSDT", "BADUSDT"], tmp_path, get)
    assert tot == {"ok": 1, "skip": 0, "err": 1} and f"startTime={a}&endTime={z}" in asked[0]                # nothing of 2026-09-15 is asked for
    assert not (tmp_path / "fundingRest" / "BADUSDT-2026-09-01_14.json").exists()                            # a failed call is never an empty file
    assert tf.w_fetch_sep_funding(["AAAUSDT"], tmp_path, get) == {"ok": 0, "skip": 1, "err": 0}
    d = tmp_path / "fundingRate" / "AAAUSDT"
    d.mkdir(parents=True)
    with zipfile.ZipFile(d / "AAAUSDT-fundingRate-2026-08.zip", "w") as zf:
        zf.writestr("AAAUSDT-fundingRate-2026-08.csv", f"calc_time,funding_interval_hours,last_funding_rate\n{int(ts('2026-08-31 16:00').value // 10**6)},8,0.0003\n")
    (d / "AAAUSDT-fundingRate-2026-08.zip.ok").touch()
    (tmp_path / "fundingRest" / "AAAUSDT-late.json").write_text(json.dumps([{"fundingTime": int(ts("2026-09-15 00:00").value // 10**6), "fundingRate": "0.5"}]))
    f = tf.w_funding(["AAAUSDT", "BADUSDT"], tmp_path)
    assert list(f.ts) == [ts("2026-08-31 16:00"), ts("2026-09-01 00:00"), ts("2026-09-14 16:00")] and f.ts.max() < tf.END and list(f.rate) == [0.0003, 0.0001, -0.0002]

    def far(url):                                                                          # the exchange answers with a row outside the window
        return json.dumps([{"fundingTime": z + 5000, "fundingRate": "0.1"}]).encode()
    assert tf.w_fetch_sep_funding(["CCCUSDT"], tmp_path, far)["err"] == 1


def test_a_hole_is_counted_and_never_zero():
    perp, plan, _, _, _ = _planted(0.5)
    legs, fund = tf.cost_rows(perp), _funding(perp)
    c, _ = tf.w_cells(plan, perp, legs, fund)
    h = tf.w_holes(c, legs, fund)
    n = int((c.side != 0).sum())
    assert h["pass"] and h["positions"] == n and h["legs"] == 2 * n and h["legs_with_the_days_own_cost_row"] == 2 * n and h["names_with_funding_rows"] == 14
    pos = c[c.side != 0].iloc[0]
    f1 = fund[fund.symbol != pos.symbol]                                                   # the name has no funding row at all: `price` would read zero
    c1, _ = tf.w_cells(plan, perp, legs, f1)
    h1 = tf.w_holes(c1, legs, f1)
    assert not h1["pass"] and all(x.startswith(pos.symbol) for x in h1["no_funding_on_both_sides"]) and h1["no_funding_on_both_sides"]
    f2 = fund[~((fund.symbol == pos.symbol) & (fund.ts >= pos.ta))]                        # the file stops inside the hold: no stamp after the exit
    h2 = tf.w_holes(c, legs, f2)
    assert f"{pos.symbol} {pos.saturday}" in h2["no_funding_on_both_sides"] and not h2["pass"]
    l3 = legs[legs.symbol != pos.symbol]                                                   # no cost row of the name on any day
    c3, _ = tf.w_cells(plan, perp, l3, fund)
    h3 = tf.w_holes(c3, l3, fund)
    assert not h3["pass"] and all(x.startswith(pos.symbol) for x in h3["no_cost_row"]) and h3["no_cost_row"]
    l4 = legs[~((legs.symbol == pos.symbol) & (legs.day == (pos.t1 + tf.BAR).normalize()))]          # one day without a row: the name's median, R109's rule
    c4, _ = tf.w_cells(plan, perp, l4, fund)
    h4 = tf.w_holes(c4, l4, fund)
    assert h4["pass"] and h4["legs_at_the_names_median_row"] >= 1


def test_the_bars_three_words():
    s = {"M_net": 12.0, "t_w": 1.7, "p_net": 0.04, "t_w_gross": 3.0, "p_gross": 0.001}
    assert tf.verdict123(s) == "REPLICATES"
    assert tf.verdict123({**s, "t_w": 1.6}) == "DOES NOT REPLICATE" and tf.verdict123({**s, "p_net": 0.06}) == "DOES NOT REPLICATE"
    assert tf.verdict123({**s, "M_net": -3.0, "t_w": -0.4, "p_net": 0.6}) == "UNDER THE COST"
    assert tf.verdict123({**s, "M_net": -3.0, "t_w": -0.4, "p_net": 0.6, "t_w_gross": 1.2}) == "DOES NOT REPLICATE"
    assert tf.verdict123({**s, "t_w": float("nan")}) == "DOES NOT REPLICATE"
    assert (tf.T123, tf.P123, tf.MIN_WEEKENDS123) == (1.645, 0.05, 12)


def _world(tmp_path, monkeypatch, comeback, seed=11, **kw):
    """R109's sample (its own planted names N..) and the wide names (W..) on other planted bars, as the work VM holds them."""
    old_perp, old_plan, _, _, _ = _planted(0.5)
    _r109_world(tmp_path, monkeypatch, old_perp, old_plan)                                 # chdir(tmp_path) inside
    perp, _, _, _, _ = _planted(comeback, seed=seed, **{**WIDE, **kw})
    perp = perp.assign(symbol="W" + perp.symbol.str[1:])[COLS]
    nm = pd.DataFrame({"symbol": sorted(perp.symbol.unique()), "utype": "EQUITY", "onboard": ts("2026-04-20")})
    plan = tf.cells_plan(nm)
    plan = plan[plan["mode"] == "orderbook"]
    monkeypatch.setattr(tf, "w_names", lambda path=None: nm)
    monkeypatch.setattr(tf, "PLAN123", {"names": 14, "cells": len(plan), "weekends": int(plan.saturday.nunique())})
    monkeypatch.setattr(tf, "_ok_zips", lambda folder, pattern: ["planted"])
    monkeypatch.setattr(tf, "_load_f6", lambda symbols, end, root=None: perp[perp.symbol.isin(symbols) & (perp.open_time < end)].reset_index(drop=True))
    fund = _funding(perp)
    monkeypatch.setattr(tf, "w_funding", lambda symbols, root=None: fund[fund.symbol.isin(symbols)].reset_index(drop=True))
    monkeypatch.setattr(tf, "DRAWS", 200)
    plan_md = tmp_path / "PLAN.md"
    plan_md.write_text("### R123 — DRAFT 2026-12-22, NOT REGISTERED\n")
    monkeypatch.setattr(tf, "PLAN_MD", plan_md)
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    return perp, nm, plan, fund, plan_md


def test_the_step_rehearsed_check_then_one_read(tmp_path, monkeypatch, capsys):
    perp, nm, plan, fund, plan_md = _world(tmp_path, monkeypatch, 0.5)
    for step in (tf.wfetch, tf.wcheck, tf.wread):                                          # a draft is not fetched for, checked or read
        with pytest.raises(SystemExit, match="REGISTERED"):
            step()
    plan_md.write_text("### R123 — REGISTERED 2026-12-22 10:07 UTC on Vadim's word\n")
    monkeypatch.delenv("FT2_COMMIT")
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        tf.wread()
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    with pytest.raises(SystemExit, match="validity \\(3\\) comes BEFORE the read"):        # no check yet
        tf.wread()
    tf.R123.mkdir(parents=True)
    tf.wcheck()                                                                            # the fetch's report is missing: counted, not passed
    assert json.loads((tf.R123 / "check.json").read_text())["pass"] is False
    with pytest.raises(SystemExit, match="did not pass"):
        tf.wread()
    (tf.R123 / "fetch.json").write_text(json.dumps({"totals": {"ok": 14}, "september_funding": {"ok": 14, "skip": 0, "err": 0}}))
    capsys.readouterr()
    tf.wcheck()
    out = capsys.readouterr().out
    chk = json.loads((tf.R123 / "check.json").read_text())
    assert chk["pass"] and chk["names_with_bars"] == 14 and chk["validity_4"]["pass"] and chk["validity_5_weekends_with_a_book"] == 17 and chk["last_bar"] < "2026-09-15"
    weeks = plan.saturday.nunique()
    assert weeks == 18 and chk["volume_line"]["dropped"] == 14 and chk["entering"]["cells"] == 17 * 14 and chk["entering"]["positions"] == 17 * 4   # 09-12: no bar after 09-10
    text = (tf.R123 / "check.json").read_text() + out
    assert not any(k in text for k in ("M_gross", "M_net", "gross", "t_w", "hA", "rA", "bps a position"))    # counts only: no return, no label, no mean
    assert not (tf.R123 / "read.json").exists() and not (tf.R123 / "cells.parquet").exists()
    tf.wread()
    out = capsys.readouterr().out
    assert out.index("validity (1)") < out.index("validity (2)") < out.index("validity (4)") < out.index("the MDE, before M") < out.index("R123 READ")
    rec = json.loads((tf.R123 / "read.json").read_text())
    s = rec["book_A"]
    assert rec["verdict"] == "REPLICATES" and s["M_gross"] > 50 and s["positions"] == 68 and s["weekends"] == 17 and rec["validity_1"]["pass"] and "described_error" not in rec
    d = rec["described"]
    assert d["first_half_of_the_weekends"]["weekends"] + d["second_half"]["weekends"] == 17
    assert d["holiday_weekends"]["positions"] + d["plain_weekends"]["positions"] == 68 and d["holiday_weekends"]["weekends"] == 4       # Memorial Day, Juneteenth, 4 July's Friday, Labor Day
    assert d["listed_30_days_or_more_before_the_closure"]["positions"] + d["younger"]["positions"] == 68 and d["younger"]["weekends"] == 1  # onboard 04-20: 05-16 is 26 days on
    assert d["positions_more_weekend_dollars"]["positions"] + d["positions_fewer_weekend_dollars"]["positions"] == 68
    assert d["book_B_exit"]["positions"] == 68 and d["R109s_156_positions"]["positions"] > 0 and d["rank_corr_x_hA"] < -0.3
    pooled = d["pooled_with_R109 (two samples of the same weeks — not a statistic of either)"]
    assert pooled["positions"] == 68 + d["R109s_156_positions"]["positions"]
    cells = pd.read_parquet(tf.R123 / "cells.parquet")
    assert len(cells) == 238 and set(cells.symbol.str[0]) == {"W"} and cells.tb.max() < tf.END       # R109's names are in no frame of the read
    for step in (tf.wread, tf.wcheck, tf.wfetch):
        with pytest.raises(SystemExit, match="is READ"):
            step()


def test_no_comeback_does_not_replicate_and_a_hole_voids(tmp_path, monkeypatch, capsys):
    perp, nm, plan, fund, plan_md = _world(tmp_path, monkeypatch, 0.0, seed=12)
    plan_md.write_text("### R123 — REGISTERED 2026-12-22 10:07 UTC\n")
    tf.R123.mkdir(parents=True)
    (tf.R123 / "fetch.json").write_text(json.dumps({"totals": {"ok": 14}, "september_funding": {"ok": 14, "skip": 0, "err": 0}}))
    tf.wcheck()
    chk = (tf.R123 / "check.json").read_text()
    hole = fund[fund.symbol != "W02"]                                                      # after the check a name's funding file is gone
    monkeypatch.setattr(tf, "w_funding", lambda symbols, root=None: hole)
    with pytest.raises(SystemExit, match="VOID \\(validity \\(4\\)\\)"):
        tf.wread()
    assert not (tf.R123 / "read.json").exists() and not (tf.R123 / "cells.parquet").exists()         # a void writes nothing and spends nothing
    tf.wcheck()
    assert json.loads((tf.R123 / "check.json").read_text())["pass"] is False               # and the check would have said so
    (tf.R123 / "check.json").write_text(chk)
    monkeypatch.setattr(tf, "w_funding", lambda symbols, root=None: fund)
    tf.wread()
    rec = json.loads((tf.R123 / "read.json").read_text())
    assert rec["verdict"] == "DOES NOT REPLICATE" and abs(rec["book_A"]["u_gross"]) < 3 and rec["book_A"]["mde"] > 0


def test_fewer_than_twelve_weekends_is_not_read(tmp_path, monkeypatch):
    perp, nm, plan, fund, plan_md = _world(tmp_path, monkeypatch, 0.5, weeks=9, end="2026-07-17")          # bars for nine weekends only
    plan_md.write_text("### R123 — REGISTERED 2026-12-22 10:07 UTC\n")
    tf.R123.mkdir(parents=True)
    (tf.R123 / "fetch.json").write_text(json.dumps({"totals": {"ok": 14}, "september_funding": {"ok": 14, "skip": 0, "err": 0}}))
    tf.wcheck()
    chk = json.loads((tf.R123 / "check.json").read_text())
    assert chk["pass"] is False and chk["validity_5_weekends_with_a_book"] == 9
    (tf.R123 / "check.json").write_text(json.dumps({**chk, "pass": True}))                 # even past the check the read's own line holds
    tf.wread()
    rec = json.loads((tf.R123 / "read.json").read_text())
    assert rec["verdict"] == "NOT READ" and "book_A" not in rec and not (tf.R123 / "cells.parquet").exists()


def test_validity_1_is_r109s_gross_on_its_own_sample(tmp_path, monkeypatch):
    perp, plan, _, _, _ = _planted(0.5)
    want = _r109_world(tmp_path, monkeypatch, perp, plan)
    rep, c = tf.w_r109()
    assert rep["pass"] and abs(rep["M_gross"] - want) < 1e-9 and abs(rep["M_net"] - rep["M_net_read"]) < 1e-9 and set(c.symbol.str[0]) == {"N"}
    bad = perp.copy()
    w = plan.drop_duplicates("saturday").iloc[4]
    bad.loc[(bad.symbol == "N02") & (bad.open_time == w.reopen + tf.EXIT_A), "close"] *= 1.2
    monkeypatch.setattr(tf, "_load_perp", lambda symbols: bad[bad.symbol.isin(symbols)].reset_index(drop=True))
    with pytest.raises(SystemExit, match="R123 VOID \\(validity \\(1\\)\\)"):
        tf.w_r109()
