"""R110's AMENDMENT (ft2/tradfi.py, `xread`): R110's weekends on the US stock perpetuals OUTSIDE F6's list, described rows only — the
frozen list and the names, the funding line (dropped BEFORE the feature), the last month's funding by the call and its cut, the standing
quote of a quiet name, the rows' partitions, and the whole step rehearsed on a planted session: the guards, the counts before any
return, ONE read, no ledger row."""
import hashlib
import json
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ft2 import tradfi as tf
from test_p8_tradfi import F6ISH, REC, _planted, _quote_rows, _r109_world, _write_quotes, ts

COLS = ["symbol", "open_time", "high", "low", "close", "volume", "quote_volume"]
WORDS = ("M_gross", "M_net", "M_fee", "t_w", "se_w", "hA", "rA", "bps a position")       # what a counts-only print must not hold


def _funding(perp):
    idx = pd.date_range(perp.open_time.min().floor("8h"), perp.open_time.max().ceil("8h"), freq="8h")
    return pd.DataFrame({"symbol": np.repeat(sorted(perp.symbol.unique()), len(idx)), "ts": np.tile(idx, perp.symbol.nunique()), "rate": 0.0001})


def test_the_frozen_list_and_the_names(tmp_path, monkeypatch):
    lst = pd.read_csv(tf.LISTX)
    assert hashlib.md5(tf.LISTX.read_bytes()).hexdigest() == tf.LISTX_MD5 and len(lst) == 215
    assert set(lst.contract_type) == {"TRADIFI_PERPETUAL"} and set(lst.underlying_type) == {"EQUITY"} and set(lst.quote) == {"USDT"}
    f5 = pd.read_csv(tf.TYPES).query("contract_type == 'TRADIFI_PERPETUAL' and underlying_type == 'EQUITY'").symbol
    r123 = pd.read_csv(tf.NAMES123).symbol
    assert len(f5) == 29 and set(f5) <= set(lst.symbol) and len(r123) == 126 and set(r123) <= set(lst.symbol)       # the registration's 29 + 126 + 60
    types = tmp_path / "f6_contract_types.csv"                                              # a planted F6 file: R109's names and one of R123's are listed
    inside = list(f5) + [r123.iloc[0]]
    types.write_text("symbol,contract_type,underlying_type,onboard_date\nBTCUSDT,PERPETUAL,COIN,1\n" + "".join(f"{s},TRADIFI_PERPETUAL,EQUITY,1\n" for s in inside))
    nm, info = tf.x_names(None, types)
    assert len(nm) == 215 - 30 and not set(nm.symbol) & set(inside) and set(nm.utype) == {"EQUITY"} and not nm.new.any()
    assert info == {"stock_perpetuals_in_usdt": 215, "of_them_listed_after_2026-12-22": 0, "of_them_rows_of_F6s_file": sorted(inside), "outside_F6s_list": 185}
    session = pd.DataFrame([["NEWCOUSDT", "TRADIFI_PERPETUAL", "EQUITY", "USDT", 1798761600000, "TRADING"],       # listed 2027-01-01: in, new
                            ["NEWCOUSDC", "TRADIFI_PERPETUAL", "EQUITY", "USDC", 1798761600000, "TRADING"],       # another quote: out
                            ["SEOULUSDT", "TRADIFI_PERPETUAL", "KR_EQUITY", "USDT", 1798761600000, "TRADING"],    # not exactly EQUITY: out
                            ["LISTDUSDT", "TRADIFI_PERPETUAL", "EQUITY", "USDT", 1798761600000, "TRADING"],       # new, but a row of F6's file: R110's, out
                            [r123.iloc[1], "TRADIFI_PERPETUAL", "EQUITY", "USDT", 5, "SETTLING"]], columns=tf.XCOLS)   # already in the saved list: its row stands
    types.write_text(types.read_text() + "LISTDUSDT,TRADIFI_PERPETUAL,EQUITY,1\n")
    nm2, info2 = tf.x_names(session, types)
    assert len(nm2) == 186 and list(nm2.symbol[nm2.new]) == ["NEWCOUSDT"] and info2["of_them_listed_after_2026-12-22"] == 2
    assert nm2.set_index("symbol").onboard[r123.iloc[1]] == nm.set_index("symbol").onboard[r123.iloc[1]]
    plan = tf.f6_plan(nm2)
    assert plan.saturday.nunique() == tf.WEEKENDS110 and plan[plan.symbol == "NEWCOUSDT"].saturday.min() == date(2027, 1, 9)   # the New Year closure starts within a day of its listing: no cell
    monkeypatch.setattr(tf, "LISTX_MD5", "0" * 32)
    with pytest.raises(SystemExit, match="not the registered list"):
        tf.x_names(None, types)


def test_the_funding_line_drops_a_row_before_the_feature():
    perp, plan, cal, _, _ = _planted(0.5, **F6ISH)
    legs, fund = tf.cost_rows(perp), _funding(perp)
    kept, info = tf.x_fund_line(plan, fund)
    assert len(kept) == len(plan) and info["dropped"] == 0 and not info["names_without_any_funding_row"]
    w = plan.drop_duplicates("saturday").iloc[3]
    hole = fund[~((fund.symbol == "N04") & (fund.ts == w.reopen.floor("8h")))]             # the settlement inside N04's hold is not in the file
    hole = hole[hole.symbol != "N09"]                                                      # N09 has no funding row at all
    kept, info = tf.x_fund_line(plan, hole)
    weeks = plan.saturday.nunique()
    gone = set(zip(plan.symbol, plan.saturday)) - set(zip(kept.symbol, kept.saturday))
    # the stamp at the reopening is also the LAST stamp before the next weekend's entry only if the file ends there — it does not: one row for N04
    assert ("N04", w.saturday) in gone and {s for s, _ in gone} == {"N04", "N09"} and info["names_without_any_funding_row"] == ["N09"]
    assert info["dropped"] == weeks + 1 and info["dropped_rows_a_name"] == {"N09": weeks, "N04": 1}
    c0, lines = tf.x_build(plan, perp, cal, hole)
    wk = c0[c0.saturday == w.saturday]
    assert not {"N04", "N09"} & set(wk.symbol) and len(wk) == 12 and lines["funding_line"]["dropped"] == weeks + 1 and lines["volume_line"]["dropped"] == 0
    one = wk.iloc[0]
    assert abs(one.g - wk.m[wk.symbol != one.symbol].mean()) < 1e-9                        # "the others" are the cells that stayed
    c = tf.x_price(c0, legs, hole)
    assert "N09" not in set(c.symbol) and np.isfinite(c.fundA).all()                       # no name is priced with a funding of zero for want of rows
    off0, _ = tf.x_build(plan, perp, cal, hole, vol_line=False, fund_line=False)           # both lines off: R110's own path, call for call
    off, ref = tf.x_price(off0, legs, hole), tf.cells110(plan, perp, cal, legs, hole)
    assert len(off) == len(ref) and np.allclose(off.x, ref.x) and np.allclose(off.legsA, ref.legsA) and (off.side == ref.side).all()


def test_the_last_months_funding_by_the_call_and_the_cut(tmp_path):
    a, end = ts("2027-03-01"), ts("2027-03-16")
    lo, hi = int(a.value // 10**6), int(end.value // 10**6) - 1
    asked = []

    def get(url):
        asked.append(url)
        if "BADUSDT" in url:
            raise OSError("no answer")
        return json.dumps([{"symbol": "X", "fundingTime": lo + 3, "fundingRate": "0.00010000", "markPrice": "1"},
                           {"symbol": "X", "fundingTime": int(ts("2027-03-15 16:00").value // 10**6), "fundingRate": "-0.00020000", "markPrice": "1"}]).encode()

    tot = tf.x_fetch_rest_funding(["AAAUSDT", "BADUSDT"], a, end, tmp_path, get)
    assert tot == {"ok": 1, "skip": 0, "err": 1} and f"startTime={lo}&endTime={hi}" in asked[0]              # nothing of 2027-03-16 is asked for
    assert (tmp_path / "fundingRest" / "AAAUSDT-20270301_20270315.json").exists() and not list((tmp_path / "fundingRest").glob("BADUSDT*"))
    assert tf.x_fetch_rest_funding(["AAAUSDT"], a, end, tmp_path, get) == {"ok": 0, "skip": 1, "err": 0}
    d = tmp_path / "fundingRate" / "AAAUSDT"
    d.mkdir(parents=True)
    with zipfile.ZipFile(d / "AAAUSDT-fundingRate-2027-02.zip", "w") as zf:
        zf.writestr("AAAUSDT-fundingRate-2027-02.csv", f"calc_time,funding_interval_hours,last_funding_rate\n{int(ts('2027-02-28 16:00').value // 10**6)},8,0.0003\n")
    (d / "AAAUSDT-fundingRate-2027-02.zip.ok").touch()
    (tmp_path / "fundingRest" / "AAAUSDT-late.json").write_text(json.dumps([{"fundingTime": int(end.value // 10**6), "fundingRate": "0.5"}]))
    f = tf.x_funding(["AAAUSDT", "BADUSDT"], end, tmp_path)
    assert list(f.ts) == [ts("2027-02-28 16:00"), ts("2027-03-01 00:00"), ts("2027-03-15 16:00")] and f.ts.max() < end and list(f.rate) == [0.0003, 0.0001, -0.0002]

    def far(url):                                                                          # the exchange answers with a row past the cut
        return json.dumps([{"fundingTime": hi + 5000, "fundingRate": "0.1"}]).encode()
    assert tf.x_fetch_rest_funding(["CCCUSDT"], a, end, tmp_path, far)["err"] == 1


def _quiet(rows, plan, sym, sat, lo_min, hi_min):
    """Drop the name's quotes polled from T1 + lo_min to T1 + hi_min minutes of one weekend."""
    w = plan[plan.saturday == sat].iloc[0]
    t1 = w.reopen - tf.LEAD
    a, b = t1 + pd.Timedelta(minutes=lo_min), t1 + pd.Timedelta(minutes=hi_min)
    return [r for r in rows if not (r[1] == sym and a <= r[0] < b)]


def test_the_standing_quote_of_a_quiet_name(tmp_path):
    perp, plan, cal, _, _ = _planted(0.5, **F6ISH)
    legs, fund = tf.cost_rows(perp), _funding(perp)
    sat = date(2026, 11, 28)
    rows = _quote_rows(perp, plan, 7.0)
    rows = _quiet(rows, plan, "N03", sat, -10, 5)                  # N03: nothing from ten minutes before the entry bar to its close — an older row stands
    rows = _quiet(rows, plan, "N05", sat, -30, 5)                  # N05: nothing since the weekend's window opened — no standing quote, the proxy
    _write_quotes(tmp_path, rows)
    Q, _ = tf.load_quotes(sorted(perp.symbol.unique()), tf.quote_windows(plan, REC), root=tmp_path)
    c0, _ = tf.x_build(plan, perp, cal, fund)
    c = tf.x_price(c0, legs, fund, Q, REC)
    Q2, st = tf.x_standing(Q, c0, REC)
    assert len(st) == 2 and set(st.symbol) == {"N03", "N05"} and (st.bar == "e").all() and (st.saturday == sat).all()       # every other leg has a quote inside its bar
    s3, s5 = st[st.symbol == "N03"].iloc[0], st[st.symbol == "N05"].iloc[0]
    assert s3.found and abs(s3.age_s - (15 * 60 + 30)) < 1e-6 and abs(s3.half - 7.0) < 1e-9 and s3.bid_usd > 0        # the last poll: T1 − 10 min − 30 s; the bar closes at T1 + 5 min
    assert not s5.found and np.isnan(s5.half)                                               # last weekend's quote is not this weekend's
    assert len(Q2["N03"]) == len(Q["N03"]) + 1 and len(Q2["N05"]) == len(Q["N05"]) and len(Q["N03"]) == len(tf.load_quotes(["N03"], tf.quote_windows(plan, REC), root=tmp_path)[0]["N03"])
    c_st = tf.x_price(c0, legs, fund, Q2, REC)
    assert (c_st.side == c.side).all() and (c_st.symbol == c.symbol).all()                 # the sides do not move
    m3, m5 = (c.symbol == "N03") & (c.saturday == sat), (c.symbol == "N05") & (c.saturday == sat)
    assert np.isnan(c.half_e[m3]).all() and np.allclose(c_st.half_e[m3], 7.0) and np.isnan(c_st.half_e[m5]).all()
    imp = legs.set_index(["symbol", "day"])["imp_10000"]
    r = c_st[m3].iloc[0]
    want = 14.0 + imp[("N03", (r.t1 + tf.BAR).normalize())] + imp[("N03", (r.ta + tf.BAR).normalize())]
    assert abs(r.legs110A - want) < 1e-9 and abs(c[m3].legs110A.iloc[0] - r.legs110A) > 1e-6       # the standing half-spread in place of the proxy's
    other = ~(m3 | m5) & (c.saturday != sat)
    assert np.allclose(c.legsA[other], c_st.legsA[other])                                  # nothing else is repriced
    assert int(c_st.qlegsA[m3].iloc[0]) == 2 and int(c.qlegsA[m3].iloc[0]) == 1


def test_the_rows_and_their_partitions(tmp_path):
    perp, plan, cal, _, _ = _planted(0.5, **F6ISH)
    legs, fund = tf.cost_rows(perp), _funding(perp)
    big = {f"N{i:02d}" for i in range(7)}                                                   # seven names show ≈ 20,000 USDT at the touch, seven ≈ 1,000
    rows = [r if r[1] not in big else (r[0], r[1], r[2], 200.0, r[4], 200.0) for r in _quote_rows(perp, plan, 7.0)]
    rows = _quiet(rows, plan, "N03", date(2026, 11, 28), -10, 5)
    _write_quotes(tmp_path, rows)
    Q, _ = tf.load_quotes(sorted(perp.symbol.unique()), tf.quote_windows(plan, REC), root=tmp_path)
    c0, _ = tf.x_build(plan, perp, cal, fund)
    c = tf.x_price(c0, legs, fund, Q, REC)
    Q2, st = tf.x_standing(Q, c0, REC)
    c_st = tf.x_price(c0, legs, fund, Q2, REC)
    d = tf.x_rows(c, c_st, st, perp, cut=date(2026, 10, 31), r110={"verdict": "CONFIRMED", "M_net": 40.0}, recorder_from=REC)
    n = int((c.side != 0).sum())
    all_ = d["1_book_A_on_all_weekends"]
    assert all_["positions"] == n and all_["weekends"] == 13 and all_["M_gross"] > 50 and all_["se_w"] > 0 and all_["t_w"] > 2 and all_["t_w_gross"] > all_["t_w"]
    assert d["1_beside_R123_same_rule_R109s_weekends"]["M_net"] == 63.5 and d["1_beside_R110s_own_rows_never_pooled"]["verdict"] == "CONFIRMED"
    pairs = [("2_recorder_weekends", "2_weekends_before_the_recorder"), ("2_holiday_weekends", "2_plain_weekends"),
             ("2_weekends_from_the_rule_change", "2_weekends_before_the_rule_change")]
    for a, b in pairs:
        assert d[a]["positions"] + d[b]["positions"] == n and d[a].get("weekends", 0) + d[b].get("weekends", 0) == 13    # no holiday weekend in these thirteen: an empty row
    assert d["2_recorder_weekends"]["weekends"] == 4 and d["2_weekends_from_the_rule_change"]["weekends"] == 7
    assert d["2_names_listed_after_R109s_weekends"]["positions"] == n and d["2_R123s_126_names"]["positions"] == 0 and d["2_R109s_names_that_F6s_list_does_not_hold"]["positions"] == 0
    assert d["2_without_the_hedge"]["positions"] == n
    nr = d["2_recorder_weekends"]["positions"]
    e, x = d["3_entry_legs_on_recorder_weekends"], d["3_exit_legs_on_recorder_weekends"]
    p = c[c.side != 0]
    quiet_pos = int(((p.symbol == "N03") & (p.saturday == date(2026, 11, 28))).sum())      # is the quiet cell a position? (the planted jumps decide)
    assert e["legs"] == nr == x["legs"] and x["with_a_quote_inside_the_bar"] == nr and e["with_a_quote_inside_the_bar"] == nr - quiet_pos
    assert e["half_spread_bps"] == {"p25": 7.0, "p50": 7.0, "p75": 7.0} and 0 < e["touch_under_10000_share"] < 1 and e["touch_under_1000_share"] is not None
    s4 = d["4_entry_legs_without_a_quote_inside_the_bar"]
    assert s4["legs"] == quiet_pos == s4["with_a_standing_quote"] and d["4_exit_legs_without_a_quote_inside_the_bar"]["legs"] == 0
    assert d["4_book_A_with_the_standing_quote_in_place_of_the_proxy"]["positions"] == n and d["4_the_same_on_recorder_weekends"]["positions"] == nr
    f = d["5_dollars_traded_in_the_fill_bars"]
    assert f["positions"] == n and f["share_entry_bar_under_the_order"] == 1.0 and f["share_either_bar_under_100000"] == 1.0       # a planted bar trades ≈ 5,000 USD
    a, b = d["6_both_legs_showed_the_order_at_the_touch"], d["6_the_rest_on_recorder_weekends"]
    assert a["positions"] + b["positions"] == nr and a["positions"] > 0 and b["positions"] > 0 and d["6_positions_with_a_leg_without_any_quote"] == 0
    pr = p[np.array([s >= REC for s in p.saturday])]
    assert a["positions"] == int(pr.symbol.isin(big).sum())                                 # the split is the planted touch, nothing else


def _session(tmp_path, monkeypatch, comeback=0.5):
    """R109's sample (N..), R110's listed names in F6's file (L..) and the outside names (X..) on planted F6 bars, as the work VM holds them."""
    from ft2 import backtest as bt
    from ft2 import f6
    old_perp, old_plan, _, _, _ = _planted(0.5)
    _r109_world(tmp_path, monkeypatch, old_perp, old_plan)                                 # chdir(tmp_path) inside
    perp, plan, _, _, _ = _planted(comeback, seed=7, **F6ISH)
    perp = perp.assign(symbol="X" + perp.symbol.str[1:])[COLS]
    plan = plan.assign(symbol="X" + plan.symbol.str[1:])
    onboard = int(ts("2026-08-28").value // 10**6)
    lst = tmp_path / "list.csv"
    lst.write_text(",".join(tf.XCOLS) + "\n" + "".join(f"{s},TRADIFI_PERPETUAL,EQUITY,USDT,{onboard},TRADING\n" for s in sorted(perp.symbol.unique()) + ["L00", "L01"]))
    monkeypatch.setattr(tf, "LISTX", lst)
    monkeypatch.setattr(tf, "LISTX_MD5", hashlib.md5(lst.read_bytes()).hexdigest())
    types = tmp_path / "f6_contract_types.csv"
    types.write_text("symbol,contract_type,underlying_type,onboard_date\nL00,TRADIFI_PERPETUAL,EQUITY,1\nL01,TRADIFI_PERPETUAL,EQUITY,1\nBTCUSDT,PERPETUAL,COIN,1\n")
    monkeypatch.setattr(f6, "TYPES_CSV", types)
    monkeypatch.setattr(f6, "frozen", lambda: {"f6_contract_types.csv": "planted"})
    new = pd.DataFrame([["XNEW", "TRADIFI_PERPETUAL", "EQUITY", "USDT", int(ts("2027-01-05").value // 10**6), "TRADING"]], columns=tf.XCOLS)    # listed in January: no bar here
    monkeypatch.setattr(tf, "x_session_list", lambda get=None: new)
    fetched = []
    monkeypatch.setattr(tf, "x_fetch", lambda nm, a, b, root=None: fetched.append(len(nm)) or {"totals": {"ok": len(nm)}, "per_name": {}})
    monkeypatch.setattr(tf, "_ok_zips", lambda folder, pattern: ["planted"])
    monkeypatch.setattr(tf, "_load_f6", lambda symbols, end, root=None: perp[perp.symbol.isin(symbols) & (perp.open_time < end)].reset_index(drop=True))
    fund = _funding(perp)
    monkeypatch.setattr(tf, "x_funding", lambda symbols, end, root=None: fund[fund.symbol.isin(symbols)].reset_index(drop=True))
    _write_quotes(tmp_path / tf.QUOTES, _quote_rows(perp, plan, 6.0, recorder_from=tf.RECORDER_FROM), members=2)
    plan_md = tmp_path / "PLAN.md"
    plan_md.write_text("**R110 — AMENDMENT (the EQUITY names outside F6's list, described rows only) — DRAFT 2026-12-22 for Vadim's word**\n")
    monkeypatch.setattr(tf, "PLAN_MD", plan_md)
    monkeypatch.setattr(bt, "READS", tmp_path / "output/backtest/confirmation_reads.csv")
    bt.READS.parent.mkdir(parents=True)
    bt.READS.write_text("read_at,registration,fold,strategy,params\n2027-04-01 12:00 UTC,R106,F6,refit,{}\n")
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    monkeypatch.delenv("FT2_R110X_R110", raising=False)
    monkeypatch.delenv("FT2_R110_FAQ", raising=False)
    return perp, plan, plan_md, fetched, bt, f6


def test_the_step_rehearsed_guards_counts_then_one_read(tmp_path, monkeypatch, capsys):
    perp, plan, plan_md, fetched, bt, f6 = _session(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="DRAFT is not fetched for or read"):
        tf.xread()
    plan_md.write_text(f"**{tf.HEAD_X} 2026-12-22 12:45 UTC on Vadim's word**\n")
    monkeypatch.delenv("FT2_COMMIT")
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        tf.xread()
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    if pd.Timestamp.now("UTC") < ts("2027-04-01 10:00"):
        with pytest.raises(SystemExit, match="session runs on or after 2027-04-01"):       # nothing of F6 before the session
            tf.xread()
    monkeypatch.setattr(f6, "_after", lambda what: None)
    with pytest.raises(SystemExit, match="is read after R110"):                            # the order: R110's row first
        tf.xread()
    assert not fetched and not tf.RX.exists()
    bt.READS.write_text(bt.READS.read_text() + "2027-04-01 13:00 UTC,R110,F6 — the stock perpetuals' weekends,tradfi_weekend_fade_A,{}\n")
    tf.R110.mkdir(parents=True)
    (tf.R110 / "read.json").write_text(json.dumps({"verdict": "CONFIRMED", "book_A": {"positions": 300, "weekends": 26, "M_gross": 80.0, "M_fee": 70.0, "M_net": 55.0, "t_w": 3.1},
                                                   "validity_2": {"cut": None}}))
    capsys.readouterr()
    tf.xread()
    out = capsys.readouterr().out
    assert out.index("printed before any bar of theirs is fetched") < out.index("validity (1)") < out.index("validity (2)") < out.index("counts (validity (5)") < out.index("READ — described rows")
    assert fetched == [15]                                                                  # the fetch ran once, after validity (1) and (2): 14 planted names and the January listing
    counts_text = (tf.RX / "counts.json").read_text() + out[: out.index("READ — described rows")]
    assert not any(k in counts_text for k in WORDS)                                         # counts only: no return, no label, no mean before the rows
    cn = json.loads((tf.RX / "counts.json").read_text())
    assert cn["names"] == {"stock_perpetuals_in_usdt": 17, "of_them_listed_after_2026-12-22": 1, "of_them_rows_of_F6s_file": ["L00", "L01"], "outside_F6s_list": 15}
    assert cn["names_with_bars"] == 14 and cn["names_without_bars"] == ["XNEW"] and cn["weekends_planned"] == 26 and cn["last_bar"] < "2026-12-22"
    assert cn["volume_line"]["dropped"] == cn["plan_rows"] - 14 * 14 and cn["funding_line"]["dropped"] == 0 and cn["cells"] == 14 * 14 and cn["weekends_with_a_book"] == 14
    assert cn["positions"] == 14 * 4 and cn["legs_on_recorder_weekends"] == 2 * 4 * 5 and cn["of_them_with_a_quote_inside_the_bar"] == 2 * 4 * 4       # 12-19: bars, no quote file
    assert cn["of_them_with_a_quote_inside_the_bar_or_standing"] == cn["of_them_with_a_quote_inside_the_bar"] and cn["quotes"]["missing_files"]
    rec = json.loads((tf.RX / "read.json").read_text())
    d = rec["rows"]
    assert rec["validity_1"]["pass"] and rec["validity_2"]["cut"] is None and "verdict" not in rec and len(rec["names"]) == 15 and len(rec["weekends"]) == 26
    assert d["1_book_A_on_all_weekends"]["positions"] == 56 and d["1_book_A_on_all_weekends"]["M_gross"] > 40 and d["1_beside_R110s_own_rows_never_pooled"]["M_net"] == 55.0
    assert d["2_recorder_weekends"]["weekends"] == 5 and d["2_weekends_before_the_recorder"]["weekends"] == 9 and "2_weekends_from_the_rule_change" not in d
    assert d["3_entry_legs_on_recorder_weekends"]["legs"] == 20 and d["3_entry_legs_on_recorder_weekends"]["with_a_quote_inside_the_bar"] == 16
    assert d["4_entry_legs_without_a_quote_inside_the_bar"] == {"legs": 4, "with_a_standing_quote": 0, "age_s": None, "half_spread_bps": None, "touch_usd": None,
                                                                "touch_under_10000_share": None, "touch_under_1000_share": None}
    assert d["6_both_legs_showed_the_order_at_the_touch"]["positions"] == 0 and d["6_the_rest_on_recorder_weekends"]["positions"] == 20 and d["6_positions_with_a_leg_without_any_quote"] == 4
    led = pd.read_csv(bt.READS)
    assert list(led.registration) == ["R106", "R110"]                                      # described rows: no ledger row of their own
    cells = pd.read_parquet(tf.RX / "cells.parquet")
    assert len(cells) == 196 and set(cells.symbol.str[0]) == {"X"} and cells.tb.max() < ts("2027-03-16")      # R110's names and R109's are in no frame
    with pytest.raises(SystemExit, match="is READ"):
        tf.xread()


def test_after_a_void_of_r110_a_persons_word_and_its_faq_date(tmp_path, monkeypatch, capsys):
    perp, plan, plan_md, fetched, bt, f6 = _session(tmp_path, monkeypatch)
    plan_md.write_text(f"**{tf.HEAD_X} 2026-12-22 12:45 UTC**\n")
    monkeypatch.setattr(f6, "_after", lambda what: None)
    monkeypatch.setenv("FT2_R110X_R110", "void")                                           # R110 voided: no row, no read.json — a person's word
    monkeypatch.setenv("FT2_R110_FAQ", "2026-11-07")
    monkeypatch.setattr(tf, "x_session_list", lambda get=None: (_ for _ in ()).throw(OSError("no route")))
    with pytest.raises(SystemExit, match="exchangeInfo did not answer"):                   # the list did not answer: void before any bar, relaunchable
        tf.xread()
    assert not fetched and not tf.RX.exists()
    monkeypatch.setattr(tf, "x_session_list", lambda get=None: None)
    tf.xread()
    out = capsys.readouterr().out
    assert "the weekends from 2026-11-07 are printed apart" in out
    rec = json.loads((tf.RX / "read.json").read_text())
    d = rec["rows"]
    assert d["1_beside_R110s_own_rows_never_pooled"] is None and rec["validity_2"]["basis"] == "FT2_R110_FAQ" and len(rec["names"]) == 14
    assert d["2_weekends_from_the_rule_change"]["weekends"] == 7 and d["2_weekends_before_the_rule_change"]["weekends"] == 7
    assert list(pd.read_csv(bt.READS).registration) == ["R106"]


def test_validity_1_is_r109s_gross_on_its_own_sample(tmp_path, monkeypatch):
    perp, plan, _, _, _ = _planted(0.5)
    want = _r109_world(tmp_path, monkeypatch, perp, plan)
    rep = tf.x_r109()
    assert rep["pass"] and abs(rep["M_gross"] - want) < 1e-9
    bad = perp.copy()
    w = plan.drop_duplicates("saturday").iloc[4]
    bad.loc[(bad.symbol == "N02") & (bad.open_time == w.reopen + tf.EXIT_A), "close"] *= 1.2
    monkeypatch.setattr(tf, "_load_perp", lambda symbols: bad[bad.symbol.isin(symbols)].reset_index(drop=True))
    with pytest.raises(SystemExit, match="VOID \\(validity \\(1\\)\\)"):
        tf.x_r109()
