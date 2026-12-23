"""R124 (ft2/tradfi.py, `echeck | eread`): R109's book (A), unchanged, on R109's own names on the 14 weekends of F6 that have passed —
the registered names and the plan's counts, the cut (nothing at or after 2026-12-22 is asked for; a late bar, funding row or file
voids), the bar's three words at t 2.0, the funding count's call landing in this block's own root and never in R110's, and the whole
step rehearsed on planted bars: a draft refused, the label-free check printing no return, ONE read, a second one refused."""
import hashlib
import json
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ft2 import tradfi as tf
from test_p8_tradfi import _exchange, _funding8, _planted, _quote_rows, _r109_world, _write_quotes, ts

COLS = ["symbol", "open_time", "high", "low", "close", "volume", "quote_volume"]
EARLY = dict(start="2026-08-28", end="2026-12-22", weeks=14)          # bars for the weekends 2026-09-19 … 12-19: the fourteen, five of them the recorder's
FAQ = "Price Index\nIn closed hours the index follows the order book.\n"
FETCHED = {"totals": {"ok": 14}, "decembers_funding_by_the_call": {"ok": 14, "skip": 0, "err": 0}, "files_of_a_day_at_or_after_the_cut_asked_for": 0, "per_name": {}}
RETURN_WORDS = ("M_gross", "M_net", "gross", "t_w", "bps a position", "MDE", "mde")


def test_the_registered_names_and_the_fourteen_weekends():
    nm = tf.e_names()
    assert len(nm) == 29 and set(nm.utype) == {"EQUITY"} and nm.onboard.max() < ts("2026-09-15")          # R109's own names, all listed inside F5
    plan = tf.e_plan(nm)
    sat = sorted(plan.saturday.unique())
    assert {"names": plan.symbol.nunique(), "cells": len(plan), "weekends": len(sat)} == tf.PLAN124 == {"names": 29, "cells": 406, "weekends": 14}
    assert (sat[0], sat[-1]) == (date(2026, 9, 19), date(2026, 12, 19)) and not plan.holiday.any() and (plan["mode"] == "orderbook").all()
    assert plan.close.min() >= ts("2026-09-17") and (plan.reopen + tf.EXIT_A + tf.BAR).max() <= tf.CUT124 == ts("2026-12-22")
    assert sum(s >= tf.RECORDER_FROM for s in sat) == 5                                     # the registration's 5 of 14
    win = tf.quote_windows(plan)
    assert len(win) == 2 * 5 and max(b for _, b in win) <= tf.CUT124                        # exit (B)'s bar of the last weekend closes before the cut
    assert set(sat) < set(tf.f6_plan(nm, *tf._f6_span()).saturday)                          # the 14 are R110's first 14 of 26 — the same calendar
    with pytest.raises(SystemExit, match="the plan is"):                                    # another list is not the registration's
        tf.e_plan(nm.iloc[:20])
    late = nm.assign(onboard=ts("2026-10-01"))
    with pytest.raises(SystemExit, match="VOID"):                                           # names that did not trade on the first weekends
        tf.e_plan(late)
    assert (tf.T124, tf.P124, tf.MIN_WEEKENDS124) == (2.0, 0.05, 12) and tf.RAW124 != tf.RAW and tf.R124 != tf.R110


def test_the_bars_three_words():
    s = {"M_net": 12.0, "t_w": 2.1, "p_net": 0.04, "t_w_gross": 3.0, "p_gross": 0.001}
    assert tf.verdict124(s) == "CONFIRMED EARLY"
    assert tf.verdict124({**s, "t_w": 1.9}) == "NOT CONFIRMED EARLY" and tf.verdict110({**s, "t_w": 1.9}) == "CONFIRMED"      # R110's own bar is not this block's
    assert tf.verdict124({**s, "p_net": 0.06}) == "NOT CONFIRMED EARLY"
    assert tf.verdict124({**s, "M_net": -3.0, "t_w": -0.4, "p_net": 0.6}) == "UNDER THE COST"
    assert tf.verdict124({**s, "M_net": -3.0, "t_w": -0.4, "p_net": 0.6, "t_w_gross": 1.9}) == "NOT CONFIRMED EARLY"
    assert tf.verdict124({**s, "t_w": float("nan")}) == "NOT CONFIRMED EARLY"


def test_the_fetch_asks_for_nothing_at_or_after_the_cut(tmp_path, monkeypatch):
    from ft2 import archive
    asked = {"monthly": [], "daily": [], "rest": []}
    monkeypatch.setattr(archive, "fetch_monthly", lambda kind, symbol, sub="", months=None, market="futures/um", root=None: asked["monthly"].append((kind, sub, tuple(months), root)) or {"ok": len(months)})
    monkeypatch.setattr(archive, "fetch_daily", lambda kind, symbol, start, end, sub="", market="futures/um", root=None: asked["daily"].append((kind, start, end, root)) or {"ok": 21})
    monkeypatch.setattr(archive, "_get", lambda url: asked["rest"].append(url) or json.dumps([{"fundingTime": int(ts("2026-12-21 16:00").value // 10**6) + 2, "fundingRate": "0.0001"}]).encode())
    monkeypatch.setattr(tf, "RAW124", tmp_path / "early")
    nm = pd.DataFrame({"symbol": ["AAAUSDT", "BBBUSDT"], "utype": "EQUITY", "onboard": ts("2026-05-01")})
    rep = tf.e_fetch(nm)
    assert rep["files_of_a_day_at_or_after_the_cut_asked_for"] == 0 and rep["decembers_funding_by_the_call"] == {"ok": 2, "skip": 0, "err": 0}
    assert {m[2] for m in asked["monthly"] if m[0] == "klines"} == {("2026-08", "2026-09", "2026-10", "2026-11")}
    assert {m[2] for m in asked["monthly"] if m[0] == "fundingRate"} == {("2026-09", "2026-10", "2026-11")}
    assert {(d[1], d[2]) for d in asked["daily"]} == {(date(2026, 12, 1), date(2026, 12, 21))}
    assert all(r[-1] == tmp_path / "early" for r in asked["monthly"] + asked["daily"])       # its own root — never R110's
    lo, hi = int(ts("2026-12-01").value // 10**6), int(tf.CUT124.value // 10**6) - 1
    assert all(f"startTime={lo}&endTime={hi}" in u for u in asked["rest"]) and len(asked["rest"]) == 2
    assert sorted(f.name for f in (tmp_path / "early" / "fundingRest").iterdir()) == ["AAAUSDT-20261201_20261221.json", "BBBUSDT-20261201_20261221.json"]
    monkeypatch.setattr(archive, "_get", lambda url: (_ for _ in ()).throw(OSError("no route")))
    with pytest.raises(SystemExit) as e:                                                    # a failed call is exit 2 — nothing is read
        tf.e_fetch(nm.assign(symbol=["CCCUSDT", "DDDUSDT"]))
    assert e.value.code == 2


def test_the_funding_table_and_the_late_files(tmp_path):
    d = tmp_path / "fundingRate" / "AAAUSDT"
    d.mkdir(parents=True)
    ms = lambda s: int(ts(s).value // 10**6)                                                # noqa: E731
    with zipfile.ZipFile(d / "AAAUSDT-fundingRate-2026-11.zip", "w") as zf:
        zf.writestr("AAAUSDT-fundingRate-2026-11.csv", f"calc_time,funding_interval_hours,last_funding_rate\n{ms('2026-11-30 16:00')},8,0.0003\n{ms('2026-12-01 00:00') + 4},8,0.0004\n")
    (d / "AAAUSDT-fundingRate-2026-11.zip.ok").touch()
    r = tmp_path / "fundingRest"
    r.mkdir()
    (r / "AAAUSDT-20261201_20261221.json").write_text(json.dumps([{"fundingTime": ms("2026-12-01 00:00"), "fundingRate": "0.0009"}, {"fundingTime": ms("2026-12-01 08:00") + 3, "fundingRate": "-0.0002"}]))
    (r / "AAAUSDT-f6.json").write_text(json.dumps([{"fundingTime": ms("2026-12-05 00:00"), "fundingRate": "0.5"}]))      # the count's own file: read by `fund_count110`'s merge alone
    f = tf.e_funding(["AAAUSDT", "BBBUSDT"], tmp_path)
    assert list(f.ts) == [ts("2026-11-30 16:00"), ts("2026-12-01 00:00"), ts("2026-12-01 08:00")] and list(f.rate) == [0.0003, 0.0004, -0.0002]     # one row a stamp: the archive's stands
    k = tmp_path / "klines" / "AAAUSDT"
    k.mkdir(parents=True)
    for name in ("AAAUSDT-5m-2026-11.zip", "AAAUSDT-5m-2026-12-21.zip", "AAAUSDT-5m-2026-12-22.zip", "AAAUSDT-5m-2026-12.zip", "AAAUSDT-5m-2027-01-03.zip"):
        (k / name).touch()
    (d / "AAAUSDT-fundingRate-2026-12.zip").touch()
    assert tf.e_late_files(tmp_path) == ["AAAUSDT-fundingRate-2026-12.zip", "AAAUSDT-5m-2026-12-22.zip", "AAAUSDT-5m-2026-12.zip", "AAAUSDT-5m-2027-01-03.zip"]
    assert tf.e_late_files(tmp_path / "nothing") == []


def _world(tmp_path, monkeypatch, comeback, seed=7, fund_of=None, **kw):
    """R109's sample (planted, bars before 2026-09-15) and the same names' planted bars on F6's passed days, as the work VM holds them."""
    from ft2 import backtest as bt
    old_perp, old_plan, _, _, _ = _planted(0.5)
    _r109_world(tmp_path, monkeypatch, old_perp, old_plan)                                 # chdir(tmp_path) inside
    perp, _, _, _, _ = _planted(comeback, seed=seed, **{**EARLY, **kw})
    perp = perp[COLS]
    nm = pd.DataFrame({"symbol": sorted(perp.symbol.unique()), "utype": "EQUITY", "onboard": ts("2026-08-28")})
    plan = tf.e_plan(nm, frozen=False)
    monkeypatch.setattr(tf, "e_names", lambda: nm)
    monkeypatch.setattr(tf, "PLAN124", {"names": 14, "cells": len(plan), "weekends": 14})
    monkeypatch.setattr(tf, "_load_f6", lambda symbols, end, root=None: perp[perp.symbol.isin(symbols) & (perp.open_time < end)].reset_index(drop=True))
    fund = (fund_of(perp, plan) if fund_of else _funding8(perp))
    fund = fund[fund.ts < tf.CUT124].reset_index(drop=True)
    monkeypatch.setattr(tf, "e_funding", lambda symbols, root=None: fund[fund.symbol.isin(symbols)].reset_index(drop=True))
    monkeypatch.setattr(tf, "e_fetch", lambda nm, root=None: dict(FETCHED))
    monkeypatch.setattr(tf, "DRAWS", 200)
    tf.FAQ_1204.parent.mkdir(parents=True)
    tf.FAQ_1204.write_text(FAQ)
    monkeypatch.setattr(tf, "FAQ_1204_MD5", hashlib.md5(FAQ.encode()).hexdigest()[:8])
    monkeypatch.setattr(tf, "faq_fetch", lambda: FAQ)
    _write_quotes(tmp_path / tf.QUOTES, _quote_rows(perp, plan, 6.0, recorder_from=tf.RECORDER_FROM), members=2)
    plan_md = tmp_path / "PLAN.md"
    plan_md.write_text("### R124 — DRAFT 2026-12-23, NOT REGISTERED\n")
    monkeypatch.setattr(tf, "PLAN_MD", plan_md)
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    monkeypatch.delenv("FT2_R124_FAQ", raising=False)
    monkeypatch.setattr(bt, "READS", tmp_path / "output/backtest/confirmation_reads.csv")
    bt.READS.parent.mkdir(parents=True)
    bt.READS.write_text("read_at,registration,fold,strategy,params\n2026-12-11 12:00 UTC,R119,F3,deepbid,{}\n")
    return perp, nm, plan, fund, plan_md, bt


def _untouched(tmp_path):
    """R110's root and folder: nothing of this block lands there, and the module's root is put back."""
    return tf.RAW == Path("data/raw/external/binance_tradfi") and not (tmp_path / tf.RAW).exists() and not (tmp_path / tf.R110).exists()


def test_the_step_rehearsed_check_then_one_read(tmp_path, monkeypatch, capsys):
    perp, nm, plan, fund, plan_md, bt = _world(tmp_path, monkeypatch, 0.5)
    for step in (tf.echeck, tf.eread):                                                     # a draft is not fetched for, checked or read
        with pytest.raises(SystemExit, match="REGISTERED"):
            step()
    plan_md.write_text("## 8\n### R124 — REGISTERED 2026-12-23 22:25 UTC on Vadim's word\n")
    monkeypatch.delenv("FT2_COMMIT")
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        tf.eread()
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    with pytest.raises(SystemExit, match="validity \\(4\\) comes BEFORE the read"):        # no check yet
        tf.eread()
    capsys.readouterr()
    tf.echeck()
    out = capsys.readouterr().out
    assert out.index("printed before any bar") < out.index("validity (1)") < out.index("validity (2)") < out.index("validity (3)") < out.index("the label-free counts")
    chk = json.loads((tf.R124 / "check.json").read_text())
    e = chk["entering"]
    assert chk["pass"] and chk["names_with_bars"] == 14 and chk["last_bar"] < "2026-12-22" and chk["validity_1"]["pass"] and chk["validity_2"]["changed"] is False
    assert chk["validity_3_at_or_after_the_cut"] == {"bars": 0, "funding_rows": 0, "quotes": 0, "files": []} and chk["volume_line"]["dropped"] == 0
    assert e["cells"] == 14 * 14 and e["positions"] == 14 * 4 and e["weekends_with_a_book"] == 14 and e["positions_without_a_cost_row"] == 0
    assert e["recorder_weekends_with_a_book"] == 5 and e["legs_on_recorder_weekends"] == 40 == e["of_them_priced_from_a_quote"] and e["legs_priced_by_the_proxy_row"] == 72
    assert e["share_of_positions_whose_entry_bar_traded_under_the_order"] == 1.0            # the planted bars trade ≈ 5,000 a bar: counted, not a gate
    assert chk["validity_5"]["failing_before_the_call"] == [] and chk["validity_5"]["positions"] == 56
    text = (tf.R124 / "check.json").read_text() + out[out.index("validity (2)"):]
    assert not any(k in text for k in RETURN_WORDS)                                        # counts only: no return, no label, no mean of an F6 weekend
    assert not (tf.R124 / "read.json").exists() and not (tf.R124 / "cells.parquet").exists() and list(pd.read_csv(bt.READS).registration) == ["R119"]
    tf.echeck()                                                                            # label-free: it may be run again
    tf.eread()
    out = capsys.readouterr().out
    assert out.index("validity (1)") < out.index("validity (3)") < out.index("validity (5)") < out.index("the MDE, before M") < out.index("R124 READ")
    rec = json.loads((tf.R124 / "read.json").read_text())
    s = rec["book_A"]
    assert rec["verdict"] == "CONFIRMED EARLY" and s["M_gross"] > 50 and s["positions"] == 56 and s["weekends"] == 14 and s["t_w"] >= 2.0 and "described_error" not in rec
    d = rec["described"]
    assert d["recorder_weekends"]["weekends"] == 5 and d["weekends_before_the_recorder"]["weekends"] == 9 and "holiday_weekends" not in d
    assert d["first_half_of_the_weekends"]["weekends"] == 7 == d["second_half"]["weekends"] and d["book_B_exit"]["positions"] == 56
    assert d["legs"]["priced_from_a_quote"] == 40 and d["legs"]["half_spread_bps_median_quoted"] == 6.0 and d["where_the_gross_is_made"]["positions_with_mids"] == 20
    assert d["R109s_156_positions"]["positions"] > 0 and d["without_the_hedge"]["positions"] == 56 and d["proxy_cost_throughout"]["positions"] == 56
    assert d["pooled_with_R109 (two samples, by weekend — not a statistic of either)"]["positions"] == 56 + d["R109s_156_positions"]["positions"]
    led = pd.read_csv(bt.READS)
    assert list(led.registration) == ["R119", "R124"] and led.fold.iloc[1] == tf.FOLD124 != tf.FOLD110 and "F6" != led.fold.iloc[1]
    assert json.loads(led.params.iloc[1]) == {"lead_h": 2.0, "fifth": 5, "min_n": 10, "t_bar": 2.0, "verdict": "CONFIRMED EARLY", "commit": "abc1234"}
    cells = pd.read_parquet(tf.R124 / "cells.parquet")
    assert len(cells) == 196 and (cells.tb + tf.BAR).max() <= tf.CUT124 and cells[cells.saturday >= tf.RECORDER_FROM].half_e.notna().all()
    assert _untouched(tmp_path)
    for step in (tf.eread, tf.echeck):
        with pytest.raises(SystemExit, match="is READ"):
            step()
    (tf.R124 / "read.json").unlink()                                                       # even without the file the ledger refuses
    with pytest.raises(SystemExit, match="read once"):
        tf.eread()


def test_something_at_or_after_the_cut_voids(tmp_path, monkeypatch):
    perp, nm, plan, fund, plan_md, bt = _world(tmp_path, monkeypatch, 0.5)
    late = pd.concat([fund, pd.DataFrame({"symbol": ["N00"], "ts": [tf.CUT124], "rate": [0.0001]})], ignore_index=True)
    monkeypatch.setattr(tf, "e_funding", lambda symbols, root=None: late)
    with pytest.raises(SystemExit, match="VOID \\(validity \\(3\\)\\)"):                   # a settlement stamped at the cut
        tf.e_frames(nm, plan)
    monkeypatch.setattr(tf, "e_funding", lambda symbols, root=None: fund)
    bar = perp.iloc[[-1]].assign(open_time=tf.CUT124)
    monkeypatch.setattr(tf, "_load_f6", lambda symbols, end, root=None: pd.concat([perp, bar], ignore_index=True))
    with pytest.raises(SystemExit, match="VOID \\(validity \\(3\\)\\)"):                   # a bar that opens at the cut
        tf.e_frames(nm, plan)
    monkeypatch.setattr(tf, "_load_f6", lambda symbols, end, root=None: perp)
    (tmp_path / tf.RAW124 / "klines" / "N00").mkdir(parents=True)
    (tmp_path / tf.RAW124 / "klines" / "N00" / "N00-5m-2026-12-22.zip").touch()
    with pytest.raises(SystemExit, match="VOID \\(validity \\(3\\)\\)"):                   # a file of the cut's day in the block's root
        tf.e_frames(nm, plan)
    (tmp_path / tf.RAW124 / "klines" / "N00" / "N00-5m-2026-12-22.zip").unlink()
    assert tf.e_frames(nm, plan)[-1] == {"bars": 0, "funding_rows": 0, "quotes": 0, "files": []}


def test_a_funding_hole_is_repaired_into_this_blocks_own_root(tmp_path, monkeypatch, capsys):
    from ft2 import archive
    w = {}

    def fund_of(perp, plan):
        w["sat"], w["reopen"] = plan.drop_duplicates("saturday").iloc[3].saturday, plan.drop_duplicates("saturday").iloc[3].reopen
        f = _funding8(perp)
        return f[f.ts != w["reopen"].floor("8h")].reset_index(drop=True)                    # the settlement inside one weekend's hold is in no file
    perp, nm, plan, fund, plan_md, bt = _world(tmp_path, monkeypatch, 0.5, fund_of=fund_of)
    plan_md.write_text("### R124 — REGISTERED 2026-12-23 22:25 UTC\n")
    asked = []
    monkeypatch.setattr(archive, "_get", _exchange(perp, asked))
    tf.echeck()
    chk = json.loads((tf.R124 / "check.json").read_text())
    v5 = chk["validity_5"]
    assert chk["pass"] and len(v5["failing_before_the_call"]) == 4 and v5["failing_after_the_call"] == [] and v5["call"] == {"ok": 4, "skip": 0, "err": 0} and len(asked) == 4
    lo, hi = int(ts("2026-09-17").value // 10**6), int(tf.CUT124.value // 10**6) - 1
    assert all(f"startTime={lo}&endTime={hi}" in u for u in asked)                         # F6's start → the cut − 1 ms: nothing later is asked for
    files = sorted((tmp_path / tf.RAW124 / "fundingRest").iterdir())
    assert len(files) == 4 and all(f.name.endswith("-f6.json") for f in files)
    assert max(r["fundingTime"] for f in files for r in json.loads(f.read_text())) < int(tf.CUT124.value // 10**6)
    assert _untouched(tmp_path)                                                            # April's R110 finds no `-f6.json` that stops at the cut
    assert not any(k in (tf.R124 / "check.json").read_text() for k in RETURN_WORDS)
    tf.eread()
    rec = json.loads((tf.R124 / "read.json").read_text())
    assert rec["verdict"] == "CONFIRMED EARLY" and rec["validity_5"]["call"] == {"ok": 0, "skip": 4, "err": 0} and len(asked) == 4       # the check's files: the same path, no second call
    cells = pd.read_parquet(tf.R124 / "cells.parquet")
    pos = cells[cells.side != 0]
    assert len(pos[pos.saturday == w["sat"]]) == 4 and np.allclose(pos.fundA, 1.0)         # the settlement is paid, not read as zero — and no stamp twice
    assert _untouched(tmp_path)


def test_a_hole_that_stays_voids_and_spends_nothing(tmp_path, monkeypatch, capsys):
    from ft2 import archive

    def fund_of(perp, plan):
        r = plan.drop_duplicates("saturday").iloc[3].reopen
        f = _funding8(perp)
        return f[f.ts != r.floor("8h")].reset_index(drop=True)
    perp, nm, plan, fund, plan_md, bt = _world(tmp_path, monkeypatch, 0.5, fund_of=fund_of)
    plan_md.write_text("### R124 — REGISTERED 2026-12-23 22:25 UTC\n")
    monkeypatch.setattr(archive, "_get", lambda url: (_ for _ in ()).throw(OSError("no route")))
    tf.echeck()
    chk = json.loads((tf.R124 / "check.json").read_text())
    assert chk["pass"] is False and "VOID (validity (5))" in chk["validity_5"]             # the check says so before anything is read
    with pytest.raises(SystemExit, match="did not pass"):
        tf.eread()
    (tf.R124 / "check.json").write_text(json.dumps({**chk, "pass": True}))                 # even past the check the read's own line holds
    with pytest.raises(SystemExit, match="R124 VOID \\(validity \\(5\\)\\)"):
        tf.eread()
    assert not (tf.R124 / "read.json").exists() and not (tf.R124 / "cells.parquet").exists() and list(pd.read_csv(bt.READS).registration) == ["R119"]
    assert _untouched(tmp_path)


def test_no_comeback_is_not_confirmed_early(tmp_path, monkeypatch):
    perp, nm, plan, fund, plan_md, bt = _world(tmp_path, monkeypatch, 0.0, seed=12)
    plan_md.write_text("### R124 — REGISTERED 2026-12-23 22:25 UTC\n")
    tf.echeck()
    tf.eread()
    rec = json.loads((tf.R124 / "read.json").read_text())
    assert rec["verdict"] == "NOT CONFIRMED EARLY" and abs(rec["book_A"]["u_gross"]) < 3 and rec["book_A"]["mde"] > 0
    assert json.loads(pd.read_csv(bt.READS).params.iloc[-1])["verdict"] == "NOT CONFIRMED EARLY"


def test_fewer_than_twelve_weekends_is_not_read(tmp_path, monkeypatch):
    perp, nm, plan, fund, plan_md, bt = _world(tmp_path, monkeypatch, 0.5, weeks=9, end="2026-11-17")       # bars for nine weekends only
    plan_md.write_text("### R124 — REGISTERED 2026-12-23 22:25 UTC\n")
    tf.echeck()
    chk = json.loads((tf.R124 / "check.json").read_text())
    assert chk["pass"] is False and chk["entering"]["weekends_with_a_book"] == 9 and chk["volume_line"]["dropped"] == 5 * 14
    (tf.R124 / "check.json").write_text(json.dumps({**chk, "pass": True}))
    tf.eread()
    rec = json.loads((tf.R124 / "read.json").read_text())
    assert rec["verdict"] == "NOT READ" and rec["book_A"] is None and "described" not in rec and not (tf.R124 / "cells.parquet").exists()
    assert json.loads(pd.read_csv(bt.READS).params.iloc[-1])["verdict"] == "NOT READ"


def test_a_changed_faq_stops_before_the_fetch(tmp_path, monkeypatch):
    perp, nm, plan, fund, plan_md, bt = _world(tmp_path, monkeypatch, 0.5)
    plan_md.write_text("### R124 — REGISTERED 2026-12-23 22:25 UTC\n")
    fetched = []
    monkeypatch.setattr(tf, "e_fetch", lambda nm, root=None: fetched.append(1) or dict(FETCHED))
    monkeypatch.setattr(tf, "faq_fetch", lambda: FAQ.replace("follows the order book", "is fixed"))
    with pytest.raises(SystemExit) as e:
        tf.echeck()
    assert e.value.code == 3 and not fetched and "is fixed" in (tf.R124 / "faq_diff.txt").read_text() and not (tf.R124 / "check.json").exists()
    monkeypatch.setattr(tf, "faq_fetch", lambda: (_ for _ in ()).throw(OSError("no route")))
    with pytest.raises(SystemExit) as e:                                                    # no answer: stopped as well
        tf.echeck()
    assert e.value.code == 3 and not fetched
    monkeypatch.setenv("FT2_R124_FAQ", "2026-11-07")                                        # the one word is `none`
    with pytest.raises(SystemExit, match="the one word is"):
        tf.echeck()
    monkeypatch.setenv("FT2_R124_FAQ", "none")
    tf.echeck()
    chk = json.loads((tf.R124 / "check.json").read_text())
    assert fetched == [1] and chk["pass"] and chk["validity_2"]["basis"] == "Vadim's word in FT2_R124_FAQ"
    assert not (tmp_path / tf.R110).exists()                                               # the diff went to this block's folder


def test_validity_1_is_r109s_gross_on_its_own_sample(tmp_path, monkeypatch):
    perp, plan, _, _, _ = _planted(0.5)
    want = _r109_world(tmp_path, monkeypatch, perp, plan)
    rep, c = tf.e_r109()
    ref, _ = tf.r109_rerun()                                                               # R110's own check: the same path, the same number
    assert rep["pass"] and abs(rep["M_gross"] - want) < 1e-9 and abs(rep["M_gross"] - ref["M_gross"]) < 1e-12 and abs(rep["M_net"] - ref["M_net"]) < 1e-12
    bad = perp.copy()
    w = plan.drop_duplicates("saturday").iloc[4]
    bad.loc[(bad.symbol == "N02") & (bad.open_time == w.reopen + tf.EXIT_A), "close"] *= 1.2
    monkeypatch.setattr(tf, "_load_perp", lambda symbols: bad[bad.symbol.isin(symbols)].reset_index(drop=True))
    with pytest.raises(SystemExit, match="R124 VOID \\(validity \\(1\\)\\)"):
        tf.e_r109()
