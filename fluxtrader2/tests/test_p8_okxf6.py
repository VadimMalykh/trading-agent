"""R127 (ft2/okxf6.py, `fetch | check | read`): R126's rule and pricing on OKX's weekends after R126's cut — the plan's count and its cut
at both ends, the bars' fetch between the two cuts, the funding files and the file never asked for, the bar's four words (the gross
gated, M's own t gating nothing), a draft refused, and the step rehearsed on a planted market: the label-free check (no return in it),
ONE read, a second refused, a hole voiding, fewer than 12 weekends NOT READ. R126's own path is held unchanged by its own tests."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ft2 import okxf6 as f
from ft2 import okxwk as o
from ft2 import tradfi as tf
from test_p8_okxwk import _env, _funding, _priced, _scans, _state, _world, _zip
from test_p8_tradfi import _r109_world, ts


# ------------------------------------------------------------------------------------------------------------ the plan and the cut
def test_the_plan_and_the_cut_at_both_ends():
    nm = o.names()
    plan = f.plan_of(nm)
    assert o._count(plan) == f.PLAN127 == {"names": 29, "cells": 406, "weekends": 14}
    assert sorted(plan.saturday.unique())[0] == date(2026, 9, 19) and plan.saturday.max() == date(2026, 12, 19) and not plan.holiday.any()
    assert plan.close.min() >= f.START == tf.END and (plan.reopen + tf.EXIT_A + o.BAR).max() <= f.CUT == ts("2026-12-22")
    assert plan.groupby("saturday").size().tolist() == [29] * 14
    with pytest.raises(SystemExit, match="the plan is"):
        f.plan_of(nm.iloc[:20])
    bd = o.bar_days(plan, f.CUT)
    assert len(bd) == 812 and bd[["symbol", "day"]].drop_duplicates().shape[0] == 812 and bd.day.min() == date(2026, 9, 20) and bd.day.max() == date(2026, 12, 21)
    with pytest.raises(AssertionError, match="leaves its day or the cut"):                   # R126's own cut still refuses these days
        o.bar_days(plan)
    with pytest.raises(AssertionError, match="never listed"):
        o.listing(4, "NVDA-USDT", date(2026, 9, 20), date(2026, 9, 20), get=lambda u, *_a: _env([]))
    assert o.listing(4, "NVDA-USDT", date(2026, 12, 21), date(2026, 12, 21), get=lambda u, *_a: _env([]), end=f.CUT) == []
    with pytest.raises(AssertionError, match="never listed"):
        o.listing(4, "NVDA-USDT", date(2026, 12, 22), date(2026, 12, 22), get=lambda u, *_a: _env([]), end=f.CUT)


def test_the_bars_between_the_two_cuts(tmp_path):
    asked = []
    step = 300_000
    a, z = o._ms(f.START), o._ms(f.CUT)

    def get(url, *_a):
        after = int(url.split("after=")[1].split("&")[0])
        asked.append(after)
        top = min(after, z + 10 * step) - step                                              # the venue holds bars past the cut: none may come back
        rows = [[str(t), "1", "1", "1", "1", "5", "5", "5", "1"] for t in range(top, top - o.PAGE * step, -step) if t >= a - 3 * step]
        return _env(rows)

    out = o.fetch_bars("A-USDT-SWAP", f.START, root=tmp_path, get=get, pause=0, end=f.CUT)
    assert max(asked) == z and out["ok"] == 1                                                # the first request asks for bars BEFORE the cut
    p = o.load_bars(["A-USDT-SWAP"], root=tmp_path, end=f.CUT)
    assert p.open_time.min() == f.START and p.open_time.max() == f.CUT - o.BAR and len(p) == (z - a) // step
    with pytest.raises(AssertionError, match="validity \\(3\\)"):                            # R126's own loader refuses them
        o.load_bars(["A-USDT-SWAP"], root=tmp_path)


def test_the_funding_files_and_the_one_never_asked_for(tmp_path):
    nm = pd.DataFrame({"symbol": ["A-USDT-SWAP", "B-USDT-SWAP"]})
    asked = []

    def get(url, *_a):
        name = url.rsplit("/", 1)[1]
        asked.append(name)
        if "monthly" in url:
            m = name.rsplit("fundingrates-", 1)[1][:7]
            return _zip([(name.split("-fundingrates")[0], 0.0001, pd.Timestamp(m + "-10", tz="UTC"))])
        d = pd.Timestamp(name.rsplit("fundingrates-", 1)[1][:10], tz="UTC")
        return _zip([(s, 0.0002, d + pd.Timedelta(hours=k)) for s in ("A-USDT-SWAP", "B-USDT-SWAP", "Z-USDT-SWAP") for k in (-8, 0, 8)])

    tot = f.fetch_funding(nm, root=tmp_path, get=get)
    assert tot["ok"] == 2 * 3 + 21 and not tot["err"] and not tot["none"] and not tot["held_back"]
    assert "allswap-fundingrates-2026-12-21.zip" in asked and not any("2026-12-22" in x or "2026-12.zip" in x or "2026-08" in x for x in asked)
    fr, past = o.load_funding(list(nm.symbol), root=tmp_path, end=f.CUT)
    assert past == 0 and fr.ts.max() == ts("2026-12-21 08:00") and set(fr.symbol) == set(nm.symbol)
    assert f.fetch_funding(nm, root=tmp_path, get=get)["skip"] == 27                         # a second run asks for nothing

    def late(url, *_a):                                                                     # a daily file whose stamps run past its date: not written, the fetch fails on it
        if "monthly" in url:
            return get(url)
        d = pd.Timestamp(url.rsplit("fundingrates-", 1)[1][:10], tz="UTC")
        return _zip([("A-USDT-SWAP", 0.0002, d + pd.Timedelta(hours=24))])

    tot = f.fetch_funding(nm, root=tmp_path / "late", get=late)
    assert tot["held_back"] == ["allswap-fundingrates-2026-12-21.zip"] and o.load_funding(["A-USDT-SWAP"], root=tmp_path / "late", end=f.CUT)[1] == 0

    def gone(url, *_a):
        if "monthly/202610" in url:
            raise o.urllib.error.HTTPError(url, 404, "Not Found", None, None)
        return get(url)

    assert f.fetch_funding(nm, root=tmp_path / "gone", get=gone)["none"] == ["A-USDT-SWAP-fundingrates-2026-10.zip", "B-USDT-SWAP-fundingrates-2026-10.zip"]


# ------------------------------------------------------------------------------------------------------------ the bar
def test_the_bars_four_words_and_m_s_t_gates_nothing():
    s = {"no_market_share": 0.0, "M_gross": 40.0, "t_w_gross": 3.0, "p_gross": 0.001, "M_net": 15.0, "t_w": 0.9, "p_net": 0.2}
    assert f.verdict127(s) == "CARRIES OVER TO OKX"                                          # M's own t of 0.9 and p of 0.2 gate nothing
    assert o.verdict126(s) == "NOT DETECTABLE"                                               # R126's bar on the same numbers: not this block's word
    assert f.verdict127({**s, "M_net": 0.0}) == f.verdict127({**s, "M_net": -4.0}) == "UNDER THE COST"
    assert f.verdict127({**s, "t_w_gross": 1.99}) == f.verdict127({**s, "p_gross": 0.051}) == f.verdict127({**s, "M_gross": -1.0, "t_w_gross": -3.0}) == "NOT DETECTABLE"
    assert f.verdict127({**s, "no_market_share": 0.11}) == "NOT TRADEABLE AS PRICED" and f.verdict127({**s, "no_market_share": 0.10}) == "CARRIES OVER TO OKX"
    assert (f.T127, f.P127, f.MIN_WEEKENDS, o.NO_MARKET_MAX) == (2.0, 0.05, 12, 0.10)


# ------------------------------------------------------------------------------------------------------------ the step, rehearsed
def _session(tmp_path, monkeypatch, perp, plan, fund, scans=None, heading=True):
    """The work VM as the step finds it, planted: the registered heading, R109's sample (validity (1)), the fetch's report, the names,
    the frames, the scanned states, R124's cells (the same planted bars: this exchange's venue) and R126's read."""
    _r109_world(tmp_path, monkeypatch, perp, plan)                                          # chdir(tmp_path)
    nm = pd.DataFrame({"symbol": sorted(perp.symbol.unique())})
    nm["base"], nm["binance"], nm["utype"], nm["onboard"] = nm.symbol, nm.symbol, "EQUITY", ts("2026-04-20")
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "docs" / "PLAN.md").write_text(f"{f.HEAD} 2026-12-25\n" if heading else "### R127 — DRAFT 2026-12-25, NOT REGISTERED\n")
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    monkeypatch.setattr(o, "names", lambda path=None: nm)
    monkeypatch.setattr(f, "plan_of", lambda nm_, frozen=True: plan)
    monkeypatch.setattr(f, "_frames", lambda nm_: (perp, fund, 0))
    monkeypatch.setattr(o, "scan_all", lambda plan_, root=None, workers=None, end=None: scans if scans is not None else _scans(plan_))
    f.OUT.mkdir(parents=True, exist_ok=True)
    (f.OUT / "fetch.json").write_text(json.dumps({"fetched_at": "t", "commit": "abc1234", "validity_2": {"article_equal": True}, "bars": {"N00": {"ok": 1}},
                                                  "funding": {"ok": 1, "skip": 0, "none": [], "err": [], "held_back": []}, "books": {"ok": 1, "err": 0, "unlisted": []}}))
    c, _ = o.cells_of(plan, perp, vol_line=False)
    c["side"] = tf.sides(c.x.to_numpy(), c.saturday.to_numpy())
    f.R124_CELLS.parent.mkdir(parents=True, exist_ok=True)
    c.to_parquet(f.R124_CELLS, index=False)
    o.OUT.mkdir(parents=True, exist_ok=True)
    (o.OUT / "read.json").write_text(json.dumps({"book_A": {"positions": 160, "M_gross": 87.5, "M_net": 63.0, "t_w": 3.41, "se_w": 17.8},
                                                 "walked_cost_bps": {"positions_round_trip [median, 90 %, mean]": {"10000": [11.2, 24.6, 12.6]}, "hedge_a_position [median, 90 %, mean]": [1.9, 4.0, 2.1]}}))
    return nm


def test_a_draft_is_not_fetched_for_checked_or_read(tmp_path, monkeypatch):
    perp, plan, fund = _world()
    _session(tmp_path, monkeypatch, perp, plan, fund, heading=False)
    for step in (f.fetch, f.check, f.read):
        with pytest.raises(SystemExit, match="R127.*a draft is not coded against"):
            step()
    monkeypatch.delenv("FT2_COMMIT")
    with pytest.raises(SystemExit, match="FT2_COMMIT is not set"):
        f.check()


def test_the_step_rehearsed_check_then_one_read(tmp_path, monkeypatch, capsys):
    perp, plan, fund = _world()
    _session(tmp_path, monkeypatch, perp, plan, fund)
    with pytest.raises(SystemExit, match="missing or did not pass"):
        f.read()
    f.check()
    out = capsys.readouterr().out
    chk = json.loads((f.OUT / "check.json").read_text())
    assert chk["pass"] and chk["planted_file_rebuilt"]["pass"] and chk["entering"]["weekends_with_a_book"] == 17 and chk["states_a_leg"]["with_fewer_than_5"] == 0
    assert chk["walked_cost_bps"]["positions_round_trip [median, 90 %, mean]"]["10000"][0] == 6.0 and not any(chk["validity_3_the_cut"].values())
    assert set(chk["walked_cost_bps_by_weekend_positions_round_trip_at_10000 [median]"].values()) == {6.0}
    assert chk["funding"]["settlements_inside_a_positions_hold"] == {"1": chk["entering"]["positions"]}
    for word in ("M_gross", "M_net", "M_fee", "t_w", "hA", "rA", "verdict", "CARRIES", "gross"):   # the check prints and writes no return
        assert word not in out and word not in json.dumps(chk), word
    f.read()
    out = capsys.readouterr().out
    rec = json.loads((f.OUT / "read.json").read_text())
    assert rec["verdict"] == rec["book_A"]["verdict"] == "CARRIES OVER TO OKX" and rec["book_A"]["no_market"] == 0 and rec["validity_1"]["pass"] and rec["cut"].startswith("2026-12-22")
    assert out.index("MDE") < out.index("net of all") and "gating nothing" in out and (f.OUT / "cells.parquet").exists()
    c = _priced(perp, plan, fund, _scans(plan))                                             # the same cells by R126's own path: the same numbers
    want = o.stats126(c, sorted(plan.saturday.unique()), quiet=True)
    assert all(abs(rec["book_A"][k] - want[k]) < 1e-9 for k in ("M_gross", "M_net", "t_w", "t_w_gross", "p_gross", "p_net", "mde"))
    d = rec["described"]
    assert not [k for k, v in d.items() if isinstance(v, str) and v.startswith("FAILED")], d
    assert d["at_50000"]["M_net"] < d["at_25000"]["M_net"] < rec["book_A"]["M_net"]
    b = d["beside_this_exchange (R124's saved cells; a gap between venues is a row, not a trade)"]
    assert b["okx_positions_in_both"] == b["of_them_the_same_side_on_this_exchange"] == rec["book_A"]["positions"] and b["rank_corr_x_pooled"] > 0.999
    wk = b["by_weekend [okx net of all, okx gross, this exchange's gross of R124's own positions]"]
    assert len(wk) == 17 and all(abs(v[1] - v[2]) < 0.06 for v in wk.values())               # the same planted bars on both venues: the same gross a weekend
    assert abs(np.mean([v[0] for v in wk.values()]) - rec["book_A"]["weekend_mean_net"]) < 0.06
    assert d["beside_R126"]["R126 (18 weekends to 2026-09-12)"]["M_net"] == 63.0 and d["beside_R126"]["R127 (14 weekends from 2026-09-19)"]["positions"] == rec["book_A"]["positions"]
    assert d["first_half_of_the_weekends"]["positions"] + d["second_half"]["positions"] == rec["book_A"]["positions"]
    for step in (f.read, f.check, f.fetch):
        with pytest.raises(SystemExit, match="it is read once"):
            step()


def test_a_hole_voids_and_the_cut_voids(tmp_path, monkeypatch, capsys):
    perp, plan, fund = _world()
    c0 = _priced(perp, plan, fund, _scans(plan))
    r = c0[c0.side != 0].iloc[3]
    scans = _scans(plan, states={(r.symbol, r.saturday, "a"): [_state()] * 4})
    _session(tmp_path, monkeypatch, perp, plan, fund, scans=scans)
    f.check()
    chk = json.loads((f.OUT / "check.json").read_text())
    assert not chk["pass"] and chk["states_a_leg"]["POSITIONS_without_a_cost_row"] == [f"{r.symbol} {r.saturday}"]
    with pytest.raises(SystemExit, match="did not pass"):
        f.read()
    chk["pass"] = True
    (f.OUT / "check.json").write_text(json.dumps(chk))
    with pytest.raises(SystemExit, match="validity \\(5\\)"):
        f.read()
    assert not (f.OUT / "read.json").exists() and not (f.OUT / "cells.parquet").exists()
    inside = fund[(fund.symbol == r.symbol) & (fund.ts > r.t1 + o.BAR) & (fund.ts <= r.ta + o.BAR)]
    monkeypatch.setattr(o, "scan_all", lambda plan_, root=None, workers=None, end=None: _scans(plan_))
    monkeypatch.setattr(f, "_frames", lambda nm_: (perp, fund.drop(inside.index), 0))
    with pytest.raises(SystemExit, match="validity \\(5\\)"):
        f.read()
    monkeypatch.setattr(f, "_frames", lambda nm_: (perp, fund, 2))                           # a funding row from the cut on
    with pytest.raises(SystemExit, match="validity \\(3\\)"):
        f.read()
    late = pd.concat([perp, perp.iloc[:1].assign(open_time=f.CUT)], ignore_index=True)       # a bar at the cut
    monkeypatch.setattr(f, "_frames", lambda nm_: (late, fund, 0))
    with pytest.raises(SystemExit, match="validity \\(3\\)"):
        f.read()
    assert not (f.OUT / "read.json").exists()
    capsys.readouterr()


def test_fewer_than_twelve_weekends_is_not_read(tmp_path, monkeypatch, capsys):
    perp, plan, fund = _world(weeks=11)
    _session(tmp_path, monkeypatch, perp, plan, fund)
    f.check()
    chk = json.loads((f.OUT / "check.json").read_text())
    assert not chk["pass"] and chk["validity_6_weekends_with_a_book"] == 11
    chk["pass"] = True
    (f.OUT / "check.json").write_text(json.dumps(chk))
    f.read()
    rec = json.loads((f.OUT / "read.json").read_text())
    assert rec["verdict"] == "NOT READ" and "book_A" not in rec and not (f.OUT / "cells.parquet").exists()
    assert "NOT READ" in capsys.readouterr().out


def test_the_frames_keep_the_two_roots_apart(tmp_path, monkeypatch):
    def bars(root, name, times):
        import gzip
        d = root / "candles5m"
        d.mkdir(parents=True, exist_ok=True)
        with gzip.open(d / f"{name}.jsonl.gz", "wt") as g:
            for t in times:
                g.write(json.dumps([str(o._ms(t)), "1", "1", "1", "1", "5", "5", "5", "1"]) + "\n")

    old, new = tmp_path / "old", tmp_path / "new"
    monkeypatch.setattr(o, "RAW", old)
    monkeypatch.setattr(f, "RAW", new)
    (new / "funding").mkdir(parents=True)
    (new / "funding" / "x.zip").write_bytes(_zip([("A-USDT-SWAP", 0.0001, ts("2026-10-01")), ("A-USDT-SWAP", 0.0001, f.CUT)]))
    nm = pd.DataFrame({"symbol": ["A-USDT-SWAP"]})
    bars(old, "A-USDT-SWAP", [f.START - o.BAR])
    bars(new, "A-USDT-SWAP", [f.START, f.START + o.BAR])
    perp, fund, past = f._frames(nm)
    assert perp.open_time.tolist() == [f.START - o.BAR, f.START, f.START + o.BAR] and past == 1 and fund.ts.tolist() == [ts("2026-10-01")]
    bars(new, "A-USDT-SWAP", [f.START - o.BAR, f.START])
    with pytest.raises(AssertionError, match="this block's root before"):
        f._frames(nm)
    bars(new, "A-USDT-SWAP", [f.START])
    bars(old, "A-USDT-SWAP", [f.START])
    with pytest.raises(AssertionError, match="R126's root at or after"):
        f._frames(nm)
