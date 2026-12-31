"""R133 (ft2/hlwk.py, `check | read`): R109's weekend rule on Hyperliquid's sealed hourly bars, gross only — the seals, the names and
the two stand-ins, the plan from the opening times alone, the volume line, the hourly cell builder held equal to `tradfi.build_cells`
on a planted market where the two must agree, the statistic held equal to `tradfi.stats`' gross numbers, the two-word bar, the cut,
and the whole step rehearsed on planted roots: a draft refused, the label-free check (no price, x or return in it), ONE read, a second
refused, fewer than twelve weekends NOT READ."""
import functools
import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ft2 import hlwk as o
from ft2 import tradfi as tf
from test_p8_tradfi import _planted, ts


def _bases():
    f5 = pd.read_csv(tf.TYPES)
    eq = sorted(s[:-4] for s in f5[(f5.contract_type == "TRADIFI_PERPETUAL") & (f5.underlying_type == "EQUITY")].symbol)
    assert len(eq) == 29 and {"SPY", "QQQ"} <= set(eq)
    return [b for b in eq if b not in ("SPY", "QQQ")] + ["SP500", "XYZ100"]


def _flat5(perp):
    """The first 5m bar of every hour does not move, so the hour's OPEN is that bar's close — where R109's 5m entry and the hourly
    entry are one price and the two builders must agree."""
    p = perp.sort_values(["symbol", "open_time"]).reset_index(drop=True).copy()
    prev = p.groupby("symbol").close.shift(1)
    m = (p.open_time.dt.minute == 0) & prev.notna()
    p.loc[m, "close"] = prev[m]
    return p


def _hourly(p5, prefix="xyz:"):
    p = p5.assign(hour=p5.open_time.dt.floor("h"))
    g = p.groupby(["symbol", "hour"], sort=True)
    h = pd.DataFrame({"open": g.close.first(), "close": g.close.last(), "volume": g.volume.sum(), "n": g.size()}).reset_index()
    h = h[h.n == 12]
    return pd.DataFrame({"symbol": prefix + h.symbol, "open_time": h.hour, "open": h.open, "close": h.close, "volume": h.volume, "usd": h.volume * h.close}).reset_index(drop=True)


@functools.lru_cache(maxsize=4)
def _market(comeback=0.5, seed=3, end="2026-09-10", weeks=13):
    """29 planted names on 5m bars (flattened as above) under the sealed bases, their plan, the calendar and the hourly bars."""
    perp, plan, cal, _, _ = _planted(comeback, seed=seed, n=29, weeks=weeks, start="2026-05-18", end=end)
    ren = dict(zip(sorted(perp.symbol.unique()), _bases()))
    perp, plan = _flat5(perp.assign(symbol=perp.symbol.map(ren))), plan.assign(symbol=plan.symbol.map(ren)).sort_values(["saturday", "symbol"]).reset_index(drop=True)
    return perp, plan, cal, _hourly(perp)


def _seal(root, bars, bases, edit=None):
    """A root in the sealing scripts' form: one raw `candleSnapshot` answer a name, `MD5SUMS`. → the manifest's md5."""
    root.mkdir(parents=True)
    sums = []
    for b in bases:
        d = bars[bars.symbol == f"xyz:{b}"]
        rows = [{"t": int(t.value // 10**6), "T": int(t.value // 10**6) + 3_599_999, "s": f"xyz:{b}", "i": "1h", "o": repr(float(op)), "c": repr(float(c)), "h": repr(float(max(op, c))),
                 "l": repr(float(min(op, c))), "v": repr(float(v)), "n": 7} for t, op, c, v in zip(d.open_time, d.open, d.close, d.volume)]
        if edit:
            rows = edit(b, rows)
        raw = json.dumps(rows).encode()
        (root / f"xyz_{b}_1h.json").write_bytes(raw)
        sums.append(f"{hashlib.md5(raw).hexdigest()}  xyz_{b}_1h.json")
    (root / "MD5SUMS").write_text("\n".join(sums) + "\n")
    return hashlib.md5((root / "MD5SUMS").read_bytes()).hexdigest()


def _roots(tmp_path, bars, edit=None, tag=""):
    b = _bases()
    r1, r2 = tmp_path / f"names{tag}", tmp_path / f"idx{tag}"
    return ((r1, _seal(r1, bars, b[:27], edit)), (r2, _seal(r2, bars, b[27:], edit)))


def _session(tmp_path, monkeypatch, **kw):
    """The session as the laptop finds it, planted: the two sealed roots, R109's and R126's saved cells, the registered heading."""
    perp, plan, cal, bars = _market(**kw)
    monkeypatch.chdir(tmp_path)
    roots = _roots(tmp_path, bars)
    c5 = tf.build_cells(plan.assign(symbol=plan.symbol.map(lambda s: f"{o.STAND_IN.get(s, s)}USDT")), perp.assign(symbol=perp.symbol.map(lambda s: f"{o.STAND_IN.get(s, s)}USDT")), cal)
    c5["side"] = tf.sides(c5.x.to_numpy(), c5.saturday.to_numpy())
    c5.to_parquet(tmp_path / "c109.parquet", index=False)
    c5.assign(symbol=c5.symbol.str[:-4] + "-USDT-SWAP").to_parquet(tmp_path / "c126.parquet", index=False)
    (tmp_path / "PLAN.md").write_text(f"{o.HEAD} 2026-12-31 on a word\n")
    monkeypatch.setattr(o, "ROOTS", roots)
    monkeypatch.setattr(o, "R109_CELLS", (tmp_path / "c109.parquet", None))
    monkeypatch.setattr(o, "R126_CELLS", (tmp_path / "c126.parquet", None))
    monkeypatch.setattr(o, "PLAN_MD", tmp_path / "PLAN.md")
    monkeypatch.setattr(o, "DRAWS", 200)
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    return perp, plan, cal, bars, c5


# ------------------------------------------------------------------------------------------------------------ the seals, the names
def test_the_seals_are_checked_before_a_file_is_parsed(tmp_path):
    _, _, _, bars = _market()
    roots = _roots(tmp_path, bars)
    files = o.sealed(roots)
    assert len(files) == 29 and [x["base"] for x in files[-2:]] == ["SP500", "XYZ100"] and all(x["path"].exists() for x in files)
    with pytest.raises(SystemExit, match="registered"):                                   # a manifest that is not the registered one
        o.sealed(((roots[0][0], "0" * 32), roots[1]))
    (roots[1][0] / "xyz_OTHER_1h.json").write_text("[]")
    with pytest.raises(SystemExit, match="differ by"):                                    # a bar file the manifest does not list
        o.sealed(roots)
    (roots[1][0] / "xyz_OTHER_1h.json").unlink()
    f = roots[0][0] / files[0]["file"]
    f.write_bytes(f.read_bytes() + b" ")
    with pytest.raises(SystemExit, match="not its manifest's line"):                      # a file changed after the seal
        o.sealed(roots)


def test_the_names_are_r109s_29_with_the_two_stand_ins(tmp_path):
    _, _, _, bars = _market()
    roots = _roots(tmp_path, bars)
    nm = o.names(o.sealed(roots))
    assert len(nm) == 29 and int(nm.stand_in.sum()) == 2 and (nm.symbol == "xyz:" + nm.base).all()
    s = nm.set_index("base")
    assert s.loc["SP500", "binance"] == "SPYUSDT" and s.loc["XYZ100", "binance"] == "QQQUSDT" and s.loc["XYZ100", "okx"] == "QQQ-USDT-SWAP"
    assert s.loc["NVDA", "binance"] == "NVDAUSDT" and s.loc["NVDA", "okx"] == "NVDA-USDT-SWAP" and not s.loc["NVDA", "stand_in"]
    assert set(nm.binance) == set(pd.read_csv(tf.TYPES).query("contract_type == 'TRADIFI_PERPETUAL' and underlying_type == 'EQUITY'").symbol)
    files = o.sealed(roots)
    with pytest.raises(SystemExit, match="not R109's 29"):                                # a name short
        o.names(files[1:])
    swapped = [dict(x, root=files[0]["root"]) if x["base"] == "SP500" else x for x in files]
    with pytest.raises(SystemExit, match="wrong root"):                                   # a stand-in is the second root's alone
        o.names(swapped)


# ------------------------------------------------------------------------------------------------------------ the clocks, the plan, the volume line
def test_the_plan_comes_from_the_opening_times_alone(tmp_path):
    _, _, _, bars = _market()
    late, none = ts("2026-07-01 13:00"), "AAPL"

    def edit(b, rows):
        if b == "NVDA":
            return [r for r in rows if r["t"] >= int(late.value // 10**6)]                # listed later
        if b == none:
            return []                                                                     # a name the venue served no bar for
        if b == "TSLA":
            return [r for r in rows if r["t"] != int(ts("2026-07-08 10:00").value // 10**6)] + [dict(rows[-1], t=o.END_MS, o="x", c="x")]   # an hour missing inside; a bar AT the cut whose price cannot be parsed
        return rows

    nm = o.names(o.sealed(_roots(tmp_path, bars, edit)))
    ck = o.clock_rows(nm).set_index("symbol")
    assert ck.loc["xyz:NVDA", "first"] == late and pd.isna(ck.loc[f"xyz:{none}", "first"]) and ck.loc[f"xyz:{none}", "bars"] == 0
    assert ck.loc["xyz:TSLA", "hours_missing_inside"] == 1 and ck.loc["xyz:TSLA", "at_or_after_the_cut"] == 1 and ck.at_or_after_the_cut.sum() == 1   # counted from `t` alone: the price was never parsed
    assert ck.loc["xyz:META", "hours_missing_inside"] == 0 and ck.off_the_hour.sum() == 0 and ck.repeated.sum() == 0
    plan = o.plan_of(nm, ck.reset_index())
    assert f"xyz:{none}" not in set(plan.symbol) and plan.symbol.nunique() == 28
    assert plan.saturday.min() == date(2026, 5, 23) and plan.saturday.max() == date(2026, 9, 12)          # a day after the first bar … the reopening + 12 h before the cut
    assert plan[plan.symbol == "xyz:NVDA"].saturday.min() == date(2026, 7, 4) and plan[plan.symbol == "xyz:NVDA"].close.min() == ts("2026-07-03 00:00")   # the holiday-joined closure begins Thursday 20:00 New York, 11 h after its first bar + a day
    n = o.plan_count(plan)
    assert n["names"] == 28 and n["weekends"] == 17 and n["rows"] == len(plan) == sum(n["rows_a_weekend"].values())


def test_the_volume_line_drops_before_the_feature():
    _, plan5, cal, bars = _market()
    plan = plan5.assign(symbol="xyz:" + plan5.symbol)
    w = plan[plan.saturday == plan.saturday.min()].iloc[0]
    t1, ta = w.reopen - tf.LEAD, w.reopen + tf.EXIT_A
    b = bars.copy()
    b.loc[(b.symbol == "xyz:NVDA") & (b.open_time == t1), "volume"] = 0.0                  # an entry hour without a trade
    b = b[~((b.symbol == "xyz:TSLA") & (b.open_time == ta))]                               # an exit hour the venue served no bar for
    kept, info = o.volume_line(plan, b)
    gone = plan.merge(kept[["symbol", "saturday"]], how="left", indicator=True).query("_merge == 'left_only'")
    assert sorted(gone.symbol) == ["xyz:NVDA", "xyz:TSLA"] and set(gone.saturday) == {plan.saturday.min()} and info["dropped"] == 2 and info["of_them_names_without_any_bar"] == 0
    c, vol = o.cells_of(plan, b)
    first = c[c.saturday == plan.saturday.min()]
    assert len(first) == 27 and first.n.eq(27).all() and not {"xyz:NVDA", "xyz:TSLA"} & set(first.symbol)      # out of the weekend's n, its means and its fifths
    full, _ = o.cells_of(plan, bars)
    assert len(full[full.saturday == plan.saturday.min()]) == 29 and not np.allclose(first.g.mean(), full[full.saturday == plan.saturday.min()].g.mean())


# ------------------------------------------------------------------------------------------------------------ the builder, the statistic
def test_the_hourly_builder_is_build_cells_where_the_two_must_agree():
    perp, plan, cal, bars = _market()
    c5 = tf.build_cells(plan, perp, cal)
    ch = o.build_cells_h(plan.assign(symbol="xyz:" + plan.symbol), bars, cal)
    assert len(c5) == len(ch) == 29 * plan.saturday.nunique()
    j = c5.assign(symbol="xyz:" + c5.symbol).merge(ch, on=["symbol", "saturday"], suffixes=("_5", "_h"))
    assert len(j) == len(c5)
    for col in ("beta", "p0", "p1", "pe", "pa", "m", "g", "x", "rA", "hA"):
        assert np.allclose(j[f"{col}_5"], j[f"{col}_h"], rtol=0, atol=1e-9), col
    assert (j.t1_5 == j.t1_h).all() and (j.ta_5 == j.ta_h).all() and (j.n_5 == j.n_h).all()
    assert not np.allclose(ch.hA, ch.hC)                                                   # the closes of the same two bars are another book: an hour later at each end
    one = ch[(ch.symbol == "xyz:NVDA") & (ch.saturday == ch.saturday.min())].iloc[0]
    b = bars[bars.symbol == "xyz:NVDA"].set_index("open_time")
    assert one.p0 == b.close[one.t0 - o.H] and one.p1 == b.close[one.t1 - o.H] and one.pe == b.open[one.t1] and one.pa == b.open[one.ta]
    assert one.pe_c == b.close[one.t1] and one.pa_c == b.close[one.ta] and one.usd_e == b.usd[one.t1] and one.usd_a == b.usd[one.ta]
    # nothing at or after T1 enters the feature or the beta
    b2 = bars.copy()
    for w in plan.drop_duplicates("saturday").itertuples():
        b2.loc[(b2.open_time >= w.reopen - tf.LEAD) & (b2.open_time < w.reopen + pd.Timedelta(hours=20)), ["open", "close"]] *= 1.37
    c2 = o.build_cells_h(plan.assign(symbol="xyz:" + plan.symbol), b2, cal)
    f = ch.saturday.min()
    assert np.allclose(ch[ch.saturday == f].x, c2[c2.saturday == f].x) and np.allclose(ch[ch.saturday == f].beta, c2[c2.saturday == f].beta)
    # a row without one of the four bars does not enter, and is counted at its line
    b3 = bars[~((bars.symbol == "xyz:NVDA") & (bars.open_time == one.t0 - o.H))]
    e, why = o.entering(plan.assign(symbol="xyz:" + plan.symbol), b3, cal)
    assert why["no_bar_closing_at_T0"] == 1 and len(e) == len(ch) - 1 and why["no_beta"] == 0
    raw = o.build_cells_h(plan.assign(symbol="xyz:" + plan.symbol), bars, cal, raw=True)
    assert raw.beta.eq(0).all() and np.allclose(raw.x, raw.m) and np.allclose(raw.hA, raw.rA)


def test_the_statistic_is_tradfi_stats_gross_and_the_bar_has_two_words(capsys):
    _, plan, cal, bars = _market()
    c, _ = o.cells_of(plan.assign(symbol="xyz:" + plan.symbol), bars)
    order = sorted(c.saturday.unique())
    s = o.stats133(c, order, draws=200, seed=tf.SEED)
    out = capsys.readouterr().out
    assert out.index("the MDE") >= 0 and "G " not in out                                   # the MDE is printed; G is the caller's line, after it
    t = tf.stats(c.assign(legsA=0.0, fundA=0.0), "A", order, draws=200)
    assert abs(s["G"] - t["M_gross"]) < 1e-9 and abs(s["p"] - t["p_gross"]) < 1e-12 and abs(s["u"] - t["u_gross"]) < 1e-9
    assert abs(s["se_w"] - t["se_w"]) < 1e-9 and abs(s["mde"] - t["mde"]) < 1e-9 and s["positions"] == t["positions"] == 2 * (29 // 5) * len(order)
    assert abs(s["half1"] - t["half1_gross"]) < 1e-9 and abs(s["half2"] - t["half2_gross"]) < 1e-9
    assert s["G"] > 50 and s["verdict"] == o.WORD_IN and s["weekends_positive"] >= len(order) - 1
    _, plan0, cal0, bars0 = _market(comeback=0.0, seed=4)
    c0, _ = o.cells_of(plan0.assign(symbol="xyz:" + plan0.symbol), bars0)
    s0 = o.stats133(c0, sorted(c0.saturday.unique()), draws=200, quiet=True)
    assert s0["verdict"] == o.WORD_NO and abs(s0["u"]) < 3 and s0["seed"] == 133 and s0["mde"] > 0
    ok = {"G": 10.0, "t_w": 2.0, "p": 0.05}
    assert o.verdict133(ok) == "IN HYPERLIQUID'S PRICES"
    for k, v in (("G", -1.0), ("t_w", 1.99), ("p", 0.051), ("t_w", float("nan"))):
        assert o.verdict133({**ok, k: v}) == "NOT DETECTABLE"                               # two words, no third
    assert (o.T133, o.P133, o.MIN_WEEKENDS, o.DRAWS, o.SEED) == (2.0, 0.05, 12, 2000, 133)


# ------------------------------------------------------------------------------------------------------------ the step, rehearsed
def _keys(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from _keys(v)


def test_rehearsal_check_then_one_read(tmp_path, monkeypatch, capsys):
    perp, plan, cal, bars, c5 = _session(tmp_path, monkeypatch)
    monkeypatch.delenv("FT2_COMMIT")
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        o.check()
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    (tmp_path / "PLAN.md").write_text(f"### {o.REG} — DRAFT (written …)\n")
    for step in (o.check, o.read):
        with pytest.raises(SystemExit, match="a draft is not"):                            # a draft is not opened
            step()
    (tmp_path / "PLAN.md").write_text(f"{o.HEAD} 2026-12-31 on a word\n")
    with pytest.raises(SystemExit, match="missing or did not pass"):                       # the check comes BEFORE the read
        o.read()
    capsys.readouterr()
    o.check()
    out = capsys.readouterr().out
    rep = json.loads((o.OUT / "check.json").read_text())
    assert rep["pass"] and rep["validity_2_bars_at_or_after_2026-09-15"] == 0 and rep["validity_1_seals"]["files"] == 29
    assert rep["names"]["with_bars"] == 29 and rep["names"]["first_bar_on_or_before_2026-05-31"] == 29 and rep["plan"]["weekends"] == 17
    ent = rep["entering"]
    assert ent["weekends_with_ten_cells"] == rep["validity_5_weekends_with_ten_cells"] == 14 and ent["cells"] == 14 * 29     # 06-06 … 09-05: the first two weekends have no beta, the last has no bar
    assert ent["positions"] == 14 * 10 and rep["rows_that_do_not_enter_after_the_volume_line"]["no_beta"] == 2 * 29 and rep["volume_line"]["dropped"] == 29
    assert rep["dollars_of_the_entry_hour_a_cell"]["names"]["n"] == 14 * 27 and rep["dollars_of_the_entry_hour_a_cell"]["stand_ins"]["n"] == 14 * 2
    bad = {"G", "x", "m", "g", "beta", "hA", "hC", "rA", "p0", "p1", "pe", "pa", "t_w", "p", "u", "mde", "side"}
    assert not bad & set(_keys(rep)) and not any("gross" in k or "bps" in k for k in _keys(rep))      # counts, clocks and dollars only
    assert "bps" not in out and "MDE" not in out and "no price, x or return read): PASS" in out
    assert not (o.OUT / "read.json").exists() and not (o.OUT / "cells.parquet").exists()
    o.read()
    out = capsys.readouterr().out
    rec = json.loads((o.OUT / "read.json").read_text())
    assert out.index("the MDE") < out.index("the book — **") < out.index("described (no gate)")            # the MDE before G
    assert rec["verdict"] == o.WORD_IN and rec["book"]["positions"] == 140 and rec["book"]["weekends"] == 14 and rec["book"]["draws"] == 200 and rec["pricing"].startswith("NONE")
    assert rec["plan"] == rep["plan"] and rec["check"]["commit"] == "abc1234" and (o.OUT / "cells.parquet").exists()
    d = rec["described"]
    assert len(d) == 12 and not [k for k, v in d.items() if isinstance(v, str)], [v for v in d.values() if isinstance(v, str)]
    b = d["beside_this_exchange (R109's saved cells; a gap between venues is a row, not a trade)"]
    assert b["cells_in_both_frames"] == 13 * 29 and b["hyperliquid_positions_in_both"] == b["of_them_the_same_name_and_side"] == 130 and b["of_them_the_opposite_side"] == 0   # one market under two names: one bet
    assert b["rank_corr_x_pooled"] > 0.999 and abs(b["common_positions_gross_on_hyperliquid"] - b["common_positions_gross_on_this_exchange"]) < 0.05
    gap = [v for k, v in b.items() if k.startswith("hyperliquids_price_less")]
    assert len(gap) == 4 and all(abs(x) < 1e-6 for v in gap for x in v)
    assert d["beside_okx (R126's saved cells)"]["of_them_the_same_name_and_side"] == 130
    wk = d["gross_by_weekend_beside_this_exchanges_and_okxs"]
    assert len(wk) == 14 and wk["2026-06-06"]["this_exchange"] is None and wk["2026-06-13"]["hyperliquid"] == wk["2026-06-13"]["this_exchange"] == wk["2026-06-13"]["okx"]
    assert d["the_book_without_the_two_index_stand_ins (rebuilt: they are in no beta's others and no mean)"]["cells"] == 14 * 27
    assert d["the_plain_group_mean_own_part (no beta; the 2026-06-06 weekend in it)"]["weekends"] == 16      # no beta asked: the two early weekends are in it
    assert d["dollars (the only cost-side fact these files hold)"]["entry_hour_a_position"]["n"] == 140
    assert d["holiday_joined_weekends"]["weekends"] + d["plain_weekends"]["weekends"] == 14 and d["first_half_of_the_weekends_by_date"]["positions"] + d["second_half"]["positions"] == 140
    for step in (o.read, o.check):
        with pytest.raises(SystemExit, match="read once"):                                 # a second read is refused; so is anything after it
            step()


def test_a_bar_at_the_cut_voids_before_a_price_is_parsed(tmp_path, monkeypatch, capsys):
    perp, plan, cal, bars, _ = _session(tmp_path, monkeypatch)
    o.check()
    good = json.loads((o.OUT / "check.json").read_text())
    assert good["pass"]

    def edit(b, rows):
        return rows + [dict(rows[-1], t=o.END_MS, T=o.END_MS + 3_599_999, o="not a price", c="not a price")] if b == "NVDA" else rows

    monkeypatch.setattr(o, "ROOTS", _roots(tmp_path, bars, edit, tag="_cut"))
    with pytest.raises(SystemExit, match=r"VOID \(validity \(2\)\): 1 bars at or after the cut — no price was parsed"):
        o.read()                                                                           # the unparseable price was never reached
    assert not (o.OUT / "read.json").exists() and not (o.OUT / "cells.parquet").exists()   # a void writes no file and spends nothing
    capsys.readouterr()
    with pytest.raises(ValueError):                                                        # the check does parse — and says NOT PASSED before it gets there
        o.check()
    assert "at or after 2026-09-15 00:00 UTC: 1" in capsys.readouterr().out
    nm = o.names(o.sealed()).query("base != 'NVDA'")
    _, left = o.load_bars(nm)
    assert left == {"at_or_after_the_cut": 0, "not_1h": 0, "price_not_positive": 0}


def test_a_changed_plan_voids_and_fewer_than_twelve_weekends_is_not_read(tmp_path, monkeypatch, capsys):
    perp, plan, cal, bars, _ = _session(tmp_path, monkeypatch, end="2026-08-01", weeks=6)
    o.check()
    rep = json.loads((o.OUT / "check.json").read_text())
    assert not rep["pass"] and rep["validity_5_weekends_with_ten_cells"] == 8               # 06-06 … 07-25
    assert "NOT PASSED" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="missing or did not pass"):
        o.read()
    (o.OUT / "check.json").write_text(json.dumps({**rep, "pass": True, "plan": {**rep["plan"], "rows": rep["plan"]["rows"] + 1}}))
    with pytest.raises(SystemExit, match="VOID: the plan is"):                             # the read's plan must be the check's
        o.read()
    assert not (o.OUT / "read.json").exists()
    (o.OUT / "check.json").write_text(json.dumps({**rep, "pass": True}))                   # were the check passed by hand, validity (5) still stands in the read
    o.read()
    rec = json.loads((o.OUT / "read.json").read_text())
    assert rec["verdict"] == "NOT READ" and "book" not in rec and "described" not in rec and not (o.OUT / "cells.parquet").exists()
    assert "no return was read" in capsys.readouterr().out
