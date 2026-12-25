"""R126 (ft2/okxwk.py, `probe | fetch | check | read`): R109's book (A) on OKX's own bars, priced by walking OKX's recorded order book —
the frozen names and the plan's count, the bars' fetch and its cut, a planted book file rebuilt to the cent, a leg's cost / no cost row /
no market, the hedge, the statistic held equal to `tradfi.stats` where they overlap, a position without a market counted and out of M,
the bar's four words, the funding holes, the rule page's stop, a draft refused, and the whole step rehearsed on a planted market: the
label-free check (no return in it), ONE read, a second refused, fewer than 14 weekends NOT READ, validity (1) on R109's planted sample."""
import gzip
import hashlib
import io
import json
import tarfile
import zipfile
from datetime import date

import numpy as np
import pandas as pd
import pytest

from ft2 import okxwk as o
from ft2 import tradfi as tf
from test_p8_tradfi import _planted, _r109_world, ts

WIDE = dict(start="2026-04-20", end="2026-09-10", weeks=17)


def _env(body) -> bytes:
    return json.dumps({"code": "0", "msg": "", "data": body}).encode()


def _state(cost=3.0, half=1.0, short=()):
    s = {"mid": 100.0, "half": half, "bid_usd": 40_000.0, "ask_usd": 40_000.0}
    for n in o.SIZES:
        for side in ("buy", "sell"):
            s[f"{side}_{n}"] = None if (side, n) in short else cost * n / 10_000
    return s


def _scans(plan, cost=3.0, states=None):
    """Every planned name-day with ten states a bar; `states`: {(symbol, saturday, bar): [state | None, …]} replaces a bar's list."""
    states = states or {}
    out = []
    for (s, d), g in o.bar_days(plan).groupby(["symbol", "day"]):
        out.append({"symbol": s, "day": str(d), "missing": False, "broken": False, "lines": 1000, "past_end": 0, "snapshots": 96, "one_sided": 0, "crossed_snapshots": 0,
                    "bars": {str(o._ms(r.t)): states.get((s, r.saturday, r.bar), [_state(cost) for _ in range(o.STATES)]) for r in g.itertuples()}})
    return out


def _funding(perp):
    idx = pd.date_range(perp.open_time.min().floor("8h"), perp.open_time.max().ceil("8h"), freq="8h")
    return pd.DataFrame({"symbol": np.repeat(sorted(perp.symbol.unique()), len(idx)), "ts": np.tile(idx, perp.symbol.nunique()), "rate": 0.0001})


def _world(comeback=0.5, **kw):
    perp, plan, cal, beta, jumps = _planted(comeback, **{**WIDE, **kw})
    plan = plan.sort_values(["saturday", "symbol"]).reset_index(drop=True)
    return perp, plan, _funding(perp)


# ------------------------------------------------------------------------------------------------------------ the names, the plan
def test_the_registered_names_and_the_plan(tmp_path):
    nm = o.names()
    assert len(nm) == 29 and set(nm.utype) == {"EQUITY"} and (nm.symbol == nm.base + "-USDT-SWAP").all()
    assert set(nm.binance) == set(pd.read_csv(tf.TYPES).query("contract_type == 'TRADIFI_PERPETUAL' and underlying_type == 'EQUITY'").symbol)
    plan = o.plan_of(nm)
    assert {"names": plan.symbol.nunique(), "cells": len(plan), "weekends": plan.saturday.nunique()} == o.PLAN126 == {"names": 29, "cells": 471, "weekends": 18}
    assert o.PLAN_RULE == {"names": 29, "cells": 475, "weekends": 18}                      # R126's own rule, before the amendment
    assert plan.close.min() >= ts("2026-05-16") and (plan.reopen + pd.Timedelta(hours=12)).max() <= o.END
    muu = plan[plan.symbol == "MUU-USDT-SWAP"].saturday
    assert date(2026, 7, 4) not in set(muu) and muu.min() == date(2026, 7, 11)        # listed 14.5 h before the holiday-joined closure began: the erratum's cell
    assert plan.groupby("saturday").size().tolist() == [19, 22, 23, 23, 24, 24, 25, 25, 26, 28] + [29] * 8
    # the amendment: SPCX is no cell of a closure that begins before its preMktSwTime (2026-06-12 16:30 UTC) — four rows, and only they
    rule = tf.cells_plan(nm, end=o.END)
    rule = rule[rule["mode"] == "orderbook"]
    gone = rule.merge(plan[["symbol", "saturday"]], how="left", indicator=True).query("_merge == 'left_only'")
    assert set(gone.symbol) == {"SPCX-USDT-SWAP"} and sorted(gone.saturday) == [date(2026, 5, 16), date(2026, 5, 23), date(2026, 5, 30), date(2026, 6, 6)]
    assert o.PREMKT == {"SPCX-USDT-SWAP": ts("2026-06-12 16:30")} and gone.close.max() < ts("2026-06-12 16:30")
    spcx = plan[plan.symbol == "SPCX-USDT-SWAP"]
    assert spcx.saturday.min() == date(2026, 6, 13) and spcx.close.min() == ts("2026-06-13") and len(spcx) == 14
    edge = pd.DataFrame({"symbol": ["SPCX-USDT-SWAP", "SPCX-USDT-SWAP", "NVDA-USDT-SWAP"], "close": [ts("2026-06-12 16:29"), ts("2026-06-12 16:30"), ts("2026-05-16")]})
    assert o.not_premarket(edge).close.tolist() == [ts("2026-06-12 16:30"), ts("2026-05-16")]           # a closure AT the minute is a cell; another name is untouched
    with pytest.raises(SystemExit, match="the plan is"):
        o.plan_of(nm.iloc[:20])
    bad = tmp_path / "names.csv"
    bad.write_text(o.NAMES.read_text().replace("NVDA-USDT-SWAP,NVDA,NVDAUSDT", "NVDA-USDT-SWAP,NVDA,AMZNUSDT"))
    with pytest.raises(SystemExit, match="not R109's 29"):
        o.names(bad)
    bd = o.bar_days(plan)
    assert len(bd) == 942 and bd.day.max() == date(2026, 9, 14) and set(bd.t.dt.minute) == {0}
    assert len(o.early_plan(nm)) > 0 and o.early_plan(nm).close.max() < ts("2026-05-16") and "SPCX-USDT-SWAP" not in set(o.early_plan(nm).symbol)


# ------------------------------------------------------------------------------------------------------------ the bars and the cut
def test_bars_fetch_pages_back_from_the_cut_and_never_past_it(tmp_path):
    start, end = ts("2026-09-14 12:00"), o.END
    grid = pd.date_range(ts("2026-09-14 00:00"), ts("2026-09-15 06:00"), freq="5min", inclusive="left")
    asked = []

    def get(url, *_a):
        after = int(url.split("after=")[1].split("&")[0])
        asked.append(after)
        rows = [[str(o._ms(t)), "1", "2", "0.5", "1.5", "10", "10", "15", "0" if t == grid[200] else "1"] for t in grid[::-1] if o._ms(t) < after][:100]
        return _env(rows)

    rep = o.fetch_bars("AAA-USDT-SWAP", start, root=tmp_path, get=get, pause=0)
    assert max(asked) == o._ms(end) and rep["ok"] == 1 and rep["rows"] == 144               # 12:00 … 23:55: nothing before the start, nothing from the cut
    assert o.fetch_bars("AAA-USDT-SWAP", start, root=tmp_path, get=get, pause=0) == {"skip": 1}
    p = o.load_bars(["AAA-USDT-SWAP", "NONE"], root=tmp_path)
    assert len(p) == 143 and p.open_time.max() == ts("2026-09-14 23:55") and p.open_time.min() == start and grid[200] not in set(p.open_time)   # the unconfirmed bar is out
    assert list(p.columns) == ["symbol", "open_time", "high", "low", "close", "volume", "quote_volume"] and p.volume.iloc[0] == 10 and p.quote_volume.iloc[0] == 15
    with pytest.raises(AssertionError, match="at or after the time asked"):                 # an answer that ignores the cut is not kept
        o.fetch_bars("BBB-USDT-SWAP", start, root=tmp_path, get=lambda url, *_a: _env([[str(o._ms(end)), "1", "1", "1", "1", "1", "1", "1", "1"]]), pause=0)
    with pytest.raises(AssertionError, match="never listed"):
        o.listing(4, "AAA-USDT", date(2026, 9, 14), date(2026, 9, 15), get=lambda *_a: _env([]))
    with pytest.raises(RuntimeError, match="code 51000"):                                   # an error envelope is an error, never an empty answer
        o._api("/x", get=lambda *_a: json.dumps({"code": "51000", "msg": "bad", "data": []}).encode())


# ------------------------------------------------------------------------------------------------------------ the book's states
def _tar(path, lines):
    body = "".join(json.dumps({"instId": "T-USDT-SWAP", "action": a, "ts": str(t), "asks": asks, "bids": bids}, separators=(",", ":")) + "\n" for a, t, asks, bids in lines).encode()
    with tarfile.open(path, "w:gz") as tar:
        ti = tarfile.TarInfo("T.data")
        ti.size = len(body)
        tar.addfile(ti, io.BytesIO(body))
    return path


def test_a_planted_file_is_rebuilt_to_the_cent(tmp_path):
    assert o.selftest_states(tmp_path)["pass"]
    t = ts("2026-06-07 22:00")
    T = o._ms(t)
    deep = [[f"{100.1 + 0.1 * i:.2f}", "100", "1"] for i in range(30)], [[f"{99.9 - 0.1 * i:.2f}", "100", "1"] for i in range(30)]
    thin_asks = [["100.10", "1", "1"]]
    lines = [("snapshot", T - 900_000 + 1, *deep), ("update", T + 45_000, [["100.10", "1", "1"]] + [[p, "0", "0"] for p, *_ in deep[0][1:]], []),      # from 45 s on the asks hold 1 share: a buy runs out
             ("snapshot", T + 3_600_000, thin_asks, deep[1]), ("update", o._ms(o.END) + 5, [], [])]
    f = _tar(tmp_path / "x.tar.gz", lines)
    r = o.scan_file(f, [t])
    st = r["bars"][str(T)]
    assert len(st) == 10 and all(x is not None for x in st) and st[0]["buy_10000"] is not None and st[1]["buy_10000"] is not None
    assert all(x["buy_10000"] is None and x["sell_10000"] is not None for x in st[2:])       # the walk runs out on one side only
    assert abs(st[0]["half"] - 10.0) < 1e-9 and r["snapshots"] == 2 and r["one_sided"] == 1 and r["past_end"] == 1 and not r["broken"]
    assert o.scan_file(f, [t], day_scan=False)["bars"][str(T)] == st                        # the early stop reads the same states
    raw = f.read_bytes()
    (tmp_path / "cut.tar.gz").write_bytes(raw[: len(raw) // 2])
    b = o.scan_file(tmp_path / "cut.tar.gz", [t])
    assert b["broken"] and len(b["bars"][str(T)]) < 10                                      # a truncated file is broken, its states are not made up
    with pytest.raises(AssertionError, match="overlap"):
        o.scan_file(f, [t, t + pd.Timedelta(minutes=5)])


def test_a_legs_cost_no_cost_row_and_no_market():
    perp, plan, fund = _world()
    c, _ = o.cells_of(plan, perp)
    sat = sorted(c.saturday.unique())[0]
    a, b, d = sorted(c[c.saturday == sat].symbol)[:3]
    few = [_state(3.0)] * 4 + [None] * 6
    ran_out = [_state(3.0, short={("buy", 10_000)})] * 6 + [_state(9.0)] * 4                # the buy side runs out at 6 of 10 states
    mixed = [_state(2.0)] * 3 + [_state(8.0)] * 4 + [_state(4.0, short={("sell", 10_000)})] * 3
    legs = o.leg_table(plan, _scans(plan, states={(a, sat, "e"): few, (b, sat, "e"): ran_out, (d, sat, "a"): mixed}))
    assert len(legs) == 2 * len(plan) and set(legs.n_states) == {4, 10}
    k = o.attach_costs(o.with_funding(c, fund), legs).set_index(["symbol", "saturday"])
    assert k.loc[(a, sat), "norow"] and np.isnan(k.loc[(a, sat), "costL_10000"]) and not k.loc[(a, sat), "nmL_10000"]          # fewer than five states: no cost row, not "no market"
    assert not k.loc[(b, sat), "norow"] and k.loc[(b, sat), "nmL_10000"] and not k.loc[(b, sat), "nmS_10000"]                  # a long cannot buy; a short still sells and buys back
    assert np.isnan(k.loc[(b, sat), "costL_10000"]) and abs(k.loc[(b, sat), "costS_10000"] - (3.0 + 3.0)) < 1e-9              # the short sells at the entry: the median of six 3s and four 9s is 3
    assert abs(k.loc[(d, sat), "costL_10000"] - (3.0 + 8.0)) < 1e-9                                                          # the long sells at the exit: the median of the 7 states where the walk completes
    assert abs(k.loc[(d, sat), "costS_10000"] - (3.0 + 4.0)) < 1e-9 and abs(k.loc[(d, sat), "costL_25000"] - (7.5 + 10.0)) < 1e-9   # at 25,000 all ten states complete: 5, 5, 5, 20 ×4, 10 ×3
    w = c[c.saturday == sat].reset_index(drop=True)
    i = int(np.flatnonzero(w.symbol == d)[0])
    assert abs(k.loc[(d, sat), "hedge"] - 2 * abs(w.beta[i]) * 1.0) < 1e-9                  # every other cell quotes a half-spread of 1 bps
    assert (k.n_e[k.index != (a, sat)] == 10).all() and (k.fundA.abs() > 0).any()


def test_the_cost_is_the_median_of_the_states_that_complete():
    v = [_state(3.0, short={("buy", 10_000)})] * 6 + [_state(9.0)] * 4
    plan = pd.DataFrame({"symbol": ["A"], "saturday": [date(2026, 6, 6)], "reopen": [ts("2026-06-08 00:00")], "close": [ts("2026-06-06 00:00")], "holiday": [False]})
    legs = o.leg_table(plan, _scans(plan, states={("A", date(2026, 6, 6), "e"): v})).set_index("bar")
    assert legs.loc["e", "buy_10000"] == 9.0 and legs.loc["e", "buy_10000_short"] == 6 and legs.loc["e", "sell_10000"] == 3.0 and legs.loc["a", "n_states"] == 10


# ------------------------------------------------------------------------------------------------------------ the statistic and the bar
def _priced(perp, plan, fund, scans):
    c, _ = o.priced(plan, perp, fund, o.leg_table(plan, scans))
    return c


def test_stats126_is_tradfi_stats_where_the_sides_cost_the_same():
    perp, plan, fund = _world()
    c = _priced(perp, plan, fund, _scans(plan, cost=3.0))
    order = sorted(plan.saturday.unique())
    mine = o.stats126(c, order, draws=60, quiet=True)
    ref = tf.stats(c.assign(legsA=c.costL_10000 + c.hedge - tf.HEDGE_BPS), "A", order, draws=60)
    for k in ("mde", "M_gross", "M_fee", "M_net", "weekend_mean_net", "se_w", "t_w", "u_net", "p_net", "u_gross", "p_gross", "half1_gross", "half2_gross", "null_sd_gross", "null_mean_net"):
        assert abs(mine[k] - ref[k]) < 1e-9, k
    assert mine["positions"] == ref["positions"] == mine["positions_with_a_market"] and mine["no_market"] == 0 and mine["weekends"] == ref["weekends"]
    assert mine["verdict"] == "PAYS ON OKX" and mine["M_net"] < mine["M_fee"] < mine["M_gross"]   # the planted fade gives back half a 2 % jump


def test_a_position_without_a_market_is_counted_and_out_of_m():
    perp, plan, fund = _world()
    c0 = _priced(perp, plan, fund, _scans(plan))
    pos = c0[c0.side != 0]
    r = pos.iloc[0]
    side = "buy" if r.side > 0 else "sell"                                                   # the side this position crosses at the entry
    gone = [_state(3.0, short={(side, 10_000)})] * 10
    c = _priced(perp, plan, fund, _scans(plan, states={(r.symbol, r.saturday, "e"): gone}))
    assert (c.side.to_numpy() == c0.side.to_numpy()).all()                                   # the book's costs are not in the feature
    k0, k = o.book126(c0, c0.side.to_numpy()), o.book126(c, c.side.to_numpy())
    assert len(k["net"]) == len(k0["net"]) - 1 and len(k["gross_all"]) == len(k0["gross_all"]) and (~k["ok"]).sum() == 1
    i = int(np.flatnonzero((pos.symbol == r.symbol).to_numpy() & (pos.saturday == r.saturday).to_numpy())[0])
    assert abs(k["net"].sum() - (k0["net"].sum() - k0["net"][i])) < 1e-6
    s = o.stats126(c, sorted(plan.saturday.unique()), draws=30, quiet=True)
    assert s["no_market"] == 1 and s["positions_with_a_market"] == s["positions"] - 1 and abs(s["M_net"] - k["net"].mean()) < 1e-12
    other = "sell" if side == "buy" else "buy"                                               # the other side running out costs this position nothing
    c2 = _priced(perp, plan, fund, _scans(plan, states={(r.symbol, r.saturday, "e"): [_state(3.0, short={(other, 10_000)})] * 10}))
    assert (~o.book126(c2, c2.side.to_numpy())["ok"]).sum() == 0
    dear = _priced(perp, plan, fund, _scans(plan, states={(r.symbol, r.saturday, "e"): [{**_state(3.0), f"{side}_10000": 500.0}] * 10}))
    assert abs(o.book126(dear, dear.side.to_numpy())["net"][i] - (k0["net"][i] - 497.0)) < 1e-6   # M pays the side it crosses
    assert o._row(c)["no_market"] == 1 and o._row(c, 25_000)["positions"] == s["positions"]


def test_the_bars_four_words():
    base = {"no_market_share": 0.0, "M_net": 5.0, "t_w": 2.4, "p_net": 0.01, "t_w_gross": 3.0, "p_gross": 0.001}
    assert o.verdict126(base) == "PAYS ON OKX"
    assert o.verdict126({**base, "no_market_share": 0.11}) == "NOT TRADEABLE AS PRICED"      # whatever M says
    assert o.verdict126({**base, "no_market_share": 0.10}) == "PAYS ON OKX"                   # a tenth is not more than a tenth
    assert o.verdict126({**base, "M_net": -1.0, "t_w": -0.3, "p_net": 0.6}) == "UNDER THE COST"
    assert o.verdict126({**base, "t_w": 1.99}) == "NOT DETECTABLE" and o.verdict126({**base, "p_net": 0.06}) == "NOT DETECTABLE"
    assert o.verdict126({**base, "M_net": -1.0, "t_w_gross": 1.9}) == "NOT DETECTABLE"
    assert (o.T126, o.P126, o.NO_MARKET_MAX, o.MIN_WEEKENDS, o.MIN_STATES, o.STATES, o.STEP_S) == (2.0, 0.05, 0.10, 14, 5, 10, 30) and tf.FEE_BPS == 5.0


# ------------------------------------------------------------------------------------------------------------ funding
def _zip(rows):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("f.csv", "instrument_name,funding_rate,funding_time\n" + "".join(f"{s},{r},{o._ms(t)}\n" for s, r, t in rows))
    return b.getvalue()


def test_funding_holes_and_the_daily_files_guard(tmp_path):
    perp, plan, fund = _world()
    c, _ = o.cells_of(plan, perp)
    assert not o.fund_holes(c, fund).any()
    r = c.iloc[5]
    inside = fund[(fund.symbol == r.symbol) & (fund.ts > r.t1 + o.BAR) & (fund.ts <= r.ta + o.BAR)]
    assert len(inside) == 1
    h = o.fund_holes(c, fund.drop(inside.index))
    assert h[5] and h.sum() == 1                                                            # the settlement inside the hold is missing: a hole, never zero
    assert o.fund_holes(c, fund[fund.ts < c.t1.max()])[c.saturday == c.saturday.max()].all()  # no stamp at or after the exit
    assert o.fund_holes(c, fund[fund.symbol != r.symbol])[(c.symbol == r.symbol).to_numpy()].all()
    f = o.with_funding(c, fund)
    assert np.allclose(f.fundA, 1.0) and "legsA" not in f.columns                           # one settlement of 1 bps inside every hold
    nm = pd.DataFrame({"symbol": ["A-USDT-SWAP"], "onboard": [ts("2026-07-20 03:00")]})
    asked = []

    def get(url, *_a):
        asked.append(url.rsplit("/", 1)[1])
        if "monthly" in url:
            m = url.rsplit("-", 2)[1] + "-" + url.rsplit("-", 1)[1][:2]
            return _zip([("A-USDT-SWAP", 0.0001, pd.Timestamp(m + "-10", tz="UTC"))])
        d = pd.Timestamp(url.rsplit("fundingrates-", 1)[1][:10], tz="UTC")
        return _zip([("A-USDT-SWAP", 0.0002, d + pd.Timedelta(hours=k)) for k in (-8, 0, 8)] + [("B-USDT-SWAP", 0.5, d)])

    tot = o.fetch_funding(nm, root=tmp_path, get=get)
    assert tot["ok"] == 2 + 14 and not tot["err"] and not tot["held_back"] and "A-USDT-SWAP-fundingrates-2026-06.zip" not in asked   # July and August; nothing before the listing month
    assert "allswap-fundingrates-2026-09-14.zip" in asked and not any("2026-09-15" in a or "2026-09.zip" in a for a in asked)
    fr, past = o.load_funding(["A-USDT-SWAP"], root=tmp_path)
    assert past == 0 and fr.ts.max() == ts("2026-09-14 08:00") and set(fr.symbol) == {"A-USDT-SWAP"} and fr.ts.is_unique

    def late(url, *_a):                                                                     # files whose stamps run a day past their date: the last days are held back
        if "monthly" in url:
            return get(url)
        d = pd.Timestamp(url.rsplit("fundingrates-", 1)[1][:10], tz="UTC")
        return _zip([("A-USDT-SWAP", 0.0002, d + pd.Timedelta(hours=40))])

    tot = o.fetch_funding(nm, root=tmp_path / "late", get=late)
    assert tot["held_back"] == ["2026-09-14"] and o.load_funding(["A-USDT-SWAP"], root=tmp_path / "late")[1] == 0

    def gap(url, *_a):                                                                      # OKX keeps no monthly file of the name for July: the month's daily files fill it
        if "monthly/202607" in url:
            raise o.urllib.error.HTTPError(url, 404, "Not Found", None, None)
        return get(url)

    tot = o.fetch_funding(nm, root=tmp_path / "gap", get=gap)
    assert tot["none"] == ["A-USDT-SWAP-fundingrates-2026-07.zip"] and tot["none_filled_by_daily_files"] == 31 and not tot["err"]
    fr, past = o.load_funding(["A-USDT-SWAP"], root=tmp_path / "gap")
    july = fr[(fr.ts >= ts("2026-07-01")) & (fr.ts < ts("2026-07-31 08:01"))]
    assert past == 0 and len(july) == 3 * 31 - 1 and july.ts.diff().dropna().eq(pd.Timedelta(hours=8)).all()   # 07-01 00:00 … 07-31 08:00: the grid has no hole


# ------------------------------------------------------------------------------------------------------------ the rule page, the guards
PAGE = "<html><script>x</script><div>menu {m}</div><div>Article</div><h1>Stock perpetuals</h1><p>Updated on {u}</p><p>The index relies on the book.</p><div>©2017 - 2026 OKX.COM</div><div>foot {m}</div></html>"


def test_the_rule_page_stops_the_step_on_a_changed_article(tmp_path, monkeypatch):
    saved = tmp_path / "saved.html"
    saved.write_bytes(PAGE.format(m="a", u="Aug 31, 2026").encode())
    monkeypatch.setattr(o, "RULES_SAVED", saved)
    monkeypatch.setattr(o, "RULES_HTML_MD5", hashlib.md5(saved.read_bytes()).hexdigest())
    monkeypatch.setattr(o, "RULES_TXT_MD5", hashlib.md5(o.page_text(saved.read_bytes()).encode()).hexdigest())
    monkeypatch.delenv("FT2_R126_RULES", raising=False)
    assert o.article(o.page_text(saved.read_bytes())) == ["Stock perpetuals", "Updated on Aug 31, 2026", "The index relies on the book."]
    same = o.rules_check(get=lambda *_a: PAGE.format(m="b", u="Aug 31, 2026").encode(), root=tmp_path)
    assert same["article_equal"] and not same["whole_text_equal"]                           # the menus are not the rule
    with pytest.raises(SystemExit) as e:
        o.rules_check(get=lambda *_a: PAGE.format(m="a", u="Dec 1, 2026").encode(), root=tmp_path)
    assert e.value.code == 3
    assert o.rules_check(get=lambda *_a: PAGE.format(m="a", u="Dec 1, 2026").encode(), word="same", root=tmp_path)["word"] == "same"
    with pytest.raises(SystemExit) as e:                                                     # a page without the article's frame is a change
        o.rules_check(get=lambda *_a: b"<html>blocked</html>", root=tmp_path)
    assert e.value.code == 3
    monkeypatch.setattr(o, "RULES_TXT_MD5", "0" * 32)
    with pytest.raises(SystemExit, match="not the page saved"):
        o.rules_check(get=lambda *_a: b"", root=tmp_path)


def _session(tmp_path, monkeypatch, perp, plan, fund, scans=None, heading=True):
    """The work VM as the step finds it, planted: the registered heading, R109's own sample (validity (1)), the fetch's report, the
    names, the frames and the scanned states."""
    _r109_world(tmp_path, monkeypatch, perp, plan)                                          # chdir(tmp_path); R109's read.json on the same planted bars
    nm = pd.DataFrame({"symbol": sorted(perp.symbol.unique())})
    nm["base"], nm["binance"], nm["utype"], nm["onboard"] = nm.symbol, nm.symbol, "EQUITY", ts("2026-04-20")
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "docs" / "PLAN.md").write_text(f"{o.HEAD} 2026-12-25\n{o.AMEND} 2026-12-25\n" if heading else "### R126 — DRAFT 2026-12-25, NOT REGISTERED\n")
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    monkeypatch.setattr(o, "names", lambda path=None: nm)
    monkeypatch.setattr(o, "plan_of", lambda nm_, frozen=True: plan)
    monkeypatch.setattr(o, "early_plan", lambda nm_: plan.iloc[:0])
    monkeypatch.setattr(o, "_frames", lambda nm_: (perp, fund, 0))
    monkeypatch.setattr(o, "scan_all", lambda plan_, root=None, workers=None: scans if scans is not None else _scans(plan_))
    o.OUT.mkdir(parents=True, exist_ok=True)
    (o.OUT / "fetch.json").write_text(json.dumps({"fetched_at": "t", "commit": "abc1234", "validity_2": {"article_equal": True}, "bars": {"N00": {"ok": 1}},
                                                  "funding": {"ok": 1, "skip": 0, "none": [], "err": [], "held_back": []}, "books": {"ok": 1, "err": 0, "unlisted": []}}))
    return nm


def test_a_draft_is_not_fetched_for_checked_or_read(tmp_path, monkeypatch):
    perp, plan, fund = _world()
    _session(tmp_path, monkeypatch, perp, plan, fund, heading=False)
    for step in (o.fetch, o.check, o.read, o.probe):
        with pytest.raises(SystemExit, match="a draft is not coded against"):
            step()
    draft = o.AMEND.replace("— REGISTERED", "— DRAFT 2026-12-25, NOT REGISTERED")           # R126 registered, its amendment still a draft
    (tmp_path / "docs" / "PLAN.md").write_text(f"{o.HEAD} 2026-12-25\n{draft}\n")
    for step in (o.fetch, o.check, o.read):
        with pytest.raises(SystemExit, match="AMENDMENT.*a draft is not coded against"):
            step()
    monkeypatch.delenv("FT2_COMMIT")
    with pytest.raises(SystemExit, match="FT2_COMMIT is not set"):
        o.check()


def test_validity_1_runs_this_blocks_path_on_r109s_sample(tmp_path, monkeypatch):
    perp, plan, _, _, _ = _planted(0.5)
    want = _r109_world(tmp_path, monkeypatch, perp, plan)
    rep, c = o.v1()
    assert rep["pass"] and abs(rep["M_gross"] - want) < 1e-9 and abs(rep["M_net"] - rep["M_net_read"]) < 1e-9 and {"side", "pe", "pa", "hA"} <= set(c.columns)
    bad = perp.copy()
    w = plan.drop_duplicates("saturday").iloc[4]
    bad.loc[(bad.symbol == "N02") & (bad.open_time == w.reopen + tf.EXIT_A), "close"] *= 1.2
    monkeypatch.setattr(tf, "_load_perp", lambda symbols: bad[bad.symbol.isin(symbols)].reset_index(drop=True))
    with pytest.raises(SystemExit, match="validity \\(1\\)"):
        o.v1()


def test_the_step_rehearsed_check_then_one_read(tmp_path, monkeypatch, capsys):
    perp, plan, fund = _world()
    _session(tmp_path, monkeypatch, perp, plan, fund)
    with pytest.raises(SystemExit, match="missing or did not pass"):                         # validity (4) comes before the read
        o.read()
    o.check()
    out = capsys.readouterr().out
    chk = json.loads((o.OUT / "check.json").read_text())
    assert chk["pass"] and chk["planted_file_rebuilt"]["pass"] and chk["entering"]["weekends_with_a_book"] == 17 and chk["states_a_leg"]["with_fewer_than_5"] == 0
    assert chk["walked_cost_bps"]["positions_round_trip [median, 90 %, mean]"]["10000"][0] == 6.0 and chk["walked_cost_bps"]["positions_round_trip [median, 90 %, mean]"]["50000"][0] == 30.0
    assert chk["funding"]["settlements_inside_a_positions_hold"] == {"1": chk["entering"]["positions"]} and not any(chk["validity_3_the_cut"].values())
    for word in ("M_gross", "M_net", "M_fee", "t_w", "hA", "rA", "verdict", "PAYS", "gross"):   # the check prints and writes no return
        assert word not in out and word not in json.dumps(chk), word
    o.read()
    out = capsys.readouterr().out
    rec = json.loads((o.OUT / "read.json").read_text())
    assert rec["verdict"] == "PAYS ON OKX" and rec["book_A"]["no_market"] == 0 and rec["validity_1"]["pass"] and rec["fee_bps_a_side"] == 5.0
    assert out.index("MDE") < out.index("net of all") and (o.OUT / "cells.parquet").exists()   # the MDE is printed before M
    d = rec["described"]
    assert not [k for k, v in d.items() if isinstance(v, str) and v.startswith("FAILED")], d
    assert d["at_50000"]["M_net"] < d["at_25000"]["M_net"] < rec["book_A"]["M_net"] and d["at_10000_again (the gate's own positions)"]["positions"] == rec["book_A"]["positions"]
    b = d["beside_this_exchange (R109's saved sample; a gap between venues is a row, not a trade)"]
    assert b["okx_positions_in_both"] == b["of_them_the_same_side_on_this_exchange"] > 0 and b["rank_corr_x_pooled"] > 0.999       # the same planted bars on both venues
    assert d["first_half_of_the_weekends"]["positions"] + d["second_half"]["positions"] == rec["book_A"]["positions"]
    with pytest.raises(SystemExit, match="it is read once"):
        o.read()
    with pytest.raises(SystemExit, match="it is read once"):
        o.check()


def test_a_position_without_a_cost_row_or_with_a_funding_hole_fails_the_check_and_voids(tmp_path, monkeypatch, capsys):
    perp, plan, fund = _world()
    c0 = _priced(perp, plan, fund, _scans(plan))
    r = c0[c0.side != 0].iloc[3]
    scans = _scans(plan, states={(r.symbol, r.saturday, "a"): [_state()] * 4})
    _session(tmp_path, monkeypatch, perp, plan, fund, scans=scans)
    o.check()
    chk = json.loads((o.OUT / "check.json").read_text())
    assert not chk["pass"] and chk["states_a_leg"]["POSITIONS_without_a_cost_row"] == [f"{r.symbol} {r.saturday}"]
    with pytest.raises(SystemExit, match="did not pass"):
        o.read()
    chk["pass"] = True                                                                       # even past the check, the read itself voids
    (o.OUT / "check.json").write_text(json.dumps(chk))
    with pytest.raises(SystemExit, match="validity \\(5\\)"):
        o.read()
    assert not (o.OUT / "read.json").exists() and not (o.OUT / "cells.parquet").exists()     # a void writes no file and spends nothing
    inside = fund[(fund.symbol == r.symbol) & (fund.ts > r.t1 + o.BAR) & (fund.ts <= r.ta + o.BAR)]
    monkeypatch.setattr(o, "_frames", lambda nm_: (perp, fund.drop(inside.index), 0))
    monkeypatch.setattr(o, "scan_all", lambda plan_, root=None, workers=None: _scans(plan_))
    with pytest.raises(SystemExit, match="validity \\(5\\)"):
        o.read()
    monkeypatch.setattr(o, "_frames", lambda nm_: (perp, fund, 3))                           # a funding row from the cut on: validity (3)
    with pytest.raises(SystemExit, match="validity \\(3\\)"):
        o.read()
    capsys.readouterr()


def test_fewer_than_fourteen_weekends_is_not_read(tmp_path, monkeypatch, capsys):
    perp, plan, fund = _world(weeks=12)
    _session(tmp_path, monkeypatch, perp, plan, fund)
    o.check()
    chk = json.loads((o.OUT / "check.json").read_text())
    assert not chk["pass"] and chk["validity_6_weekends_with_a_book"] == 12
    chk["pass"] = True
    (o.OUT / "check.json").write_text(json.dumps(chk))
    o.read()
    rec = json.loads((o.OUT / "read.json").read_text())
    assert rec["verdict"] == "NOT READ" and "book_A" not in rec and not (o.OUT / "cells.parquet").exists()
    assert "NOT READ" in capsys.readouterr().out
