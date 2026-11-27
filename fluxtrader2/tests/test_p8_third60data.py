"""Decision DB1's count and Data line (`ft2/third60data.py`) on made-up bars: the screener's rule to rank 180 gives the third sixty and
reproduces a frozen list row for row — or says it does not; `next60data` is pointed at the third lists and back; the cost count gives
the hand's shares and legs."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from ft2 import next60data as nd, third60data as t6


def _daily():
    days = pd.date_range("2022-01-01", "2022-02-09", freq="D", tz="UTC")
    parts = [pd.DataFrame({"symbol": f"S{i:03d}USDT", "day": days, "quote_volume": (200 - i) * 1e6, "close": 100.0 + i + np.arange(len(days)) % 3}) for i in range(200)]
    d = pd.concat(parts, ignore_index=True)
    thin = d["symbol"].isin([f"S{i:03d}USDT" for i in range(150, 200)]) & (d["day"] == pd.Timestamp("2022-02-05", tz="UTC"))
    return d[~thin]                                                                        # S150 … S199 miss a day of the second block's window


def test_the_rule_to_rank_180_gives_the_third_sixty_and_checks_the_frozen_lists(tmp_path):
    a1, a2 = pd.Timestamp("2022-02-01", tz="UTC"), pd.Timestamp("2022-02-09", tz="UTC")
    m = t6.ranked(_daily(), [a1, a2], {"S000USDT"})
    b1 = m[m["block"] == a1]
    assert len(b1) == 180 and (b1["symbol"] == [f"S{r:03d}USDT" for r in b1["rank"]]).all()          # the excluded name is out: Sr has rank r
    assert len(m[m["block"] == a2]) == 149                                                           # the incomplete names are not ranked
    third = t6.band(m, {"S121USDT": "PERPETUAL", "S122USDT": "TRADIFI_PERPETUAL"})
    assert list(third.columns) == ["block", "symbol", "liq_musd", "vol_pct", "play", "age_days", "rank", "type"]
    t1 = third[third["block"] == "2022-02-01"]
    assert len(t1) == 60 and t1["rank"].min() == 121 and t1["rank"].max() == 180 and (third["block"] == "2022-02-09").sum() == 29
    assert t1.set_index("symbol")["type"].loc[["S121USDT", "S122USDT", "S123USDT"]].tolist() == ["PERPETUAL", "TRADIFI_PERPETUAL", "UNKNOWN (not listed today)"]
    fr = m.assign(block=m["block"].dt.strftime("%Y-%m-%d"))
    mem, nxt = tmp_path / "mem.csv", tmp_path / "nxt.csv"
    fr[fr["rank"] <= 60].drop(columns="rank").to_csv(mem, index=False)
    fr[(fr["rank"] > 60) & (fr["rank"] <= 120)].to_csv(nxt, index=False)
    assert t6.same(m, 1, 60, mem, False) and t6.same(m, 61, 120, nxt, True)
    x = fr[(fr["rank"] > 60) & (fr["rank"] <= 120)].copy()
    x.iloc[0, x.columns.get_loc("rank")], x.iloc[1, x.columns.get_loc("rank")] = x.iloc[1]["rank"], x.iloc[0]["rank"]
    x.to_csv(nxt, index=False)
    assert not t6.same(m, 61, 120, nxt, True) and t6.same(m, 61, 120, nxt, False)                    # the same names, two ranks swapped
    fr[fr["rank"] <= 60].iloc[1:].drop(columns="rank").to_csv(mem, index=False)
    assert not t6.same(m, 1, 60, mem, False)                                                         # a row the list does not hold
    y = fr[fr["rank"] <= 60].drop(columns="rank").copy()
    y.iloc[0, y.columns.get_loc("symbol")] = "S150USDT"
    y.to_csv(mem, index=False)
    assert not t6.same(m, 1, 60, mem, False)                                                         # another name


def _lists(tmp_path, monkeypatch):
    rows = {"pre": [("2022-01-01", "AAAUSDT", "PERPETUAL"), ("2022-01-01", "BBBUSDT", "PERPETUAL")], "f34": [("2025-12-03", "CCCUSDT", "UNKNOWN (not listed today)")],
            "f5": [("2026-08-31", "DDDUSDT", "PERPETUAL"), ("2026-08-31", "EEEUSDT", "TRADIFI_PERPETUAL")]}
    L = {}
    for seg, r in rows.items():
        L[seg] = tmp_path / f"third_{seg}.csv"
        pd.DataFrame(r, columns=["block", "symbol", "type"]).assign(rank=121).to_csv(L[seg], index=False)
    monkeypatch.setattr(t6, "LISTS", L)
    return L


def test_next60data_is_pointed_at_the_third_lists_and_back(tmp_path, monkeypatch):
    L = _lists(tmp_path, monkeypatch)
    before = {k: getattr(nd, k) for k in ("LISTS", "F5_COINS_CSV", "OUT", "TAG", "COVER")}
    assert before["TAG"] == "cw1" and before["COVER"] == "cover_next60" and "f12" in before["LISTS"]
    with t6.pointed() as n:
        assert n.LISTS is L and n.TAG == "db1" and n.COVER == "cover_third60" and n.OUT == t6.OUT and n.F5_COINS_CSV == t6.F5_COINS_CSV
        R = n.rows()
        assert R.groupby("seg").size().to_dict() == {"pre": 2, "f34": 1, "f5": 1}                    # F5: the PERPETUAL row only
        assert n.before_copy.__module__ == "ft2.next60data" and n.need()["klines"]["DDDUSDT"][-1] == "2026-09"   # cut at F5's end
        assert t6.names() == ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"]
    assert {k: getattr(nd, k) for k in before} == before
    with pytest.raises(RuntimeError):
        with t6.pointed():
            raise RuntimeError("a failed step")
    assert {k: getattr(nd, k) for k in before} == before                                             # back after a failure too


def test_the_cost_count_gives_the_hands_shares_and_legs(tmp_path, monkeypatch):
    L = _lists(tmp_path, monkeypatch)
    R = pd.concat([t6.list_rows(L["pre"], "pre"), t6.list_rows(L["f5"], "f5")], ignore_index=True)
    D = t6.name_days(R)
    assert (D["seg"] == "pre").sum() == 60 and (D[D["symbol"] == "DDDUSDT"]["day"].max() + pd.Timedelta(days=1)) == nd.ENDS["f5"]   # F5's last block is cut at the fold's end
    days = pd.date_range("2022-01-01", periods=30, freq="D")                                        # the cost file's days: naive dates
    w = pd.DataFrame({"symbol": "AAAUSDT", "day": days, "dollar_vol": [10e6] * 20 + [70e6] * 10, "spread_cal_bps": [4.0] * 20 + [2.0] * 10, "imp_10000": [3.0] * 20 + [1.0] * 10})
    w = pd.concat([w, w.assign(symbol="ZZZUSDT"), w.iloc[:1].assign(day=pd.Timestamp("2022-03-01"))], ignore_index=True)   # another name; a day outside the block
    T = t6.cost_tiers(R, w).set_index("seg")
    p = T.loc["pre"]
    assert p["names"] == 2 and p["name_days"] == 60 and p["with_cost_row"] == 30 and np.isclose(p["share_priced"], 0.5) and p["names_without_any"] == 1
    assert np.isclose(p["share_5-15M"], 20 / 30) and np.isclose(p["leg_5-15M"], 5.0) and np.isclose(p["share_>60M"], 10 / 30) and np.isclose(p["leg_>60M"], 2.0)
    assert p["share_<5M"] == 0 and np.isnan(p["leg_<5M"]) and np.isclose(p["leg_p50"], 5.0) and np.isclose(p["turnover_p50_musd"], 10.0)
    f = T.loc["f5"]
    assert f["with_cost_row"] == 0 and f["names_without_any"] == 2 and f["share_5-15M"] == 0        # no row: nothing priced, no division by zero


def test_the_frozen_third_lists_are_the_counts_and_touch_no_earlier_list():
    assert {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in (*t6.LISTS.values(), t6.F5_COINS_CSV)} == t6.LISTS_MD5
    L = {seg: pd.read_csv(p) for seg, p in t6.LISTS.items()}
    assert {seg: len(x) for seg, x in L.items()} == {"pre": 161, "f34": 1020, "f5": 540}
    coins = pd.read_csv(t6.F5_COINS_CSV)
    assert len(coins) == 497
    pd.testing.assert_frame_equal(coins, L["f5"][L["f5"]["type"] == "PERPETUAL"].reset_index(drop=True))
    with t6.pointed() as n:
        assert n.rows().groupby("seg").size().to_dict() == {"pre": 161, "f34": 1020, "f5": 497}
        assert len(n.names()) == 479
    for seg, x in L.items():
        assert x["rank"].between(*t6.BAND).all() and not x.duplicated(["block", "symbol"]).any() and (x.groupby("block").size() <= t6.K).all()
        for u in ("members", "next sixty"):                                                           # a name is in the third sixty only where it is on neither earlier list
            src = {"members": {"pre": t6.universe.PRE_MEMBERS_CSV, "f34": t6.universe.F34_MEMBERS_CSV, "f5": t6.universe.F5_MEMBERS_CSV},
                   "next sixty": {k: nd.LISTS[k] for k in ("pre", "f34", "f5")}}[u][seg]
            e = pd.read_csv(src)
            assert not len(x.merge(e[["block", "symbol"]], on=["block", "symbol"]))
    assert (L["f34"].groupby("block").size() == 60).all() and (L["f5"].groupby("block").size() == 60).all() and L["pre"].groupby("block").size().max() == 31
