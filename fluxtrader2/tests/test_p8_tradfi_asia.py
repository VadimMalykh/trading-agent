"""R121 (ft2/tradfi.py, `nread`): the Korean and Hong Kong stock perpetuals' weeknights on F6 — the calendar and its halves, the names
(the named exclusions, the twin rule, a new listing's stop), the feature's cut at T1 with the home calendar's beta, the rule with the
floor 5, the pricing and its holes, the shuffle within a market's night, a planted comeback that clears and none that does not, and the
two-step read with C locked behind E's line — on planted bars."""
import gzip
import hashlib
import json
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from ft2 import tradfi as tf

KR = ["K0USDT", "K1USDT", "K2USDT", "K3USDT", "K4USDT"]
HK = ["TENCENTUSDT", "H1USDT", "H2USDT", "H3USDT", "H4USDT"]
TWIN = "HK0700USDT"
COLS = ["symbol", "open_time", "high", "low", "close", "volume", "quote_volume"]


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_nights_hours_halves_and_holidays():
    for ut in tf.GATE121:
        n = tf.n_nights(ut)
        assert n.half.value_counts().to_dict() == tf.NIGHTS121 == {"E": 54, "C": 47}            # the registration's count before holidays
        assert all(d.weekday() < 4 for d in n.day)                                               # Monday … Thursday evenings only
        assert n.day.min() == date(2026, 9, 17) and n.day.max() == date(2027, 3, 11)
        assert n[n.half == "E"].day.max() == date(2026, 12, 21) and n[n.half == "C"].day.min() == date(2026, 12, 22)
        assert (n.tx + tf.BAR <= ts("2027-03-16")).all() and (n.t1 == n.reopen - pd.Timedelta(hours=2)).all()
    k = tf.n_nights("KR_EQUITY").set_index("day").loc[date(2026, 9, 17)]
    assert k.t0 == ts("2026-09-17 06:20") and k.reopen == ts("2026-09-18 00:00") and k.t1 == ts("2026-09-17 22:00") and k.tx == ts("2026-09-18 01:00") and k.grp == "KR|2026-09-17"
    h = tf.n_nights("HK_EQUITY").set_index("day").loc[date(2026, 12, 21)]
    assert h.t0 == ts("2026-12-21 08:00") and h.reopen == ts("2026-12-22 01:30") and h.t1 == ts("2026-12-21 23:30") and h.tx == ts("2026-12-22 02:30") and h.half == "E"
    # a holiday takes the night that closes on it and the night that would open on it
    m = tf.n_nights("KR_EQUITY", {date(2026, 9, 24), date(2026, 9, 25)})
    gone = set(tf.n_nights("KR_EQUITY").day) - set(m.day)
    assert gone == {date(2026, 9, 23), date(2026, 9, 24)}                                        # 09-23's night opens on a holiday; 09-25 is a Friday
    assert set(tf.n_nights("HK_EQUITY").day) - set(tf.n_nights("HK_EQUITY", {date(2026, 10, 19)}).day) == {date(2026, 10, 19)}       # a Monday holiday: Sunday is no night


def test_home_closures_join_a_holiday_to_the_weekend():
    c = tf.n_closures("KR_EQUITY", {date(2026, 9, 24), date(2026, 9, 25)}, date(2026, 9, 14), date(2026, 10, 2))
    assert list(c.close) == [ts("2026-09-18 06:20"), ts("2026-09-23 06:20")] and list(c.reopen) == [ts("2026-09-21 00:00"), ts("2026-09-28 00:00")]
    h = tf.n_closures("HK_EQUITY", set(), date(2026, 9, 14), date(2026, 9, 22))
    assert list(h.close) == [ts("2026-09-18 08:00")] and list(h.reopen) == [ts("2026-09-21 01:30")]


def test_the_frozen_list_and_the_named_exclusions():
    assert hashlib.md5(tf.LIST121.read_bytes()).hexdigest() == tf.LIST121_MD5
    src = tf.RULES / "exchangeinfo_tradfi_20261222.json"
    if src.exists():                                                                             # the saved contract list, where this machine holds it
        assert hashlib.md5(src.read_bytes()).hexdigest() == tf.LIST121_SRC_MD5
        want = {r["symbol"] for r in json.loads(src.read_text()) if r["contractType"] == "TRADIFI_PERPETUAL" and r["underlyingType"] in tf.MARKETS121}
        assert want == set(pd.read_csv(tf.LIST121).symbol)
    nm, info = tf.n_names(word="")
    assert info["new"] == [] and nm.utype.value_counts().to_dict() == {"HK_EQUITY": 18, "KR_EQUITY": 8, "TW_EQUITY": 4, "CN_EQUITY": 2}
    assert set(nm.symbol[nm.out != ""]) == {"KODEX200USDT", "CSOPSKHYNIX2LUSDT", "CSOPSAMSUNG2LUSDT"}
    assert dict(zip(nm.symbol[nm.twin != ""], nm.twin[nm.twin != ""])) == {"HK0700USDT": "TENCENTUSDT", "HK1810USDT": "XIAOMIUSDT"}
    g = nm[nm.utype.isin(tf.GATE121) & (nm.out == "")]
    assert int((g.utype == "KR_EQUITY").sum()) == 7 and int(((g.utype == "HK_EQUITY") & (g.twin == "")).sum()) == 14


def _session(*rows):
    return pd.DataFrame([{"symbol": s, "contract_type": "TRADIFI_PERPETUAL", "underlying_type": u, "onboard_date": 1798761600000, "status": "TRADING"} for s, u in rows]
                        + [{"symbol": "SAMSUNGUSDT", "contract_type": "TRADIFI_PERPETUAL", "underlying_type": "KR_EQUITY", "onboard_date": 1780369800000, "status": "TRADING"},
                           {"symbol": "AAPLUSDT", "contract_type": "TRADIFI_PERPETUAL", "underlying_type": "EQUITY", "onboard_date": 1, "status": "TRADING"}])


def test_a_new_listing_stops_until_it_is_named(capsys):
    s = _session(("KIAUSDT", "KR_EQUITY"), ("TIGER2LUSDT", "KR_EQUITY"), ("HK9988USDT", "HK_EQUITY"), ("UMCUSDT", "TW_EQUITY"))
    with pytest.raises(SystemExit) as e:
        tf.n_names(s, word="")
    assert e.value.code == 3 and "HK9988USDT, KIAUSDT, TIGER2LUSDT" in capsys.readouterr().out       # the Taiwanese name does not stop it
    nm, info = tf.n_names(s, word="none")
    assert info["new"] == ["HK9988USDT", "KIAUSDT", "TIGER2LUSDT", "UMCUSDT"] and (nm[nm.new].out == "").all() and "AAPLUSDT" not in set(nm.symbol)
    nm, _ = tf.n_names(s, word="TIGER2LUSDT, HK9988USDT=JDUSDT")
    r = nm.set_index("symbol")
    assert r.loc["TIGER2LUSDT", "out"] != "" and r.loc["HK9988USDT", "twin"] == "JDUSDT" and r.loc["KIAUSDT", "out"] == "" and r.loc["KIAUSDT", "twin"] == ""
    with pytest.raises(SystemExit, match="exclusions are the registration's"):                   # the 2026-12-22 list is not re-cut in the session
        tf.n_names(s, word="SAMSUNGUSDT")
    with pytest.raises(SystemExit, match="not in the list"):
        tf.n_names(s, word="KIAUSDT=NOPEUSDT")
    assert tf.n_names(_session(("UMCUSDT", "TW_EQUITY")), word="")[1]["new"] == ["UMCUSDT"]      # no Korean or Hong Kong listing: no word needed


def test_holiday_words():
    with pytest.raises(SystemExit) as e:
        tf.n_holidays({"FT2_R121_HOLIDAYS_KR": "none"})
    assert e.value.code == 3                                                                     # Hong Kong's word is missing: a stop, not a void
    h = tf.n_holidays({"FT2_R121_HOLIDAYS_KR": "2026-09-24, 2026-09-25", "FT2_R121_HOLIDAYS_HK": "none", "FT2_R121_HOLIDAYS_CN": "2026-10-01"})
    assert {date(2026, 9, 24), date(2026, 9, 25)} <= h["KR_EQUITY"] and tf.KR_HOLIDAYS <= h["KR_EQUITY"] and date(2026, 7, 17) in tf.KR_HOLIDAYS
    assert h["HK_EQUITY"] == set() and h["TW_EQUITY"] is None and h["CN_EQUITY"] == {date(2026, 10, 1)}
    with pytest.raises(SystemExit, match="weekend day or a day outside"):
        tf.n_holidays({"FT2_R121_HOLIDAYS_KR": "2026-09-26", "FT2_R121_HOLIDAYS_HK": "none"})


@lru_cache(maxsize=4)
def planted(comeback: float, seed: int = 0, start: str = "2026-08-03", end: str = "2026-11-02"):
    """5m bars for five Korean and five Hong Kong names: each = its beta × its market's hourly walk + its own hourly noise; on every
    weeknight an OWN jump three hours after the close, of which `comeback` returns at the home open (after the entry bar, before the
    exit bar). TWIN is TENCENTUSDT's second contract: the same path."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="5min", tz="UTC", inclusive="left")
    hours = idx.floor("h")
    uh = pd.DatetimeIndex(hours.unique())
    step = idx.minute == 0

    def walk(sd):
        return np.cumsum(np.where(step, pd.Series(rng.normal(0, sd, len(uh)), index=uh).reindex(hours).to_numpy(), 0.0))

    logp, jumps, beta = {}, {}, {}
    for ut, names in (("KR_EQUITY", KR), ("HK_EQUITY", HK)):
        common = walk(40e-4)
        nights = tf.n_nights(ut, frozenset(), ts(start), ts(end))
        for s, b in zip(names, np.linspace(0.6, 1.6, len(names))):
            l = b * common + walk(4e-4)
            for n in nights.itertuples():
                j = rng.normal(0, 100e-4)
                l = l + np.where(idx >= n.t0 + pd.Timedelta(hours=3), j, 0.0) - np.where(idx >= n.reopen, comeback * j, 0.0)
                jumps[(s, n.day)] = j * 1e4
            logp[s], beta[s] = l, b
    logp[TWIN] = logp["TENCENTUSDT"]
    perp = pd.concat([pd.DataFrame({"symbol": s, "open_time": idx, "close": 100 * np.exp(l), "high": 100 * np.exp(l) * 1.0005, "low": 100 * np.exp(l) * 0.9995,
                                    "volume": 50.0, "quote_volume": 5000.0}) for s, l in logp.items()], ignore_index=True)
    return perp, jumps, beta


def _cells(perp, ut, names, twins=None, hol=frozenset(), half=None):
    n = tf.n_nights(ut, hol)
    n = n[n.tx + tf.BAR <= perp.open_time.max()]
    return tf.ncells(n if half is None else n[n.half == half], perp, names, hol, ut, twins=twins), n


def test_feature_is_the_own_move_cut_at_t1_with_the_home_calendars_beta():
    perp, jumps, beta = planted(0.5)
    c, nights = _cells(perp, "KR_EQUITY", KR)
    assert c.n.eq(5).all() and c.day.nunique() == len(nights) and (c.half == "E").all() and c.day.min() == date(2026, 9, 17)
    b = c.groupby("symbol").beta.median()
    for s in KR:                                                                                  # the regressor is the OTHERS' mean: a name's slope is its beta over theirs
        others = np.mean([beta[o] for o in KR if o != s])
        assert abs(b[s] - beta[s] / others) < 0.2, (s, b[s], beta[s] / others)
    j = np.array([jumps[(s, d)] for s, d in zip(c.symbol, c.day)])
    tot = pd.Series(j).groupby(c.grp.to_numpy()).transform("sum").to_numpy()
    want = j - c.beta.to_numpy() * (tot - j) / 4                                                  # the own jump less beta × the others' mean jump
    assert np.corrcoef(c.x, want)[0, 1] > 0.97
    assert np.allclose(c.r, np.log(c.px / c.pe) * 1e4) and np.corrcoef(c.h, -0.5 * want)[0, 1] > 0.9  # the labels: the name's own move; less the others', the comeback
    # nothing at or after T1 enters the feature: the bars from T1 to two hours after the open replaced — x, beta and g are unchanged, r is not
    n = nights.iloc[10]
    p2 = perp.copy()
    late = (p2.open_time >= n.t1) & (p2.open_time < n.reopen + pd.Timedelta(hours=2)) & (p2.symbol == "K1USDT")
    p2.loc[late, "close"] *= np.where(p2.loc[late, "open_time"] >= n.reopen, 1.04, 1.01)
    c1 = c[c.day == n.day].reset_index(drop=True)
    c2 = tf.ncells(nights[nights.day == n.day], p2, KR, frozenset(), "KR_EQUITY")
    for k in ("m", "g", "beta", "x"):
        assert np.allclose(c1[k], c2[k], atol=1e-12)
    d = (c2.r - c1.r)[c2.symbol == "K1USDT"].iloc[0]
    assert abs(d - np.log(1.04 / 1.01) * 1e4) < 1e-6
    # a bar BEFORE T1 does move it
    p3 = perp.copy()
    p3.loc[(p3.open_time == n.t1 - tf.BAR) & (p3.symbol == "K1USDT"), "close"] *= 1.02
    c3 = tf.ncells(nights[nights.day == n.day], p3, KR, frozenset(), "KR_EQUITY")
    assert abs((c3.m - c1.m)[c3.symbol == "K1USDT"].iloc[0] - np.log(1.02) * 1e4) < 1e-6
    # a home holiday leaves the beta's days: the window reaches one weekday further back, the night before and on it are gone
    ch, nh = _cells(perp, "KR_EQUITY", KR, hol=frozenset({date(2026, 10, 9), date(2026, 10, 5)}))
    assert date(2026, 10, 5) not in set(ch.day) and date(2026, 10, 8) not in set(ch.day) and len(nh) == len(nights) - 2  # Monday 10-05: its own night; Friday 10-09: Thursday's night opens on it
    a, b_ = c[(c.day == date(2026, 10, 13)) & (c.symbol == "K0USDT")].beta.iloc[0], ch[(ch.day == date(2026, 10, 13)) & (ch.symbol == "K0USDT")].beta.iloc[0]
    assert a != b_


def test_cells_need_five_names_volume_and_every_bar():
    perp, _, _ = planted(0.5)
    c4, _ = _cells(perp, "KR_EQUITY", KR[:4])
    assert c4.empty                                                                               # four names: no night enters
    n = tf.n_nights("KR_EQUITY").iloc[12]
    p2 = perp.copy()
    p2.loc[(p2.symbol == "K2USDT") & (p2.open_time == n.tx), "volume"] = 0.0                       # no trade in the exit bar: not a cell, and the night falls under five
    c, _ = _cells(p2, "KR_EQUITY", KR)
    assert n.day not in set(c.day) and c.day.nunique() == _cells(perp, "KR_EQUITY", KR)[0].day.nunique() - 1


def test_the_second_contract_is_out_while_its_primary_is_a_cell():
    perp, _, _ = planted(0.5)
    names, twins = HK + [TWIN], {TWIN: "TENCENTUSDT"}
    c, nights = _cells(perp, "HK_EQUITY", names, twins)
    assert TWIN not in set(c.symbol) and c.n.eq(5).all() and c.grp.str.startswith("HK|").all()
    plain, _ = _cells(perp, "HK_EQUITY", HK)
    assert np.allclose(c.x, plain.x) and np.allclose(c.beta, plain.beta)                          # the second contract is not among the others either
    n = nights.iloc[7]
    p2 = perp[~((perp.symbol == "TENCENTUSDT") & (perp.open_time == n.tx))]                       # the primary has no exit bar that night
    c2, _ = _cells(p2, "HK_EQUITY", names, twins)
    one = c2[c2.day == n.day]
    assert set(one.symbol) == {TWIN, "H1USDT", "H2USDT", "H3USDT", "H4USDT"} and TWIN not in set(c2[c2.day != n.day].symbol)
    was = c[(c.day == n.day) & (c.symbol == "TENCENTUSDT")].iloc[0]
    now = one[one.symbol == TWIN].iloc[0]
    assert abs(was.x - now.x) < 1e-9 and abs(was.beta - now.beta) < 1e-9                          # same path: the primary did not enter the twin's own regressor


def test_sides_floor_is_a_parameter_and_r109s_default_stands():
    x = np.arange(9, dtype=float)
    wk = np.zeros(9, dtype=int)
    assert (tf.sides(x, wk) == 0).all()                                                           # R109's and R110's call: ten cells or none
    s = tf.sides(x, wk, 5)
    assert list(s) == [1, 0, 0, 0, 0, 0, 0, 0, -1]                                                # nine cells: one a side
    assert (tf.sides(x[:4], wk[:4], 5) == 0).all()
    x10 = np.arange(10, dtype=float)
    assert list(tf.sides(x10, np.zeros(10, dtype=int))) == list(tf.sides(x10, np.zeros(10, dtype=int), 5)) == [1, 1, 0, 0, 0, 0, 0, 0, -1, -1]
    c = pd.DataFrame({"grp": ["KR|a"] * 5 + ["HK|a"] * 6 + ["HK|b"] * 4, "x": [3, 1, 2, 5, 4, 10, 60, 30, 20, 50, 40, 1, 2, 3, 4]})
    assert list(tf.nsides(c)) == [0, 1, 0, -1, 0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0]                   # per market's night; four cells: no book


def hand():
    d1, d2 = date(2026, 12, 21), date(2026, 11, 2)
    c = pd.DataFrame({"symbol": ["A", "B", "A"], "day": [d1, d1, d2], "t1": [ts("2026-12-21 22:00")] * 2 + [ts("2026-11-02 22:00")], "tx": [ts("2026-12-22 01:00")] * 2 + [ts("2026-11-03 01:00")]})
    legs = pd.DataFrame({"symbol": ["A", "A", "A", "B"], "day": [ts("2026-11-02"), ts("2026-11-03"), ts("2026-12-21"), ts("2026-12-21")], "leg": [3.0, 5.0, 4.0, 7.0],
                         "imp_10000": [1.0, 2.0, 1.5, 2.5]})
    fund = pd.DataFrame({"symbol": ["A"] * 4 + ["B"] * 2, "ts": [ts("2026-11-02 20:00"), ts("2026-11-03 00:00"), ts("2026-12-22 00:00"), ts("2026-12-22 04:00"),
                                                                  ts("2026-12-21 20:00"), ts("2026-12-22 00:00")], "rate": [0.0001, 0.0002, 0.0003, 0.0009, 0.0001, 0.0004]})
    return c, legs, fund


def test_price_quotes_proxy_rows_holes_and_funding():
    c, legs, fund = hand()
    q = pd.DataFrame({"mid": 100.0, "half": [6.0, 8.0], "bid_usd": 5000.0, "ask_usd": 20000.0}, index=pd.DatetimeIndex([ts("2026-12-22 01:01"), ts("2026-12-22 01:03")]))
    p = tf.nprice(c, legs, fund, {"A": q})
    a, b, old = p.iloc[0], p.iloc[1], p.iloc[2]
    # A on 12-21: the entry bar has no quote → the day's proxy row (4.0); the exit bar has quotes → their median half-spread 7.0 + the impact — 12-22 has no row: the name's median impact 1.5
    assert a.leg_e == 4.0 and np.isnan(a.half_e) and a.half_x == 7.0 and a.leg_x == 8.5 and a.legs == 12.5 and a.qlegs == 1
    # B on 12-21: no quote, and 12-22 has no proxy row → a hole (validity (5)); the described proxy row falls back on the name's median
    assert b.leg_e == 7.0 and np.isnan(b.leg_x) and np.isnan(b.legs) and b.legs_proxy == 14.0
    # A on 11-02, before the recorder: both days' rows
    assert old.legs == 8.0 == old.legs_proxy and old.qlegs == 0
    assert abs(a.fund - 3.0) < 1e-9 and a.nset == 1 and a.fund_ok                                 # 00:00 inside (22:05, 01:05]; rows on both sides
    assert abs(b.fund - 4.0) < 1e-9 and not b.fund_ok                                             # B's rows end before the exit: never read as zero
    assert abs(old.fund - 2.0) < 1e-9 and old.fund_ok
    none = tf.nprice(c, legs, fund[fund.symbol == "A"])
    assert not none.fund_ok.iloc[1] and none.fund.iloc[1] == 0.0 and np.isnan(none.leg_x.iloc[0])  # no quote at all: 12-22's missing row is a hole for A too
    # a quote before the recorder's first day is not used
    early = pd.DataFrame({"mid": 100.0, "half": [9.0], "bid_usd": 1.0, "ask_usd": 1.0}, index=pd.DatetimeIndex([ts("2026-11-02 22:01")]))
    assert np.isnan(tf.nprice(c, legs, fund, {"A": early}).half_e.iloc[2])


def test_book_has_no_other_leg():
    c = pd.DataFrame({"day": [date(2026, 10, 1)] * 3, "r": [-60.0, 40.0, 5.0], "h": [-50.0, 30.0, 5.0], "legs": [6.0, 5.0, 1.0], "legs_proxy": [8.0, 8.0, 8.0], "fund": [1.0, 2.0, 0.0]})
    s = np.array([-1.0, 1.0, 0.0])
    k = tf.nbook(c, s)
    assert np.allclose(k["gross"], [60, 40]) and np.allclose(k["fee"], [50, 30]) and np.allclose(k["net"], [50 - 6 + 1, 30 - 5 - 2])     # a short receives the funding
    assert np.allclose(tf.nbook(c, s, fee=4.0)["net"] - k["net"], 2.0) and np.allclose(tf.nbook(c, s, legs="legs_proxy")["net"], [50 - 8 + 1, 30 - 8 - 2])
    assert np.allclose(tf.nbook(c, s, label="h")["gross"], [50, 30])


def priced(comeback, seed=0):
    perp, _, _ = planted(comeback, seed)
    c = pd.concat([_cells(perp, "KR_EQUITY", KR)[0], _cells(perp, "HK_EQUITY", HK + [TWIN], {TWIN: "TENCENTUSDT"})[0]], ignore_index=True)
    c["legs"], c["legs_proxy"], c["fund"] = 4.0, 5.0, 0.0
    c["side"] = tf.nsides(c)
    return c


def test_planted_comeback_clears_and_none_does_not(capsys):
    c = priced(0.5)
    s = tf.nstats(c, sorted(c.day.unique()), draws=300)
    assert capsys.readouterr().out.lstrip().startswith("MDE")                                    # the MDE is printed before M is computed
    assert s["positions"] == 2 * c.grp.nunique() and s["dates"] == c.day.nunique() and s["M_gross"] > 40 and abs(s["M_fee"] - s["M_gross"] + 10) < 1e-9
    assert abs(s["M_net"] - s["M_gross"] + 14) < 1e-9 and s["p_net"] <= 0.01 and s["t_n"] > 3 and s["mde"] > 0 and tf.verdict121(s, "E") == "CLEARS" and tf.verdict121(s, "C") == "CONFIRMED"
    c0 = priced(0.0, seed=1)
    s0 = tf.nstats(c0, sorted(c0.day.unique()), draws=300)
    assert tf.verdict121(s0, "E") != "CLEARS" and tf.verdict121(s0, "C") == "NOT CONFIRMED" and s0["M_net"] < 0 and abs(s0["u_gross"]) < 3
    d = tf.ndescribed(c)
    assert d["KR"]["positions"] + d["HK"]["positions"] == s["positions"] and d["nights_from_the_recorder"]["positions"] == 0
    assert d["fee_4_a_side"]["M_net"] == pytest.approx(s["M_net"] + 2, abs=0.11) and d["proxy_cost_throughout"]["M_net"] == pytest.approx(s["M_net"] - 1, abs=0.11)
    assert d["r120_rule_75"]["positions"] >= d["r120_rule_100"]["positions"] >= d["r120_rule_150"]["positions"] > 0 and d["rank_corr_x_hedged_move"] < -0.8 and d["rank_corr_x_hedged_move"] < d["rank_corr_x_move"] < -0.3
    assert d["r109_hedged_label_no_hedge_cost"]["M_gross"] > 40 and d["legs"]["priced_from_a_quote"] == 0


def test_the_shuffle_stays_within_a_markets_night():
    c = priced(0.5)
    seen = {}

    def spy(x, wk, min_n=None):
        seen.setdefault("x", []).append(x.copy())
        return real(x, wk, min_n)

    real, tf.sides = tf.sides, spy
    try:
        tf.nstats(c, sorted(c.day.unique()), draws=3)
    finally:
        tf.sides = real
    x0 = c.x.to_numpy()
    for xs in seen["x"][:3]:
        assert not np.array_equal(xs, x0)
        for i in c.groupby("grp").indices.values():
            assert sorted(xs[i]) == sorted(x0[i])                                                 # a night's own x, re-dealt among its own cells
    assert np.array_equal(seen["x"][3], x0)


def test_verdict_lines():
    base = {"M_net": 10.0, "p_net": 0.01, "t_n": 2.5, "half1_gross": 5.0, "half2_gross": 5.0, "p_gross": 0.01}
    assert tf.verdict121(base, "E") == "CLEARS" and tf.verdict121({**base, "t_n": 1.9}, "E") == "NOT DETECTABLE" and tf.verdict121({**base, "p_net": 0.06}, "E") == "NOT DETECTABLE"
    assert tf.verdict121({**base, "half2_gross": -1.0}, "E") == "NOT DETECTABLE" and tf.verdict121({**base, "M_net": -3.0}, "E") == "UNDER THE BAR"
    assert tf.verdict121({**base, "M_net": -3.0, "p_gross": 0.2}, "E") == "NOT DETECTABLE"
    assert tf.verdict121({**base, "t_n": 1.7}, "C") == "CONFIRMED" and tf.verdict121({**base, "t_n": 1.6}, "C") == "NOT CONFIRMED"      # C's own bar: 1.645, no halves
    assert tf.verdict121({**base, "half2_gross": -1.0}, "C") == "CONFIRMED" and tf.verdict121({**base, "M_net": -1.0}, "C") == "NOT CONFIRMED"


def _faq(tmp_path, monkeypatch, new):
    monkeypatch.chdir(tmp_path)
    old = "Price Index\nIn closed hours the index follows the order book.\n"
    tf.FAQ_1204.parent.mkdir(parents=True, exist_ok=True)
    tf.FAQ_1204.write_text(old)
    monkeypatch.setattr(tf, "FAQ_1204_MD5", hashlib.md5(old.encode()).hexdigest()[:8])
    monkeypatch.setattr(tf, "faq_fetch", lambda: old if new is None else new)


def test_a_changed_faq_stops_until_a_persons_word(tmp_path, monkeypatch):
    _faq(tmp_path, monkeypatch, None)
    assert tf.faq_check121("")["cut"] == {} and tf.faq_check121("")["changed"] is False
    _faq(tmp_path, monkeypatch, "Price Index\nFrom 2027-01-04 the Hong Kong index is fixed in closed hours.\n")
    with pytest.raises(SystemExit) as e:
        tf.faq_check121("")
    assert e.value.code == 3 and (tf.R121 / "faq_diff.txt").exists()
    assert tf.faq_check121("none")["cut"] == {}
    assert tf.faq_check121("HK=2027-01-04")["cut"] == {"HK_EQUITY": date(2027, 1, 4)}
    with pytest.raises(SystemExit, match="expected none"):
        tf.faq_check121("TW=2027-01-04")


# ---------------------------------------------------------------------------------------------------------------- the session's step, rehearsed
def _write_quotes(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    by = {}
    for r in sorted(rows, key=lambda r: r[0]):
        by.setdefault(f"{r[0]:%Y%m%d}", []).append(f"{int(r[0].value // 10**6)},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]},{int(r[0].value // 10**6) + 40}\n")
    for day, lines in by.items():
        with open(root / f"quotes_{day}.csv.gz", "wb") as f:
            f.write(gzip.compress(("poll_ms,symbol,bid,bid_qty,ask,ask_qty,time_ms\n" + "".join(lines)).encode()))


def _world(tmp_path, monkeypatch, perp, quotes_from=date(2026, 12, 14)):
    """R121's session as the chain finds it on the work VM, planted: the frozen list, the session's contract list, the bars and funding
    behind the loaders, the FAQ unchanged, the holiday words, R110's row in the ledger, the recorder's files from `quotes_from`."""
    from ft2 import backtest as bt
    from ft2 import f6
    _faq(tmp_path, monkeypatch, None)
    rows = [(s, "KR_EQUITY") for s in KR + ["KODEX200USDT"]] + [(s, "HK_EQUITY") for s in HK + [TWIN, "CSOPSKHYNIX2LUSDT"]] + [("TSMCUSDT", "TW_EQUITY"), ("CXMTUSDT", "CN_EQUITY")]
    lst = tmp_path / "list.csv"
    lst.write_text("symbol,contract_type,underlying_type,onboard_date,status\n" + "".join(f"{s},TRADIFI_PERPETUAL,{u},1784257200000,TRADING\n" for s, u in rows))
    monkeypatch.setattr(tf, "LIST121", lst)
    monkeypatch.setattr(tf, "LIST121_MD5", hashlib.md5(lst.read_bytes()).hexdigest())
    monkeypatch.setattr(tf, "n_session_list", lambda: pd.read_csv(lst))
    monkeypatch.setattr(f6, "_after", lambda what: None)
    fetched, loads = [], []
    monkeypatch.setattr(tf, "n_fetch", lambda syms, a, b, root=None: fetched.append(list(syms)) or {"totals": {"ok": len(syms)}, "per_name": {}})

    def load(symbols, end, root=None):
        loads.append(end)
        return perp[perp.symbol.isin(symbols) & (perp.open_time < end)][COLS].reset_index(drop=True)

    monkeypatch.setattr(tf, "_load_f6", load)
    stamps = pd.date_range("2026-08-03", "2027-03-16", freq="8h", tz="UTC")
    fund = pd.DataFrame({"symbol": np.repeat(KR + HK + [TWIN], len(stamps)), "ts": np.tile(stamps, len(KR + HK) + 1), "rate": 0.0001})
    monkeypatch.setattr(tf, "_load_f6_funding", lambda symbols, end, root=None: fund)
    monkeypatch.setattr(tf, "DRAWS", 200)
    plan = tmp_path / "PLAN.md"
    plan.write_text("### R121 — REGISTERED 2026-12-22 08:00 UTC")
    monkeypatch.setattr(tf, "PLAN_MD", plan)
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    monkeypatch.setenv("FT2_R121_HOLIDAYS_KR", "2026-09-24,2026-09-25")
    monkeypatch.setenv("FT2_R121_HOLIDAYS_HK", "2026-10-01")
    for k in ("FT2_R121_NEW", "FT2_R121_FAQ", "FT2_R121_R110", "FT2_R121_HOLIDAYS_TW", "FT2_R121_HOLIDAYS_CN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(bt, "READS", tmp_path / "output/backtest/confirmation_reads.csv")
    bt.READS.parent.mkdir(parents=True)
    bt.READS.write_text("read_at,registration,fold,strategy,params\n2027-04-01 12:00 UTC,R106,F6,refit,{}\n2027-04-01 13:00 UTC,R110,F6 — the stock perpetuals' weekends,x,{}\n")
    if quotes_from is not None:                                    # the recorder's quotes on E's last nights: mid = the last closed bar's close, 6 bps a side
        P = {k: g.set_index("open_time").close for k, g in perp.groupby("symbol")}
        nights = pd.concat([tf.n_nights(u) for u in tf.GATE121])
        q = []
        for a, b in tf.n_quote_windows(nights[(nights.half == "E") & (nights.day >= quotes_from)]):
            polls = pd.date_range(a, b, freq="30s", inclusive="left")
            for s, p in P.items():
                mid = p.reindex(polls - pd.Timedelta(minutes=5), method="ffill").to_numpy()
                q += [(t, s, m * (1 - 6e-4), 10.0, m * (1 + 6e-4), 10.0) for t, m in zip(polls, mid) if np.isfinite(m)]
        _write_quotes(tmp_path / tf.QUOTES, q)
    return bt, fetched, loads


def test_nread_refuses_without_its_guards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FT2_COMMIT", raising=False)
    with pytest.raises(SystemExit, match="FT2_COMMIT"):
        tf.nread()
    monkeypatch.setenv("FT2_COMMIT", "abc1234")
    plan = tmp_path / "PLAN.md"
    plan.write_text("### R121 — DRAFT 2026-12-22, NOT REGISTERED")
    monkeypatch.setattr(tf, "PLAN_MD", plan)
    with pytest.raises(SystemExit, match="DRAFT is not read"):
        tf.nread()
    plan.write_text("### R121 — REGISTERED 2026-12-22 08:00 UTC")
    if pd.Timestamp.now("UTC") < ts("2027-04-01 10:00"):
        with pytest.raises(SystemExit, match="session runs on or after 2027-04-01"):
            tf.nread()
    assert not (tmp_path / "data").exists() and not (tmp_path / "output").exists()                # nothing fetched, nothing written


def test_nread_waits_for_r110_and_for_the_persons_words(tmp_path, monkeypatch):
    perp, _, _ = planted(0.0, 2, "2026-08-03", "2026-10-01")
    bt, fetched, loads = _world(tmp_path, monkeypatch, perp, quotes_from=None)
    led = bt.READS.read_text()
    bt.READS.write_text(led.splitlines()[0] + "\n" + led.splitlines()[1] + "\n")                  # R106's row only
    with pytest.raises(SystemExit, match="read after R110"):
        tf.nread()
    bt.READS.write_text(led)
    monkeypatch.delenv("FT2_R121_HOLIDAYS_HK")
    with pytest.raises(SystemExit) as e:
        tf.nread()
    assert e.value.code == 3
    monkeypatch.setenv("FT2_R121_HOLIDAYS_HK", "none")
    monkeypatch.setattr(tf, "n_session_list", lambda: 1 / 0)                                      # the exchange does not answer: a stop, not a void
    with pytest.raises(SystemExit) as e:
        tf.nread()
    assert e.value.code == 3
    monkeypatch.setattr(tf, "n_session_list", lambda: pd.concat([pd.read_csv(tf.LIST121), _session(("KIAUSDT", "KR_EQUITY")).iloc[:1]], ignore_index=True))
    with pytest.raises(SystemExit) as e:
        tf.nread()
    assert e.value.code == 3 and not fetched and not loads and not (tf.R121 / "e_read.json").exists() and len(pd.read_csv(bt.READS)) == 2     # nothing fetched, no row: relaunched with the word


def test_nread_rehearsal_e_clears_then_c_confirms(tmp_path, monkeypatch, capsys):
    perp, _, _ = planted(0.5, 0, "2026-08-03", "2027-03-16")
    bt, fetched, loads = _world(tmp_path, monkeypatch, perp)
    tf.nread()
    out = capsys.readouterr().out
    marks = ["printed before any bar of theirs is fetched", "validity (2)", "half E, KR:", "the MDE, before M (half E)", "R121 half E READ", "half C, KR:", "the MDE, before M (half C)", "R121 half C READ"]
    assert [out.index(m) for m in marks] == sorted(out.index(m) for m in marks)
    assert "NOT nights (validity (3)): ['2026-09-23', '2026-09-24']" in out and "NOT nights (validity (3)): ['2026-09-30', '2026-10-01']" in out       # dropped and NAMED before M
    assert "KODEX200USDT (an index fund)" in out and "HK0700USDT (out when TENCENTUSDT is a cell)" in out
    e, c = json.loads((tf.R121 / "e_read.json").read_text()), json.loads((tf.R121 / "c_read.json").read_text())
    assert e["verdict"] == "CLEARS" and c["verdict"] == "CONFIRMED" and e["book"]["M_gross"] > 40 and c["book"]["M_gross"] > 40
    assert e["book"]["dates"] == 54 and e["book"]["positions"] == 2 * (52 + 52) and e["nights_planned"] == 104 and c["nights_planned"] == 94
    # C's bars are not loaded by E's run: its frame stops at the close of E's last exit bar, before C's first T0
    assert loads == [ts("2026-12-22 02:35"), ts("2027-03-16")] and e["frame_last_bar"] == "2026-12-22 02:30:00+00:00" and len(fetched) == 1
    assert "KODEX200USDT" not in fetched[0] and "CSOPSKHYNIX2LUSDT" not in fetched[0] and TWIN in fetched[0] and "TSMCUSDT" in fetched[0]
    ec, cc = pd.read_parquet(tf.R121 / "e_cells.parquet"), pd.read_parquet(tf.R121 / "c_cells.parquet")
    assert set(ec.symbol) == set(KR + HK) and (ec.half == "E").all() and (cc.half == "C").all() and ec.tx.max() == ts("2026-12-22 02:30") and cc.t0.min() >= ts("2026-12-22")
    last = ec[ec.day == date(2026, 12, 21)]
    assert last.half_x.notna().all() and last.legs.notna().all() and ec[ec.day == date(2026, 11, 18)].half_e.isna().all()      # 12-22 has no proxy row in E's frame: the quotes carry it
    d = e["described"]
    assert d["rows"]["KR"]["positions"] == 104 and d["rows"]["legs"]["priced_from_a_quote"] > 0 and d["rows"]["where_the_gross_is_made"]["positions_with_mids"] > 0
    w = d["rows"]["where_the_gross_is_made"]                                                      # the planted mid is the last CLOSED bar's close: the open's comeback shows five minutes on
    assert w["after"] > 30 and w["within_a_minute_of_it"] == 0.0 and abs(w["sum_from_mids"] - w["before_the_opening_minute"] - w["after"]) < 0.11
    assert "FT2_R121_HOLIDAYS_TW was not given" in d["side_markets"]["taiwan"] and "R110's until its read" in d["korea_with_the_fund"]
    led = pd.read_csv(bt.READS)
    assert list(led.registration) == ["R106", "R110", "R121"] and led.fold.iloc[2] == tf.FOLD121 and json.loads(led.params.iloc[2])["E"] == "CLEARS"      # ONE row
    with pytest.raises(SystemExit, match="is READ"):
        tf.nread()


def test_nread_c_is_not_read_when_e_does_not_clear(tmp_path, monkeypatch, capsys):
    perp, _, _ = planted(0.0, 1, "2026-08-03", "2026-12-23")
    bt, fetched, loads = _world(tmp_path, monkeypatch, perp)
    tf.nread()
    out = capsys.readouterr().out
    e = json.loads((tf.R121 / "e_read.json").read_text())
    assert e["verdict"] in ("NOT DETECTABLE", "UNDER THE BAR") and "C's gate is NOT READ and no return of C's nights is computed" in out
    assert loads == [ts("2026-12-22 02:35")] and not (tf.R121 / "c_read.json").exists() and not (tf.R121 / "c_cells.parquet").exists()
    assert list(pd.read_csv(bt.READS).registration) == ["R106", "R110", "R121"]
    with pytest.raises(SystemExit, match="E's line is"):                                           # a relaunch does not go on to C
        tf.nread()
    assert loads == [ts("2026-12-22 02:35")]


def test_nread_a_hole_voids_the_half_and_a_later_launch_reads_c_alone(tmp_path, monkeypatch, capsys):
    perp, _, _ = planted(0.5, 0, "2026-08-03", "2027-03-16")
    bt, fetched, loads = _world(tmp_path, monkeypatch, perp, quotes_from=None)                   # no recorder file: E's last exit legs have neither a quote nor a row
    with pytest.raises(SystemExit, match=r"VOID \(validity \(5\), half E\)"):
        tf.nread()
    assert not (tf.R121 / "e_read.json").exists() and list(pd.read_csv(bt.READS).registration) == ["R106", "R110"]       # void before M: no row, nothing read
    # E read in an earlier launch (its file and its row are there): this launch reads C alone
    tf.R121.mkdir(parents=True, exist_ok=True)
    (tf.R121 / "e_read.json").write_text(json.dumps({"verdict": "CLEARS"}))
    with pytest.raises(SystemExit, match="E is read once"):                                        # the file without the ledger's row: a person's to settle
        tf.nread()
    with open(bt.READS, "a") as f:
        f.write(f"2027-01-01 09:00 UTC,R121,{tf.FOLD121},tradfi_night_fade,{{}}\n")
    loads.clear()
    capsys.readouterr()
    tf.nread()
    out = capsys.readouterr().out
    assert "half E, KR:" not in out and json.loads((tf.R121 / "c_read.json").read_text())["verdict"] == "CONFIRMED" and loads == [ts("2027-03-16")]
    assert list(pd.read_csv(bt.READS).registration) == ["R106", "R110", "R121"] and json.loads((tf.R121 / "e_read.json").read_text()) == {"verdict": "CLEARS"}


def test_side_market_rows_and_the_fund_row_are_made():
    perp, _, _ = planted(0.5)
    ren = {"K0USDT": "T0USDT", "K1USDT": "T1USDT", "K2USDT": "T2USDT", "K3USDT": "T3USDT", "H1USDT": "C0USDT", "H2USDT": "C1USDT", "K4USDT": tf.KR_FUND}
    side = perp[perp.symbol.isin(ren)].assign(symbol=lambda d: d.symbol.map(ren))
    nm = pd.DataFrame({"symbol": ["T0USDT", "T1USDT", "T2USDT", "T3USDT", "C0USDT", "C1USDT"], "utype": ["TW_EQUITY"] * 4 + ["CN_EQUITY"] * 2, "out": ""})
    hol = {"TW_EQUITY": {date(2026, 10, 9)}, "CN_EQUITY": None}
    d = tf.n_side_rows("E", nm, side, hol, ts("2026-09-17"), ts("2026-11-01"))
    assert "FT2_R121_HOLIDAYS_CN was not given" in d["mainland_china_raw_fade"]
    tw = d["taiwan"]
    assert tw["positions"] == 2 * tw["nights"] and tw["cells"] == 4 * tw["nights"] and tw["nights"] > 15 and tw["M_fee"] == pytest.approx(tw["M_gross"] - 10, abs=0.11)
    d = tf.n_side_rows("E", nm, side, {"TW_EQUITY": None, "CN_EQUITY": set()}, ts("2026-09-17"), ts("2026-11-01"))
    cn = d["mainland_china_raw_fade"]
    assert cn["positions"] == cn["cells"] == 2 * cn["nights"] and cn["names"] == ["C0USDT", "C1USDT"]       # every cell faded: the raw move, no beta, no others
    assert tf.n_side_rows("C", nm, side, {"TW_EQUITY": set(), "CN_EQUITY": set()}, ts("2026-09-17"), ts("2026-11-01"))["taiwan"] == {"cells": 0}       # a half without nights
    nights = tf.n_nights("KR_EQUITY")
    nights = nights[nights.tx + tf.BAR <= perp.open_time.max()]
    r = tf.n_ewy_row(nights, KR[:4] + ["NOBARSUSDT"], perp, side[side.symbol == tf.KR_FUND])
    assert r["positions"] > 10 and r["nights"] <= len(nights) and r["M_gross_unhedged"] > 0 and r["M_fee_hedged"] < r["M_gross_hedged"]
