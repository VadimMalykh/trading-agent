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


LAST = {}


def _world(tmp_path, monkeypatch, perp, quotes_from=date(2026, 12, 14), now="2027-04-02 12:00"):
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
    LAST["e_fetched"] = []                                         # half E's own fetch (AMENDMENT 2): the archive to 12-21 and the last day's calls
    monkeypatch.setattr(tf, "n_fetch_e", lambda syms, start, root=None: LAST["e_fetched"].append(list(syms)) or {"totals": {"ok": len(syms)}, "the_calls_of_the_last_day": {"ok": 2 * len(syms)}, "per_name": {}})
    monkeypatch.setattr(tf, "_n_now", lambda: ts(now))             # the clock: R91's session by default; "2026-12-23 01:00" = the early read of E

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
    monkeypatch.setattr(tf, "_n_now", lambda: ts("2026-12-22 23:00"))                             # AMENDMENT 2 (i): not before the recorder's file of 12-22 is closed
    for step in (tf.ncheck, tf.nread):
        with pytest.raises(SystemExit, match="on or after 2026-12-23 00:30"):
            step()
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
    with pytest.raises(SystemExit, match="comes BEFORE the read"):                                # AMENDMENT 2 (iv): no check, no read
        tf.nread()
    assert not loads and not LAST["e_fetched"]
    tf.ncheck()
    chk_out = capsys.readouterr().out
    chk = json.loads((tf.R121 / "e_check.json").read_text())
    assert chk["pass"] and chk["gate_dates"] == 54 and chk["positions"] == 2 * (52 + 52) and chk["frame_last_bar"] == "2026-12-22 02:30:00+00:00" and chk["funding_last_stamp"] <= "2026-12-22 02:35"
    assert chk["last_night"] == "2026-12-21" and chk["last_nights_legs_from_a_quote"] == chk["last_nights_legs"] == 8 and chk["positions_failing_the_funding_clause"] == 0
    text = chk_out + (tf.R121 / "e_check.json").read_text()
    assert not any(k in text for k in ("M_gross", "M_net", "M_fee", "net of", "bps a position", "se_n", "u_net", "the MDE"))      # counts only: no return, no label, no mean
    assert loads == [ts("2026-12-22 02:35")] and not (tf.R121 / "e_read.json").exists() and len(pd.read_csv(bt.READS)) == 2 and not fetched
    loads.clear()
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
    assert loads == [ts("2026-12-22 02:35"), ts("2027-03-16")] and e["frame_last_bar"] == "2026-12-22 02:30:00+00:00" and len(fetched) == 1 and len(LAST["e_fetched"]) == 2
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
    tf.ncheck()
    loads.clear()
    capsys.readouterr()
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
    tf.ncheck()                                                                                    # the check says so first: 12-22 has no proxy row, the last exit legs need a quote
    chk = json.loads((tf.R121 / "e_check.json").read_text())
    assert chk["pass"] is False and chk["positions_without_a_cost_row_or_quotes"] == 4 and chk["last_nights_legs_from_a_quote"] == 0
    with pytest.raises(SystemExit, match="did not pass"):
        tf.nread()
    (tf.R121 / "e_check.json").write_text(json.dumps({**chk, "pass": True}))                      # even past the check the read's own line holds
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


def test_e_is_read_early_and_alone_and_c_stays_aprils(tmp_path, monkeypatch, capsys):
    """AMENDMENTS 1 and 2: on 2026-12-23 half E is read in a session of its own — no R110 row, its own fetch, nothing of C loaded or
    fetched — and a relaunch before April cannot go on to C."""
    perp, _, _ = planted(0.5, 0, "2026-08-03", "2027-03-16")
    bt, fetched, loads = _world(tmp_path, monkeypatch, perp, now="2026-12-23 01:00")
    led = bt.READS.read_text()
    bt.READS.write_text(led.splitlines()[0] + "\n" + led.splitlines()[1] + "\n")                  # December: R106's planted row only, no R110
    tf.ncheck()
    loads.clear()
    capsys.readouterr()
    tf.nread()
    out = capsys.readouterr().out
    e = json.loads((tf.R121 / "e_read.json").read_text())
    assert "stages ['E']" in out and e["verdict"] == "CLEARS" and "C is read in R91's session" in out and "half C" not in out
    assert loads == [ts("2026-12-22 02:35")] and not fetched and not (tf.R121 / "c_read.json").exists() and not (tf.R121 / "c_cells.parquet").exists()
    assert "AMENDMENT 1 (e)" in e["described"]["korea_with_the_fund"] and e["read_at"] == "2026-12-23 01:00 UTC"
    assert list(pd.read_csv(bt.READS).registration) == ["R106", "R121"] and json.loads(pd.read_csv(bt.READS).params.iloc[1])["E"] == "CLEARS"
    with pytest.raises(SystemExit, match="half E is READ"):                                        # the check belongs before the read
        tf.ncheck()
    with pytest.raises(SystemExit, match="read after R110"):                                       # C: R91's session, after R110 (`f6._after` is the planted world's)
        tf.nread()
    assert loads == [ts("2026-12-22 02:35")] and not fetched


def test_the_last_days_calls_and_the_cut(tmp_path, monkeypatch):
    ms = lambda t: int(ts(t).value // 10**6)
    asked = []

    def get(url):
        asked.append(url)
        if "BADUSDT" in url:
            raise OSError("no answer")
        if "klines" in url:
            return json.dumps([[ms("2026-12-22 00:00") + 300_000 * i, "10", "11", "9", str(10 + i), "5", ms("2026-12-22 00:00") + 300_000 * (i + 1) - 1, "50", 3, "1", "1", "0"] for i in range(31)]).encode()
        return json.dumps([{"symbol": "X", "fundingTime": ms("2026-12-21 16:00") + 2, "fundingRate": "0.0001", "markPrice": "1"},
                           {"symbol": "X", "fundingTime": ms("2026-12-22 00:00"), "fundingRate": "0.0002", "markPrice": "1"}]).encode()

    tot = tf.n_fetch_rest(["AAAUSDT", "BADUSDT"], tmp_path, get)
    assert tot == {"ok": 2, "skip": 0, "err": 2} and not list((tmp_path / "klinesRest").glob("BAD*")) and not list((tmp_path / "fundingRest").glob("BAD*"))
    assert f"endTime={ms('2026-12-22 02:30')}" in asked[0] and f"startTime={ms('2026-12-22 00:00')}" in asked[0]          # the last bar asked for opens 02:30
    assert f"startTime={ms('2026-12-01')}&endTime={ms('2026-12-22 02:35')}" in asked[1]
    assert tf.n_fetch_rest(["AAAUSDT"], tmp_path, get) == {"ok": 0, "skip": 2, "err": 0}

    def late(url):                                                                                 # a row past the cut is an error, and no file
        return json.dumps([[ms("2026-12-22 02:35"), "1", "1", "1", "1", "1", 0, "1"]] if "klines" in url else [{"fundingTime": ms("2026-12-22 04:00"), "fundingRate": "0.1"}]).encode()
    assert tf.n_fetch_rest(["CCCUSDT"], tmp_path, late) == {"ok": 0, "skip": 0, "err": 2} and not list((tmp_path / "klinesRest").glob("CCC*"))
    arch = pd.DataFrame({"symbol": "AAAUSDT", "open_time": pd.date_range("2026-12-21 23:00", "2026-12-22 00:10", freq="5min", tz="UTC"), "high": 1.0, "low": 1.0, "close": 7.0,
                         "volume": 1.0, "quote_volume": 7.0})
    monkeypatch.setattr(tf, "_load_f6", lambda symbols, end, root=None: arch[arch.open_time < end])
    p = tf.n_load_e(["AAAUSDT"], ts("2026-12-22 02:35"), tmp_path)
    assert p.open_time.max() == ts("2026-12-22 02:30") and p.open_time.is_unique and len(p) == 12 + 31 and float(p.close[p.open_time == ts("2026-12-22 00:05")].iloc[0]) == 11.0   # a bar once: the call's
    assert tf.n_load_e(["AAAUSDT"], ts("2026-12-22 01:05"), tmp_path).open_time.max() == ts("2026-12-22 01:00")
    monkeypatch.setattr(tf, "_load_f6_funding", lambda symbols, end, root=None: pd.DataFrame({"symbol": ["AAAUSDT"] * 2, "ts": [ts("2026-11-30 16:00"), ts("2026-12-22 08:00")], "rate": [0.0003, 0.9]}))
    f = tf.n_funding_e(["AAAUSDT"], ts("2026-12-22 02:35"), tmp_path)
    assert list(f.ts) == [ts("2026-11-30 16:00"), ts("2026-12-21 16:00"), ts("2026-12-22 00:00")] and list(f.rate) == [0.0003, 0.0001, 0.0002]      # nothing stamped after the cut
    seen = {}
    from ft2 import archive
    monkeypatch.setattr(archive, "fetch_monthly", lambda kind, s, sub="", months=None, root=None: seen.setdefault(kind, months) and {"ok": 1})
    monkeypatch.setattr(archive, "fetch_daily", lambda kind, s, a, b, sub="", root=None: seen.setdefault("days", (a, b)) and {"ok": 1})
    monkeypatch.setattr(tf, "n_fetch_rest", lambda symbols, root=None, get=None: {"ok": 2, "skip": 0, "err": 0})
    rep = tf.n_fetch_e(["AAAUSDT"], ts("2026-09-17"), tmp_path)
    assert seen["klines"] == ["2026-08", "2026-09", "2026-10", "2026-11"] and seen["fundingRate"] == ["2026-09", "2026-10", "2026-11"] and seen["days"] == (date(2026, 12, 1), date(2026, 12, 21))
    assert rep["the_calls_of_the_last_day"]["ok"] == 2
    monkeypatch.setattr(tf, "n_fetch_rest", lambda symbols, root=None, get=None: {"ok": 0, "skip": 0, "err": 1})
    with pytest.raises(SystemExit) as e:
        tf.n_fetch_e(["AAAUSDT"], ts("2026-09-17"), tmp_path)
    assert e.value.code == 2


def test_the_amended_funding_clause():
    idx = pd.DatetimeIndex(pd.date_range("2026-12-20 00:00", "2026-12-22 00:00", freq="8h", tz="UTC"))       # the frame ends with the last exit bar: no stamp after it
    a, z = ts("2026-12-21 22:05"), ts("2026-12-22 01:05")
    assert tf.n_fund_ok(idx, a, z)                                                                 # 00:00 is due inside the hold and is there
    assert not tf.n_fund_ok(idx[:-1], a, z)                                                        # … and missing: a hole, never zero
    assert tf.n_fund_ok(idx, ts("2026-12-21 16:05"), ts("2026-12-21 19:05"))                       # none due inside
    assert not tf.n_fund_ok(idx, ts("2026-12-22 09:05"), ts("2026-12-22 10:05"))                   # the last stamp is more than an interval before the entry
    assert not tf.n_fund_ok(idx[:1], a, z) and not tf.n_fund_ok(idx[:0], a, z)                     # no interval can be read from one stamp
    four = pd.DatetimeIndex(pd.date_range("2026-12-21 00:00", "2026-12-22 00:00", freq="4h", tz="UTC"))
    assert tf.n_fund_ok(four, a, z) and not tf.n_fund_ok(four.delete(-1), a, z)
    hourly = pd.DatetimeIndex(pd.date_range("2026-12-21 00:00", "2026-12-22 01:00", freq="1h", tz="UTC"))
    assert tf.n_fund_ok(hourly, a, z) and not tf.n_fund_ok(hourly.delete(-2), a, z)                # every due stamp of the hold, not only the first


# ---------------------------------------------------------------------------------------------------------------- AMENDMENT 3 (2026-12-23)
def _a3_world(tmp_path, monkeypatch, answer=True):
    """Half E's early session with two funding oddities planted on the Korean names: on the evening of 2026-10-13 the exchange settles
    HOURLY (17:00 … 23:00) and goes back to its 8 hours — the frame has every stamp —, and the frame LACKS the settlement of 2026-10-21
    00:00 that the exchange made. `archive._get` is the exchange: it answers `fundingRate` from its own table, or not at all."""
    from urllib.parse import parse_qs, urlparse
    from ft2 import archive
    perp, _, _ = planted(0.5, 0, "2026-08-03", "2027-03-16")
    bt, fetched, loads = _world(tmp_path, monkeypatch, perp, now="2026-12-23 05:00")
    led = bt.READS.read_text().splitlines()
    bt.READS.write_text(led[0] + "\n" + led[1] + "\n")
    grid = pd.date_range("2026-08-03", "2027-03-16", freq="8h", tz="UTC")
    hourly = pd.date_range("2026-10-13 17:00", "2026-10-13 23:00", freq="1h", tz="UTC")
    exch = pd.concat([pd.DataFrame({"symbol": s, "ts": grid.union(hourly) if s in KR else grid, "rate": 0.0001}) for s in KR + HK + [TWIN]], ignore_index=True)
    frame = exch[~(exch.symbol.isin(KR) & (exch.ts == ts("2026-10-21 00:00")))].reset_index(drop=True)
    monkeypatch.setattr(tf, "_load_f6_funding", lambda symbols, end, root=None: frame)
    asked = []

    def get(url):
        q = parse_qs(urlparse(url).query)
        asked.append((q["symbol"][0], int(q["startTime"][0]), int(q["endTime"][0])))
        if not answer:
            raise OSError("the exchange does not answer")
        ms = exch.ts.astype("int64") // 10**6
        k = exch[(exch.symbol == q["symbol"][0]) & (ms >= int(q["startTime"][0])) & (ms <= int(q["endTime"][0]))]
        return json.dumps([{"symbol": s, "fundingTime": int(t.value // 10**6) + 2, "fundingRate": "0.00010000", "markPrice": "1"} for s, t in zip(k.symbol, k.ts)])

    monkeypatch.setattr(archive, "_get", get)
    return bt, asked


def test_amendment_3_a_changed_interval_stands_and_a_real_hole_is_merged(tmp_path, monkeypatch, capsys):
    bt, asked = _a3_world(tmp_path, monkeypatch)
    tf.ncheck()
    out = capsys.readouterr().out
    chk = json.loads((tf.R121 / "e_check.json").read_text())
    a3 = chk["funding_amendment_3"]
    assert chk["pass"] is True and chk["positions_failing_the_funding_clause"] == 0 and a3["still_failing"] == []
    assert a3["failing_before_the_call"] == len(a3["standing_an_interval_changed"]) + len(a3["merged_stamps"]) == len(asked) >= 2
    assert a3["standing_an_interval_changed"] and all(x.endswith("2026-10-13") and x.split("USDT")[0] + "USDT" in KR for x in a3["standing_an_interval_changed"])
    assert a3["merged_stamps"] and all(x.endswith("2026-10-20") for x in a3["merged_stamps"])
    for row in a3["positions"]:                                                                    # each position is printed with the call's stamps; no return in the record
        assert row["position"] in out and set(row) <= {"position", "entry", "exit", "why", "the_calls_stamps", "the_frames_stamps_inside_the_hold", "the_calls_stamps_inside_the_hold",
                                                        "merged", "in_the_frame_and_not_in_the_call", "the_calls_stamps_before_the_entry_the_frame_lacks_not_merged"}
        if row["position"].endswith("2026-10-13"):                                                 # the hourly evening: 23:00 and 00:00 inside the hold, none at 01:00 — and none is missing
            assert row["the_calls_stamps_inside_the_hold"] == row["the_frames_stamps_inside_the_hold"] == ["2026-10-13 23:00:00", "2026-10-14 00:00:00"] and row["merged"] == []
        else:
            assert row["merged"] == ["2026-10-21 00:00:00"] and row["the_frames_stamps_inside_the_hold"] == []
    assert all(e - s == (27 * 3600) * 1000 for _, s, e in asked)                                   # 24 h before the entry → the hold's end
    assert "M_net" not in out and "net of all" not in out                                         # the check stays label-free
    n = len(asked)
    tf.nread()                                                                                     # the read: the same path, the calls read from their files — not asked again
    assert len(asked) == n and len(list((tf.RAW121 / "fundingCall3").glob("*.json"))) == n
    e = json.loads((tf.R121 / "e_read.json").read_text())
    assert e["verdict"] == "CLEARS" and e["funding_amendment_3"]["standing_an_interval_changed"] == a3["standing_an_interval_changed"]
    c = pd.read_parquet(tf.R121 / "e_cells.parquet")
    pos = c[c.side != 0]
    assert pos.fund_ok.all() and int(pos.fund_a3.sum()) == len(a3["standing_an_interval_changed"]) + len(a3["merged_stamps"])
    hole = pos[(pos.day == date(2026, 10, 20)) & pos.symbol.isin(KR)]
    assert len(hole) and (hole.nset == 1).all() and hole.fund.to_numpy() == pytest.approx(1.0)     # the merged settlement is priced — never zero
    hour = pos[(pos.day == date(2026, 10, 13)) & pos.symbol.isin(KR)]
    assert len(hour) and (hour.nset == 2).all() and hour.fund.to_numpy() == pytest.approx(2.0)     # the hourly evening: the settlements that exist


def test_amendment_3_a_call_that_does_not_answer_stops_and_reads_nothing(tmp_path, monkeypatch, capsys):
    bt, asked = _a3_world(tmp_path, monkeypatch, answer=False)
    with pytest.raises(SystemExit) as e:
        tf.ncheck()
    out = capsys.readouterr().out
    assert e.value.code == 3 and "STOPPED before any return is computed" in out and len(asked) == 1
    assert not (tf.R121 / "e_check.json").exists() and not (tf.RAW121 / "fundingCall3").exists()  # never an empty file, never a pass
    with pytest.raises(SystemExit, match="did not pass"):
        tf.nread()
    assert not (tf.R121 / "e_read.json").exists() and list(pd.read_csv(bt.READS).registration) == ["R106"]


def test_amendment_3_what_still_fails_and_the_calls_window(tmp_path):
    hours = pd.date_range("2026-12-20 00:00", "2026-12-22 00:00", freq="4h", tz="UTC")
    a, z = ts("2026-12-21 22:05"), ts("2026-12-22 01:05")
    cell = lambda s, t1, tx: {"symbol": s, "day": date(2026, 12, 21), "t1": t1, "tx": tx, "gate": True, "side": 1, "fund_ok": False}      # noqa: E731
    c = pd.DataFrame([cell("ONEUSDT", a - tf.BAR, z - tf.BAR), cell("EXTRAUSDT", a - tf.BAR, z - tf.BAR), cell("LATEUSDT", a - tf.BAR, ts("2026-12-22 05:00")),
                      {**cell("NOSIDEUSDT", a - tf.BAR, z - tf.BAR), "side": 0}])
    fund = pd.concat([pd.DataFrame({"symbol": "ONEUSDT", "ts": hours[:1], "rate": 0.0}),          # one stamp: no interval — the first half, unchanged; not asked
                      pd.DataFrame({"symbol": "EXTRAUSDT", "ts": hours, "rate": 0.0}), pd.DataFrame({"symbol": "LATEUSDT", "ts": hours, "rate": 0.0})], ignore_index=True)
    urls = []

    def get(url):
        urls.append(url)
        lo, hi = (int(url.split(k + "=")[1].split("&")[0]) for k in ("startTime", "endTime"))
        return json.dumps([{"fundingTime": int(t.value // 10**6), "fundingRate": "0"} for t in hours[:-1] if lo <= t.value // 10**6 <= hi])      # the exchange has no 12-22 00:00 row: the frame's is not its
    c2, fund2, rec = tf.n_fund3(c, None, fund, {}, root=tmp_path, get=get)
    assert "ONEUSDT 2026-12-21" in rec["still_failing"] and "EXTRAUSDT 2026-12-21" in rec["still_failing"] and rec["failing_before_the_call"] == 3
    assert not c2.fund_ok[c2.symbol.isin(["ONEUSDT", "EXTRAUSDT", "NOSIDEUSDT"])].any() and len(fund2) == len(fund)
    assert len(urls) == 2 and all("ONEUSDT" not in u and "NOSIDEUSDT" not in u for u in urls)      # a cell without a side, and a failed first half, are not asked about
    late = [u for u in urls if "LATEUSDT" in u][0]
    ms = lambda t: int(t.value // 10**6)                                                           # noqa: E731
    assert f"startTime={ms(a - pd.Timedelta(hours=24))}&endTime={ms(tf.E121_STOP)}" in late        # never past 2026-12-22 02:35 UTC, whatever the hold
    with pytest.raises(AssertionError, match="not the window's"):                                  # a row outside the window is an error, and no file is kept
        tf.n_fund3_call("WIDEUSDT", a, z, tmp_path, lambda u: json.dumps([{"fundingTime": ms(z) + 1, "fundingRate": "0"}]))
    assert not (tmp_path / "fundingCall3" / "WIDEUSDT-20261221_2205.json").exists() and (tmp_path / "fundingCall3" / "EXTRAUSDT-20261221_2205.json").exists()
