"""DH4's arithmetic (`ft2/hedgebuy.py`) on planted series only: the book's day between the two 00:05 stamps; the basket over every name with
both prices and the day's own block; the hedges; the funding a long pays inside the book's day (a name without a settlement is absent, not
zero); the cost days merged as `backtest.load_costs` merges them; drift, tracking sd and the two ratios by hand; validity first and ONE run.
No market file."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from ft2 import __main__ as cli, allbook as ab, hedgebuy as hg

T0 = pd.Timestamp("2024-03-01", tz="UTC")


def closes(names, days, paths):
    """5m closes at the 00:05 stamps only (the measurement reads nothing else): paths[name] = the daily levels."""
    idx = pd.date_range(T0, periods=days, freq="D") + hg.STAMP
    return pd.DataFrame({n: paths[n] for n in names}, index=idx)


def test_constants():
    assert hg.TWELVE == cli.PAIRS
    assert hg.FEE_RT == 10.0 and hg.CHARGED == ab.HEDGE_BPS == 4.0
    S = hg.spans()
    assert list(S) == ["pre", "f12", "f34", "f5"] and S["f5"][1] == hg.END_ALL == pd.Timestamp("2026-09-15", tz="UTC")
    assert S["f12"] == (pd.Timestamp("2023-05-03", tz="UTC"), pd.Timestamp("2024-09-01", tz="UTC"))
    assert all(S[a][1] <= S[b][0] for a, b in zip(["pre", "f12", "f34"], ["f12", "f34", "f5"]))


def test_day_returns_are_the_books_two_stamps():
    c = closes(["A", "B"], 4, {"A": [100, 110, 99, 99], "B": [50, np.nan, 60, 66]})
    c.loc[T0 + pd.Timedelta(hours=12)] = [1e9, 1e9]                      # a bar inside the day is not read
    R = hg.day_returns(c.sort_index(), T0, T0 + pd.Timedelta(days=4))
    assert list(R.index) == list(pd.date_range(T0, periods=4, freq="D"))
    np.testing.assert_allclose(R["A"].to_numpy(), [0.10, -0.10, 0.0, np.nan])
    np.testing.assert_allclose(R["B"].to_numpy(), [np.nan, np.nan, 0.10, np.nan])   # either stamp absent → absent; the last day has no exit


def test_basket_block_and_hedges():
    names = [f"N{i}" for i in range(8)]
    days = pd.date_range(T0, periods=3, freq="D")
    R = pd.DataFrame(np.arange(24, dtype=float).reshape(3, 8) / 100, index=days, columns=names)
    R.iloc[0, 0] = np.nan
    assert hg._mean(R).iloc[0] == pytest.approx(np.mean(np.arange(1, 8)) / 100) and np.isnan(hg._mean(R.iloc[:, :4]).iloc[0])   # under five names: no basket
    L = pd.DataFrame({"block": [T0 - pd.Timedelta(days=5)] * 5 + [T0 + pd.Timedelta(days=2)] * 5, "symbol": names[:5] + names[3:]})
    m = hg.block_mask(L, days, names)
    assert list(m.iloc[0]) == [True] * 5 + [False] * 3 and list(m.iloc[1]) == list(m.iloc[0]) and list(m.iloc[2]) == [False] * 3 + [True] * 5
    assert not hg.block_mask(L, pd.DatetimeIndex([T0 - pd.Timedelta(days=9)]), names).any().any()                       # before the first block: nobody
    R12 = pd.DataFrame(0.01, index=days, columns=hg.TWELVE)
    R12["BTCUSDT"], R12["ETHUSDT"] = [0.02, 0.04, 0.06], [0.04, np.nan, 0.00]
    R12.iloc[2, 4:] = np.nan                                                                                            # four names left on the last day
    H = hg.hedge_returns(R12)
    np.testing.assert_allclose(H["BTC"], [0.02, 0.04, 0.06])
    np.testing.assert_allclose(H["BTC+ETH"], [0.03, np.nan, 0.03])
    np.testing.assert_allclose(H["T12"], [(0.02 + 0.04 + 0.10) / 12, (0.04 + 0.10) / 11, np.nan])


def test_funding_falls_in_the_books_day_and_a_hole_is_absent():
    days = pd.date_range(T0, periods=2, freq="D")
    ev = lambda s, t, r: {"symbol": s, "ts": pd.Timestamp(t, tz="UTC"), "rate": r}     # noqa: E731
    fund = pd.DataFrame([ev("A", "2024-03-01 00:00", 9e-4),      # before the entry stamp: the day before's
                         ev("A", "2024-03-01 08:00", 1e-4), ev("A", "2024-03-01 16:00", 2e-4), ev("A", "2024-03-02 00:00", 3e-4),
                         ev("A", "2024-03-02 00:05", 5e-4),      # AT the exit stamp: still the first day's
                         ev("A", "2024-03-02 08:00", 1e-4), ev("X", "2024-03-01 08:00", 7e-4)])
    F = hg.funding_days(fund, days, ["A", "B"])
    np.testing.assert_allclose(F["A"].to_numpy(), [11.0, 1.0])
    assert F["B"].isna().all() and list(F.columns) == ["A", "B"]


def test_cost_rows_merge_as_load_costs_does(tmp_path, monkeypatch):
    day = lambda s: pd.Timestamp(s, tz="UTC")                                           # noqa: E731
    row = lambda s, d, sp: {"symbol": s, "day": day(d), "spread_cal_bps": sp, "imp_10000": sp / 10}   # noqa: E731
    pd.DataFrame([row("BTCUSDT", "2022-12-31", 9.0), row("BTCUSDT", "2023-01-02", 1.0), row("BTCUSDT", "2024-01-05", 2.0)]).to_parquet(tmp_path / "d.parquet")
    pd.DataFrame([row("BTCUSDT", "2022-12-31", 0.5), row("BTCUSDT", "2023-01-02", 7.0)]).to_parquet(tmp_path / "p.parquet")
    pd.DataFrame([row("BTCUSDT", "2024-01-05", 99.0), row("AAAUSDT", "2024-01-05", 6.0), row("AAAUSDT", "2024-02-01", 8.0), row("ZZZUSDT", "2024-01-05", 3.0)]).to_parquet(tmp_path / "w.parquet")
    for k, f in (("DAILY", "d"), ("DAILY_PRE", "p"), ("DAILY_WIDE", "w")):
        monkeypatch.setattr(hg, k, tmp_path / f"{f}.parquet")
    c = hg.cost_rows(["BTCUSDT", "AAAUSDT"], day("2024-02-01")).sort_values(["symbol", "day"]).reset_index(drop=True)
    assert list(zip(c["symbol"], c["spread_cal_bps"])) == [("AAAUSDT", 6.0), ("BTCUSDT", 0.5), ("BTCUSDT", 1.0), ("BTCUSDT", 2.0)]   # the proxy before the tape, the wide file only for names without a row, nothing at the end
    S = hg.cost_days(c, pd.DatetimeIndex([day("2024-01-05"), day("2024-01-06")]), ["AAAUSDT", "BTCUSDT"])
    np.testing.assert_allclose(S.to_numpy(), [[6.0, 2.0], [np.nan, np.nan]])


def test_measure_by_hand_and_the_known_ratio():
    rng = np.random.default_rng(4)
    days = pd.date_range(T0, periods=200, freq="D")
    h = pd.Series(rng.normal(0.001, 0.02, 200), index=days)
    b = 0.5 * h + 0.0003                                                               # the basket moves half as much, and 3 bps a day by itself
    m = hg.measure(b, h)
    assert m["days"] == 200 and m["beta_ols"] == pytest.approx(0.5) and m["corr"] == pytest.approx(1.0)
    assert m["drift"] == pytest.approx(float((h - b).mean() * 1e4)) and m["track_sd"] == pytest.approx(float((0.5 * h).std(ddof=1) * 1e4))
    assert m["track_sd_ols"] == pytest.approx(0.0, abs=1e-9) and m["drift_ols"] == pytest.approx(-3.0)
    k = hg.known_beta(b.to_numpy(), h.to_numpy())
    assert (k[:hg.BETA_MIN] == 1.0).all() and np.allclose(k[hg.BETA_MIN:], 0.5)        # 1 until thirty days exist, then the slope of the days BEFORE
    b2 = b.copy()
    b2.iloc[150:] = 2.0 * h.iloc[150:]                                                 # the relation changes at day 150: the ratio at 150 does not know it yet
    k2 = hg.known_beta(b2.to_numpy(), h.to_numpy())
    assert k2[150] == pytest.approx(0.5) and k2[199] > 0.9
    mk = hg.measure(b, h, pd.Series(k, index=days))
    assert mk["track_sd_known"] < m["track_sd"] and hg.measure(b.iloc[:10], h.iloc[:10]) == {"days": 10}
    gap = h.copy()
    gap.iloc[::2] = np.nan
    assert hg.measure(b, gap)["days"] == 100


def planted(monkeypatch, tmp_path, btc_gap=False, late_bar=False):
    """Four short samples on planted loaders: a list of eight names in two blocks, the twelve, funding three times a day, flat costs."""
    names = [f"N{i}USDT" for i in range(8)]
    S = {s: (T0 + pd.Timedelta(days=100 * i), T0 + pd.Timedelta(days=100 * i + 40)) for i, s in enumerate(hg.SAMPLES)}
    monkeypatch.setattr(hg, "spans", lambda: S)
    monkeypatch.setattr(hg, "OUT", tmp_path / "out")
    monkeypatch.setattr(hg, "END_ALL", T0 + pd.Timedelta(days=400))
    lists = {}
    for s in hg.SAMPLES:
        L = pd.DataFrame({"block": [S[s][0].date()] * 6 + [(S[s][0] + pd.Timedelta(days=30)).date()] * 6, "symbol": names[:6] + names[2:], "liq_musd": 1.0})
        f = tmp_path / f"{s}.csv"
        L.to_csv(f, index=False)
        lists[s] = (f, hashlib.md5(f.read_bytes()).hexdigest())
    monkeypatch.setattr(hg, "LISTS", lists)

    def panel(symbols, end, start):
        rng = np.random.default_rng(len(symbols) + int(start.value % 97))
        idx = pd.date_range(start + hg.STAMP, end + (hg.STAMP if late_bar else pd.Timedelta(0)), freq="5min")
        px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.0005, (len(idx), len(symbols))), axis=0)), index=idx, columns=symbols)
        if btc_gap and "BTCUSDT" in symbols:
            px.loc[start + pd.Timedelta(days=3) + hg.STAMP, "BTCUSDT"] = np.nan
        return {"close": px}

    def load(slice_, columns=None, symbols=None):
        ts_ = pd.date_range(T0, T0 + pd.Timedelta(days=400), freq="8h")
        return pd.DataFrame([{"symbol": s, "ts": t, "rate": 1e-4} for s in symbols if s != "N7USDT" for t in ts_])

    monkeypatch.setattr(hg.ceiling, "panel", panel)
    monkeypatch.setattr(hg.data, "load", load)
    monkeypatch.setattr(hg, "cost_rows", lambda names_, end: pd.DataFrame([{"symbol": s, "day": d, "spread_cal_bps": 1.0 if s in hg.TWELVE else 6.0, "imp_10000": 0.25}
                                                                            for s in names_ for d in pd.date_range(T0, end - pd.Timedelta(days=1), freq="D")]))
    return names, S


def test_run_once_tables_by_hand(monkeypatch, tmp_path, capsys):
    names, S = planted(monkeypatch, tmp_path)
    md = hg.run()
    out = tmp_path / "out"
    v = json.loads((out / "validity.json").read_text())
    assert v["status"] == "PASS" and [x["measured_days"] for x in v["samples"]] == [39] * 4 and all(x["span_days"] == 40 for x in v["samples"])
    D = pd.read_parquet(out / "days.parquet")
    assert len(D) == 156 and (D["names"] == 8).all() and (D["names60"] == 6).all()
    assert np.allclose(D["fund_BTC"], 3.0) and np.allclose(D["fund_B"], 3.0) and np.allclose(D["fund_cover_B"], 7 / 8)   # N7 has no funding row: absent, not zero
    assert np.allclose(D["cost_B"], 16.0) and np.allclose(D["cost_B60"], 16.0) and np.allclose(D["cost_BTC"], 11.0) and np.allclose(D["cost_BTC_10k"], 11.5)
    bs = pd.read_csv(out / "by_sample.csv")
    assert len(bs) == 16 and set(bs["hedge"]) == set(hg.HEDGES) and (bs["days"] == 39).all()
    r = bs[(bs["sample"] == "F1+F2") & (bs["hedge"] == "BTC")].iloc[0]
    g = D[D["sample"] == "F1+F2"]
    assert r["drift"] == pytest.approx(float(((g["BTC"] - g["B"]) * 1e4).mean())) and r["track_sd"] == pytest.approx(float(((g["BTC"] - g["B"]) * 1e4).std(ddof=1)))
    assert r["cost_H_rt"] == pytest.approx(11.0) and r["cost_B_rt"] == pytest.approx(16.0) and r["fund_H"] == pytest.approx(3.0)
    assert "## By calendar year" in md and (out / "by_year.csv").exists() and (out / "all_days.csv").exists()
    with pytest.raises(SystemExit, match="measured once"):
        hg.run()


@pytest.mark.parametrize("fault", ["btc_gap", "late_bar", "md5"])
def test_a_validity_failure_prints_no_number(monkeypatch, tmp_path, capsys, fault):
    planted(monkeypatch, tmp_path, btc_gap=fault == "btc_gap", late_bar=fault == "late_bar")
    if fault == "md5":
        monkeypatch.setattr(hg, "LISTS", {**hg.LISTS, "f34": (hg.LISTS["f34"][0], "0" * 32)})
    with pytest.raises(SystemExit) as e:
        hg.run()
    out = tmp_path / "out"
    assert e.value.code == 2 and json.loads((out / "validity.json").read_text())["status"] == "FAIL"
    assert not (out / "read.md").exists() and not (out / "days.parquet").exists() and "DRIFT" not in capsys.readouterr().out


# ---- DU1: the split of the basket's outside names and the one re-pricing of the saved positions' hedge leg (planted only) ----------------
def test_group_masks_by_hand():
    names = ["A", "B", "C", "D", "E"]
    b0, b1, b2 = (T0 + pd.Timedelta(days=30 * i) for i in range(3))
    L = pd.DataFrame({"block": [b0, b0, b1, b1, b2, b2, b2], "symbol": ["A", "B", "B", "C", "A", "D", "C"]})     # E is never a member
    days = pd.DatetimeIndex([b0 - pd.Timedelta(days=1), b0, b1 + pd.Timedelta(days=3), b2])
    G = hg.group_masks(L, days, names)
    assert not any(G[k].iloc[0].any() for k in G)                                                               # before the first block: nobody
    assert list(G["IN"].iloc[1]) == [True, True, False, False, False] and list(G["NOT YET"].iloc[1]) == [False, False, True, True, False]
    assert list(G["IN"].iloc[2]) == [False, True, True, False, False]
    assert list(G["RETURNS"].iloc[2]) == [True, False, False, False, False] and list(G["NOT YET"].iloc[2]) == [False, False, False, True, False]
    assert list(G["GONE"].iloc[3]) == [False, True, False, False, False] and not G["RETURNS"].iloc[3].any() and not G["NOT YET"].iloc[3].any()
    assert (G["PAST"] == (G["RETURNS"] | G["GONE"])).all().all() and not (G["IN"] & (G["PAST"] | G["NOT YET"])).any().any()
    assert (G["IN"].to_numpy() == hg.block_mask(L, days, names).to_numpy()).all() and not G["NOT YET"]["E"].any()


def test_split_contributions_add_up_to_the_gap():
    names = [f"N{i}" for i in range(10)]                                                                        # the panel holds the list's names and no other
    rng = np.random.default_rng(3)
    days = 60
    c = closes(names, days + 1, {n: 100 * np.exp(np.cumsum(rng.normal(0, 0.02, days + 1))) for n in names})
    L = pd.DataFrame({"block": [T0] * 6 + [T0 + pd.Timedelta(days=30)] * 6, "symbol": names[:6] + names[4:10]})
    D = hg.split_days("pre", L, c, T0, T0 + pd.Timedelta(days=days))
    assert len(D) == 60 and (D["n_IN"] == 6).all()
    np.testing.assert_allclose(D["c_NOT YET"] + D["c_PAST"], D["B"] - D["B60"], atol=1e-12)
    np.testing.assert_allclose(D["c_RETURNS"] + D["c_GONE"], D["c_PAST"], atol=1e-12)
    first, second = D.iloc[0], D.iloc[45]
    assert (first["n_NOT YET"], first["n_PAST"]) == (4, 0) and (second["n_NOT YET"], second["n_PAST"], second["n_GONE"]) == (0, 4, 4)
    R = hg.day_returns(c, T0, T0 + pd.Timedelta(days=days))
    assert np.isnan(first["d_NOT YET"]) and D["d_PAST"].iloc[:30].isna().all()                                   # under five names: no mean
    assert first["c_NOT YET"] == pytest.approx(float((R.iloc[0][names[6:10]] - R.iloc[0][names[:6]].mean()).sum() / 10))
    assert second["d_KNOWN"] == pytest.approx(float(R.iloc[45][names[:10]].mean() - R.iloc[45][names[4:10]].mean()))
    t = hg.split_table(D.assign(year=2024), "all")
    assert set(t["group"]) == {*hg.GROUPS, "KNOWN"} and t["gap"].iloc[0] == pytest.approx(float((D["B"] - D["B60"]).mean() * 1e4))
    assert t.set_index("group").loc[["NOT YET", "PAST"], "contribution"].sum() == pytest.approx(t["gap"].iloc[0])


def planted_du1(monkeypatch, tmp_path, tamper=None):
    """DH4's planted run first (its days.parquet is what DU1 must reproduce), then per sample: saved fills priced by `backtest.basket`
    on the planted panel, their gate.json, a forecast file of names only."""
    from ft2 import backtest as bt
    names, S = planted(monkeypatch, tmp_path)
    hg.run()
    monkeypatch.setattr(hg, "OUT_DU1", tmp_path / "du1")
    monkeypatch.setattr(hg, "DH4_DAYS_MD5", hashlib.md5((tmp_path / "out" / "days.parquet").read_bytes()).hexdigest())
    mids = {s: S[s][0] + pd.Timedelta(days=20) for s in S}
    monkeypatch.setattr(hg, "mids", lambda: mids)
    fills, fcs, hand = {}, {}, {}
    for s in hg.SAMPLES:
        start, end = S[s]
        close = hg.ceiling.panel(sorted(names), end, start)["close"]
        px = close.to_numpy()
        rows = []
        for d in range(36):
            t = start + pd.Timedelta(days=d)
            block = names[:6] if d < 30 else names[2:]
            for k, hold in ((d % 6, 1), ((d + 3) % 6, 2)):
                rows.append({"t": t, "symbol": block[k], "hold": 288 * hold, "entry_t": t + hg.STAMP, "exit_t": t + hg.STAMP + pd.Timedelta(days=hold)})
        f = pd.DataFrame(rows)
        e, x, j = close.index.get_indexer(f["entry_t"]), close.index.get_indexer(f["exit_t"]), close.columns.get_indexer(f["symbol"])
        f["id"], f["fold"], f["side"], f["size"], f["exec"] = np.arange(len(f)), "F6", -1, 1.0, "taker"
        f["entry_px"], f["exit_px"] = px[e, j], px[x, j]
        f["gross_bps"] = -(px[x, j] / px[e, j] - 1) * 1e4
        f["mkt_bps"] = bt.basket(px, e, x, j)
        f["net_bps"] = f["gross_bps"] - 12.0
        f["hedged_net_bps"] = f["net_bps"] + f["mkt_bps"]
        S_hand = []
        for i, r in f.iterrows():
            d = int((r["t"] - start) / pd.Timedelta(days=1))
            oth = [n for n in (names[:6] if d < 30 else names[2:]) if n != r["symbol"]]
            S_hand.append(float((close.loc[r["exit_t"], oth] / close.loc[r["entry_t"], oth]).mean() - 1) * 1e4)
        hand[s] = np.array(S_hand)
        if tamper == "basket" and s == "f34":
            f.loc[5, "mkt_bps"] += 0.01
        dd = tmp_path / f"book_{s}"
        dd.mkdir()
        f.to_parquet(dd / "fills.parquet", index=False)
        g = ab.hedged_stats(f, pd.date_range(start, end - pd.Timedelta(1, "ns"), freq="D"), mids[s])
        if tamper == "row" and s == "f5":
            g["mean"] += 0.5
        (dd / "gate.json").write_text(json.dumps(g))
        fills[s] = (dd / "fills.parquet", "0" * 32 if tamper == "md5" and s == "pre" else hashlib.md5((dd / "fills.parquet").read_bytes()).hexdigest())
        pd.DataFrame({"t": [start + pd.Timedelta(days=1)] * len(names) + [end + pd.Timedelta(days=3)], "symbol": names + ["LATERUSDT"], "f": 0.0}).to_parquet(dd / "fc.parquet", index=False)
        fcs[s] = dd / "fc.parquet"
    monkeypatch.setattr(hg, "FILLS", fills)
    monkeypatch.setattr(hg, "FORECASTS", fcs)
    return names, S, mids, hand


def test_du1_reprices_the_saved_hedge_by_hand_and_runs_once(monkeypatch, tmp_path, capsys):
    names, S, mids, hand = planted_du1(monkeypatch, tmp_path)
    md = hg.du1()
    out = tmp_path / "du1"
    v = json.loads((out / "validity.json").read_text())
    assert v["status"] == "PASS" and all(x["reprice"]["max_err_saved_basket_bps"] < 1e-6 and x["reprice"]["own_in_block_share"] == 1.0 for x in v["samples"])
    assert all(x["names_forecast"] == 8 and x["forecast_names_outside_the_list"] == 0 for x in v["samples"])   # a forecast row after the span is not a name of the basket
    P = pd.read_parquet(out / "reprice_positions.parquet")
    R = pd.read_csv(out / "reprice.csv").set_index("sample")
    for s in hg.SAMPLES:
        p = P[P["sample"] == hg.LABEL[s]]
        np.testing.assert_allclose(p["S_bps"], hand[s], atol=1e-8)
        assert (p["n_A"] == 7).all() and (p["n_S"] == 5).all()
        f = pd.read_parquet(hg.FILLS[s][0])
        r = R.loc[hg.LABEL[s]]
        assert r["old_mean"] == pytest.approx(float((f["hedged_net_bps"] - 4).mean())) and r["new_mean"] == pytest.approx(float((f["net_bps"] + hand[s] - 4).mean()))
        assert r["diff_mean"] == pytest.approx(float((hand[s] - f["mkt_bps"]).mean())) and r["new_mean"] - r["old_mean"] == pytest.approx(r["diff_mean"])
        assert r["new_trades"] == 72 and r["hold_days"] == pytest.approx(1.5)
    pool = R.loc["POOLED, the four"]
    rows = [R.loc[hg.LABEL[s]] for s in hg.POOL_ORDER]
    assert pool["new_mean"] == pytest.approx(np.mean([r["new_mean"] for r in rows])) and pool["new_se"] == pytest.approx(np.sqrt(sum((72 * r["new_se"]) ** 2 for r in rows)) / 288)
    D = pd.read_parquet(out / "split_days.parquet")
    assert len(D) == 156 and (D["n_IN"] == 6).all() and (D["names"] == 8).all()
    sb = pd.read_csv(out / "split_by_sample.csv")
    assert len(sb) == 20 and "AGAINST THE DAY'S SIXTY" in md and "CONTRIBUTION" in md
    assert not (tmp_path / "out" / "du1").exists()                                                             # DH4's folder is not written
    with pytest.raises(SystemExit, match="run once"):
        hg.du1()


@pytest.mark.parametrize("fault", ["basket", "row", "md5", "dh4"])
def test_du1_validity_failure_prints_no_number(monkeypatch, tmp_path, capsys, fault):
    planted_du1(monkeypatch, tmp_path, tamper=fault)
    if fault == "dh4":
        monkeypatch.setattr(hg, "DH4_DAYS_MD5", "0" * 32)
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        hg.du1()
    out = tmp_path / "du1"
    assert e.value.code == 2 and json.loads((out / "validity.json").read_text())["status"] == "FAIL"
    assert not (out / "read.md").exists() and not (out / "reprice.csv").exists() and "AGAINST THE DAY" not in capsys.readouterr().out
