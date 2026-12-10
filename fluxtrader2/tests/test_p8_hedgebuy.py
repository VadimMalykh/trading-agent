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
