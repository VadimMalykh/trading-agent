"""R105's ten new inputs (`ft2/refit.py`) on planted frames: each definition by hand, and each CAUSAL — every bar after a cut altered, the input at
or before the cut unchanged. No market file, no label, no fit."""
import numpy as np
import pandas as pd
import pytest

from ft2 import refit as rf

NAMES = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT", "FFFUSDT", "GGGUSDT", "1000HHHUSDT"]
SECTOR = np.array(["l1", "l1", "l1", "l1", "meme", "meme", "meme", ""], dtype=object)


def world(days=45, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01 00:05", periods=days * 288, freq="5min", tz="UTC")
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.002, (len(idx), len(NAMES))), 0)), index=idx, columns=NAMES)
    spread = np.abs(rng.normal(0, 0.001, close.shape)) * close
    high, low = close + spread, close - spread
    dv = pd.DataFrame(rng.uniform(1e4, 5e4, close.shape), index=idx, columns=NAMES)
    grid = idx[(idx.minute == 0) & (idx >= idx[0] + pd.Timedelta(days=40))]
    cell = np.ones((len(grid), len(NAMES)), dtype=bool)
    return idx, close, high, low, dv, grid, cell


def all_inputs(close, high, low, dv, grid, cell):
    first = pd.Series(pd.Timestamp("2023-06-01", tz="UTC"), index=NAMES)
    days = pd.date_range("2023-12-20", "2024-03-01", freq="D", tz="UTC")
    cap = pd.DataFrame(np.outer(np.arange(1, len(days) + 1), np.arange(1, len(NAMES) + 1)) * 1e6, index=days, columns=NAMES)
    cost = pd.DataFrame(np.outer(np.arange(1, len(days) + 1), np.ones(len(NAMES))), index=days, columns=NAMES)
    F = dict(rf.secrel(close, grid, NAMES, cell, SECTOR))
    F["dist_high"] = rf.dist_high(close, grid, NAMES, None, first)
    F["range_1d"] = rf.range_1d(high, low, close, grid, NAMES)
    F["age"] = rf.age(grid, NAMES, first)
    F["cost_leg"] = rf.cost_leg(cost, cost, grid, NAMES)
    F |= rf.size_inputs(cap, dv, close * 1e3, grid, NAMES)
    return F


def test_every_input_is_causal_and_the_ten_are_the_registered_names_in_order():
    idx, close, high, low, dv, grid, cell = world()
    F = all_inputs(close, high, low, dv, grid, cell)
    assert tuple(F) == (*rf.CANDLE_BUILT, *rf.SIZE_COST) and len(F) == 10
    cut = grid[len(grid) // 2]
    after = idx > cut
    c2, h2, l2, d2 = close.copy(), high.copy(), low.copy(), dv.copy()
    c2[after], h2[after], l2[after], d2[after] = c2[after] * 3, h2[after] * 9, l2[after] / 9, d2[after] * 7
    G = all_inputs(c2, h2, l2, d2, grid, cell)
    for k in F:
        a, b = F[k].loc[:cut].to_numpy(float), G[k].loc[:cut].to_numpy(float)
        assert np.array_equal(np.isnan(a), np.isnan(b)) and np.nanmax(np.abs(a - b), initial=0.0) == 0.0, k
        assert np.isfinite(F[k].to_numpy(float)).any(), k
    assert np.nanmax(np.abs(F["secrel_1d"].loc[cut:].to_numpy(float) - G["secrel_1d"].loc[cut:].to_numpy(float))) > 0      # the altered bars do reach the later cells


def test_secrel_is_the_name_minus_its_other_sector_members_and_needs_three_of_them():
    idx, close, high, low, dv, grid, cell = world()
    S = rf.secrel(close, grid, NAMES, cell, SECTOR)["secrel_1h"]
    r = np.log(close / close.shift(12)).reindex(grid)
    t = grid[7]
    assert S.loc[t, "AAAUSDT"] == pytest.approx(r.loc[t, "AAAUSDT"] - r.loc[t, ["BBBUSDT", "CCCUSDT", "DDDUSDT"]].mean(), abs=1e-12)
    assert S[["EEEUSDT", "FFFUSDT", "GGGUSDT", "1000HHHUSDT"]].isna().all().all()                 # two others only; the unmapped name
    cell2 = cell.copy()
    cell2[:, 3] = False                                                                           # DDD is not a member: no value, nobody's peer
    S2 = rf.secrel(close, grid, NAMES, cell2, SECTOR)["secrel_1h"]
    assert S2.isna().all().all()


def test_the_sector_labels_drop_other_unresolved_and_unranked_shared_tickers(tmp_path):
    p = tmp_path / "m.csv"
    pd.DataFrame({"base": ["AAA", "BBB", "CCC", "DDD", "HHH"], "resolved": [True, True, False, True, True], "sector": ["l1", "other", "other", "meme", "ai"],
                  "rank": [5.0, 9.0, np.nan, 1e6, 1e6], "candidates": [1, 1, 0, 3, 1]}).to_csv(p, index=False)
    assert list(rf.sector_labels(["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "1000HHHUSDT", "ZZZUSDT"], p)) == ["l1", "", "", "", "ai", ""]
    real = rf.sector_labels(["BTCUSDT", "1000PEPEUSDT", "HOOKUSDT", "UNIUSDT"])
    assert list(real) == ["l1", "meme", "", "exchange"]


def test_dist_high_reaches_364_days_back_through_the_daily_maxima_and_needs_90_days_of_life():
    idx, close, high, low, dv, grid, cell = world()
    days = pd.date_range("2022-10-01", "2023-12-31", freq="D", tz="UTC")
    ext = pd.DataFrame(1.0, index=days, columns=NAMES)
    ext.loc["2023-09-01", "AAAUSDT"] = 1e4                                   # inside every scored bar's 364 days
    ext.loc["2022-12-01", "BBBUSDT"] = 1e4                                   # older than 364 days at every scored bar: forgotten
    first = pd.Series(pd.Timestamp("2022-01-01", tz="UTC"), index=NAMES)
    first["CCCUSDT"] = grid[0] - pd.Timedelta(days=50)                       # too young
    first["DDDUSDT"] = grid[0] - pd.Timedelta(days=89, hours=23)             # 90 days old one hour into the grid
    D = rf.dist_high(close, grid, NAMES, ext, first)
    t = grid[30]
    assert D.loc[t, "AAAUSDT"] == pytest.approx(np.log(close.loc[t, "AAAUSDT"] / 1e4))
    assert D.loc[t, "BBBUSDT"] == pytest.approx(np.log(close.loc[t, "BBBUSDT"] / close.loc[:t, "BBBUSDT"].max()))
    assert D["CCCUSDT"].isna().all() and np.isnan(D["DDDUSDT"].iloc[0]) and np.isfinite(D["DDDUSDT"].iloc[2]) and (D.to_numpy(float)[np.isfinite(D.to_numpy(float))] <= 1e-12).all()


def test_range_1d_is_one_on_a_steady_range_and_the_ratio_when_the_last_day_widens():
    idx = pd.date_range("2024-01-01 00:05", periods=40 * 288, freq="5min", tz="UTC")
    close = pd.DataFrame(100.0, index=idx, columns=NAMES[:2])
    high, low = close + 1.0, close - 1.0
    wide = idx > idx[-1] - pd.Timedelta(hours=1)
    high[wide] = 103.0
    grid = idx[(idx.minute == 0) & (idx >= idx[0] + pd.Timedelta(days=30))]
    R = rf.range_1d(high, low, close, grid, NAMES[:2])
    assert R.iloc[5, 0] == pytest.approx(1.0) and R.iloc[-1, 0] == pytest.approx(2.0)          # (103 − 99) ÷ (101 − 99)
    early = idx[(idx.minute == 0) & (idx < idx[0] + pd.Timedelta(days=10))]
    assert rf.range_1d(high, low, close, early, NAMES[:2]).isna().all().all()                  # under 14 earlier days at the hour


def test_the_cost_row_is_yesterdays_and_the_cap_is_seven_days_old():
    idx, close, high, low, dv, grid, cell = world()
    days = pd.date_range("2023-12-20", "2024-03-01", freq="D", tz="UTC")
    k = pd.DataFrame(np.arange(len(days), dtype=float)[:, None] * np.ones(len(NAMES)), index=days, columns=NAMES)
    t = grid[3]
    d = days.get_loc(t.floor("D"))
    assert rf.cost_leg(k * 2, k, grid, NAMES).loc[t, "AAAUSDT"] == (d - 1) * 2
    Z = rf.size_inputs(k + 1, dv, close * 0 + 50.0, grid, NAMES)
    assert Z["cap_rank"].loc[t, "AAAUSDT"] == d - 7 + 1 and Z["oi_cap"].loc[t, "AAAUSDT"] == pytest.approx(50.0 / (d - 6))
    daily = dv["AAAUSDT"].groupby(dv.index.floor("D")).sum()
    assert Z["turn_cap"].loc[t, "AAAUSDT"] == pytest.approx(daily.loc[t.floor("D") - pd.Timedelta(days=30): t.floor("D") - pd.Timedelta(days=1)].median() / (d - 6))
    k2 = k + 1
    k2.iloc[d - 6:] = 1e9                                                    # every cap after the day seven days back
    assert rf.size_inputs(k2, dv, close * 0 + 50.0, grid, NAMES)["cap_rank"].loc[t, "AAAUSDT"] == d - 6
    gap = k.drop(index=days[d - 1])
    assert np.isnan(rf.cost_leg(gap, gap, grid, NAMES).loc[t, "AAAUSDT"])   # a missing day is absent, not carried
