"""R105's loaders and the two sources (`ft2/refitsrc.py`, `ft2/refitdata.py`) on planted files: which row each loader takes, nothing dated at or
after 2026-09-15, the funding window's edges, and the sources' causal check (0.0; a planted peek is caught). No market file, no label, no fit."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from ft2 import allgbm as ag
from ft2 import backtest as bt
from ft2 import cost, refit, refitdata, refitsrc as rs

U = lambda s: pd.Timestamp(s, tz="UTC")      # noqa: E731


def _cost(symbols, days, spread, imp):
    return pd.DataFrame([{"symbol": s, "day": d, "spread_cal_bps": spread, "imp_10000": imp} for s in symbols for d in days])


def test_cost_frames_take_the_twelves_tape_rows_the_pre_rows_before_the_tape_and_the_wide_rows_for_everyone_else(tmp_path, monkeypatch):
    days = pd.date_range("2022-12-28", "2023-01-05", freq="D", tz="UTC")
    for name, df in (("DAILY", _cost(["BTCUSDT"], days, 1.0, 10.0)), ("DAILY_PRE", _cost(["BTCUSDT"], days, 2.0, 20.0)),
                     ("DAILY_WIDE", _cost(["BTCUSDT", "XYZUSDT"], days, 3.0, 30.0))):
        p = tmp_path / f"{name}.parquet"
        df.to_parquet(p, index=False)
        monkeypatch.setattr(cost, name, p)
    sp, im = rs.cost_frames(["XYZUSDT", "BTCUSDT", "NONEUSDT"], U("2023-01-04 07:00"))
    assert list(sp.columns) == ["XYZUSDT", "BTCUSDT", "NONEUSDT"] and sp.index.max() == U("2023-01-03")          # the end's own day is not a whole day
    assert sp.loc[U("2022-12-30"), "BTCUSDT"] == 2.0 and sp.loc[U("2023-01-02"), "BTCUSDT"] == 1.0              # pre before the tape, the tape's after
    assert (sp["XYZUSDT"] == 3.0).all() and (im["XYZUSDT"] == 30.0).all() and sp["NONEUSDT"].isna().all()       # the wide file only for a name the twelve's files lack
    leg = refit.cost_leg(sp, im, pd.DatetimeIndex([U("2023-01-03 12:00")]), ["XYZUSDT", "BTCUSDT"])
    assert leg.iloc[0].tolist() == [3.0 / 2 + 30.0, 1.0 / 2 + 10.0]


def _caps(tmp_path):
    days = pd.date_range("2025-11-20", "2026-09-20", freq="D", tz="UTC")
    tv = pd.DataFrame({"AAA": 100.0, "BBBX": 200.0, "CCC": 300.0, "LOOSE": 999.0}, index=days)
    tv.index.name = "day"
    tv.to_parquet(tmp_path / "caps.parquet")
    pd.DataFrame({"base": ["AAA", "BBB", "CCC", "DDD"], "tv": ["AAA", "BBBX", "CCC", "LOOSE"], "valid": [True, True, True, False]}).to_csv(tmp_path / "map.csv", index=False)
    yd = pd.date_range("2025-11-29", "2026-09-20", freq="D", tz="UTC")
    y = pd.DataFrame([{"base": b, "day": d, "market_cap": v} for b, v in (("AAA", 110.0), ("BBB", 900.0), ("EEE", 50.0), ("FFF", 60.0), ("DDD", 70.0)) for d in yd])
    y.to_parquet(tmp_path / "year.parquet", index=False)
    pd.DataFrame({"base": ["AAA", "BBB", "EEE", "FFF", "DDD"], "rank": [10, 20, 30, 10**6, 40], "candidates": [1, 1, 1, 3, 1]}).to_csv(tmp_path / "coins.csv", index=False)
    return dict(tv_caps=tmp_path / "caps.parquet", tv_map=tmp_path / "map.csv", year=tmp_path / "year.parquet", year_coins=tmp_path / "coins.csv")


def test_the_cap_is_tradingviews_valid_series_to_2025_11_27_then_the_free_year_and_nothing_of_f6(tmp_path):
    P = _caps(tmp_path)
    C, rep = rs.cap_by_base(U("2027-01-01"), **P)
    assert C.index.max() == U("2026-09-14") and U("2025-11-28") not in C.index                    # the cut; the one day neither file has
    assert C.loc[U("2025-11-27"), "AAA"] == 100.0 and C.loc[U("2025-11-29"), "AAA"] == 110.0       # the splice
    assert "DDD" in C.columns and np.isnan(C.loc[U("2025-11-25"), "DDD"]) and C.loc[U("2026-01-01"), "DDD"] == 70.0     # a series not marked valid: no TradingView cap
    assert np.isnan(C.loc[U("2026-01-01"), "BBB"]) and C.loc[U("2025-11-25"), "BBB"] == 200.0      # the free year 4.5× its valid series: another coin, absent
    assert "FFF" not in C.columns and C.loc[U("2026-01-01"), "EEE"] == 50.0                        # an unranked coin of a shared ticker: absent
    assert rep["year_dropped_disagree_with_tv"] == ["BBB"] and rep["year_dropped_unranked_shared"] == ["FFF"]
    early, _ = rs.cap_by_base(U("2026-02-10 05:00"), **P)
    assert early.index.max() == U("2026-02-09")
    F = rs.cap_frame(["1000AAAUSDT", "AAAUSDT", "ZZZUSDT"], U("2026-02-10"), **P)
    assert F["1000AAAUSDT"].equals(F["AAAUSDT"]) and F["ZZZUSDT"].isna().all()                     # a 1000× contract carries its coin's cap


def test_fund_window_sums_the_rates_stamped_after_the_entry_bar_up_to_the_exit_bar():
    grid = pd.DatetimeIndex([U("2024-01-01 00:00"), U("2024-01-02 00:00"), U("2024-01-03 00:00")])
    f = pd.DataFrame({"symbol": "AUSDT", "ts": [U("2024-01-01 00:00:00.004"), U("2024-01-01 08:00"), U("2024-01-01 16:00"), U("2024-01-02 00:00:00.010"), U("2024-01-02 08:00"),
                                               U("2024-01-03 00:05"), U("2024-01-03 00:05:00.001")], "rate": [1e-4, 2e-4, 3e-4, 4e-4, 5e-4, 6e-4, 7e-4]})
    out, cnt = rs.fund_window(["AUSDT", "BUSDT"], grid, U("2024-01-03 00:05"), U("2024-02-01"), funding=f)
    assert out[0, 0] == pytest.approx(2 + 3 + 4) and cnt[0, 0] == 3            # (00:05, next 00:05]: the midnight payment before the entry is not in it
    assert out[1, 0] == pytest.approx(5 + 6) and cnt[1, 0] == 2               # a payment stamped at the exit bar's close is in it; a millisecond after is not
    assert np.isnan(out[2, 0])                                                # the label's last bar is past the market's last
    assert out[0, 1] == 0.0 and cnt[0, 1] == 0                                # a name without a funding row: nothing, and counted


def _zip(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, header=False, index=False)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(path.stem + ".csv", buf.getvalue())
    path.with_suffix(".zip.ok").write_text("ok")


def test_the_daily_maximum_takes_a_bar_into_the_day_its_close_falls_in_and_matches_the_builders_convention(tmp_path):
    idx = pd.date_range("2024-03-01 00:00", periods=3 * 288, freq="5min", tz="UTC")          # open times
    close = np.linspace(10, 20, len(idx))
    rows = [[int(t.value // 10**6), 0, 0, 0, c, 0] for t, c in zip(idx, close)]
    _zip(tmp_path / "X-5m-2024-03.zip", rows)
    _zip(tmp_path / "X-5m-2024-03b.zip", rows[-10:])                                           # a bar in two files counts once
    g = refitdata.day_max([tmp_path / "X-5m-2024-03.zip", tmp_path / "X-5m-2024-03b.zip"]).set_index("day")
    own = refit.daily_max_close(pd.DataFrame({"X": close}, index=idx + pd.Timedelta(minutes=5)))["X"]
    assert g["max_close"].to_numpy() == pytest.approx(own.to_numpy()) and list(g.index) == list(own.index)
    assert g["bars"].tolist() == [287, 288, 288, 1]                                            # the bar that closes at midnight opens the next day


def test_need_asks_for_the_year_before_a_names_first_block_and_no_month_after_2026_08():
    R = pd.DataFrame({"seg": ["f5", "f12"], "list": ["members", "members"], "symbol": ["AUSDT", "AUSDT"], "a": [U("2026-08-03"), U("2023-05-03")], "b": [U("2026-09-15"), U("2023-07-02")]})
    n = refitdata.need(R)["AUSDT"]
    assert n[0] == "2022-05" and "2023-07" in n and "2023-08" not in n and "2025-08" in n and n[-1] == "2026-08"


def test_load_gives_the_two_tables_in_utc_as_the_builders_take_them(tmp_path, monkeypatch):
    monkeypatch.setattr(refitdata, "TABLE", tmp_path / "t.parquet")
    monkeypatch.setattr(refitdata, "FIRST", tmp_path / "f.csv")
    pd.DataFrame({"symbol": ["AUSDT", "AUSDT", "BUSDT"], "day": [U("2024-01-01"), U("2024-01-02"), U("2024-01-02")], "max_close": [1.0, 2.0, 3.0], "bars": [288, 288, 5]}).to_parquet(tmp_path / "t.parquet", index=False)
    pd.DataFrame({"symbol": ["AUSDT", "BUSDT"], "first_bar": ["2023-06-01 00:00:00", "2024-01-02 00:00:00"]}).to_csv(tmp_path / "f.csv", index=False)
    D, first = refitdata.load()
    assert str(D.index.tz) == "UTC" and D.loc[U("2024-01-02"), "BUSDT"] == 3.0 and np.isnan(D.loc[U("2024-01-01"), "BUSDT"])
    assert first["BUSDT"] == U("2024-01-02") and str(first.dt.tz) == "UTC"
    grid = pd.DatetimeIndex([U("2024-01-03 12:00")])
    assert refit.age(grid, ["AUSDT", "BUSDT", "CUSDT"], first).iloc[0].tolist()[:2] == [216.5, 1.5]


# ---- the sources on a planted market -----------------------------------------------------------------------------------------------------
NAMES = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT", "FFFUSDT"]


def _world(tmp_path, monkeypatch, days=50):
    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-01 00:05", periods=days * 288, freq="5min", tz="UTC")
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.002, (len(idx), len(NAMES))), 0)), index=idx, columns=NAMES)
    w = np.abs(rng.normal(0, 0.001, close.shape)) * close
    M = bt.Market(close, close + w, close - w, pd.DataFrame(rng.uniform(1e4, 5e4, close.shape), index=idx, columns=NAMES))
    grid = idx[(idx.minute == 0) & (idx >= idx[0] + pd.Timedelta(days=42))]
    alld = pd.date_range("2023-01-01", "2024-03-15", freq="D", tz="UTC")
    D = pd.DataFrame(rng.uniform(90, 130, (len(alld), len(NAMES))), index=alld, columns=NAMES)
    first = pd.Series(U("2023-02-01"), index=NAMES)
    cap = pd.DataFrame(rng.uniform(1e8, 1e9, (len(alld), len(NAMES))), index=alld, columns=NAMES)
    cst = pd.DataFrame(rng.uniform(1, 9, (len(alld), len(NAMES))), index=alld, columns=NAMES)
    oi = pd.DataFrame(rng.uniform(1e5, 1e6, close.shape), index=idx - pd.Timedelta(minutes=5), columns=NAMES)      # stamped ts, used from ts + 5 min
    mem = pd.DataFrame({"block": U("2024-01-01"), "symbol": NAMES})
    monkeypatch.setattr(rs.universe, "members", lambda p=None: mem)
    monkeypatch.setattr(rs.refit, "sector_labels", lambda names, path=None: np.array(["l1"] * 4 + ["meme", ""], dtype=object))
    monkeypatch.setattr(rs.refitdata, "load", lambda: (D, first))
    monkeypatch.setattr(rs, "cost_frames", lambda names, end: (cst[cst.index < end.floor("D")].reindex(columns=names),) * 2)
    monkeypatch.setattr(rs, "cap_frame", lambda names, end: cap[cap.index < end.floor("D")].reindex(columns=names))

    def load(table, columns=None, symbols=None):
        assert table == "metrics"
        return oi.rename_axis("ts").reset_index().melt("ts", var_name="symbol", value_name="oi")
    monkeypatch.setattr(rs.data, "load", load)
    monkeypatch.setitem(ag.CTX, "end", idx[-1])
    monkeypatch.setitem(ag.CTX, "members", None)
    return M, grid, {"M": M, "grid": grid, "names": NAMES}, oi


def test_the_two_sources_give_the_ten_inputs_and_are_causal_with_every_file_cut_at_the_midpoint(tmp_path, monkeypatch):
    M, grid, B, oi = _world(tmp_path, monkeypatch)
    F = rs.src_candle_built(M, grid, NAMES) | rs.src_size_cost(M, grid, NAMES)
    assert tuple(F) == (*refit.CANDLE_BUILT, *refit.SIZE_COST)
    for k, v in F.items():
        assert v.shape == (len(grid), len(NAMES)) and np.isfinite(v.to_numpy(float)).any(), k
    assert F["secrel_1h"]["FFFUSDT"].isna().all() and F["secrel_1h"]["EEEUSDT"].isna().all()       # unmapped; a sector of one
    t = grid[5]
    assert F["oi_cap"].loc[t, "AAAUSDT"] * F["cap_rank"].loc[t, "AAAUSDT"] == pytest.approx(oi.loc[t - pd.Timedelta(minutes=5), "AAAUSDT"] * M.close.loc[t, "AAAUSDT"])
    assert rs.causal(B) == 0.0


def test_the_causal_check_catches_a_source_that_reads_a_later_bar(tmp_path, monkeypatch):
    M, grid, B, _ = _world(tmp_path, monkeypatch)
    peek = lambda M_, g, names, cut=None: {"peek": M_.close.shift(-1).reindex(index=g, columns=names)}      # noqa: E731
    assert rs.causal(B, {"peek": peek}) > 0
