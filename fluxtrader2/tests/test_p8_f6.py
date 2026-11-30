"""R91's session code (`ft2/f6.py`) on made-up frames — no F6 bar exists in these tests' world but the planted one.

The pieces: the six blocks and the month / day files; the selection is the screener's own function on explicit starts and the coin rows
follow R91's Cells line; nothing runs before F6's last bar, the lists are selected once and must be the frozen ones; an hourly source
that cannot be built is left absent in its place, the candles never; the "whole" check as registered and on the aged cells.
The REHEARSAL: on a planted market over F6's own dates, with the clock moved past F6's end, the session's steps run in their registered
order behind the real guards with the three real frozen model files — build → R91 → (R93's row) → R98 → R99 → R104's rows → R106's rows —
and each refuses out of order or a second time. The tape steps (R93 and the two second sentences) need the archive's trade files and
are tested on planted prints in tests/test_p8_allbook.py."""
import json
import os
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ft2 import allbook as ab, allgbm as ag, audit, backtest as bt, ceiling, f6, refitfwd, squeeze as sq, universe

UTC = "UTC"
REPO = Path(f6.__file__).parent


def _clock(monkeypatch, when: str) -> None:
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp(when, tz=tz)))


def test_the_span_is_six_blocks_and_the_last_month_is_fetched_by_the_day():
    b = f6.blocks()
    assert len(b) == 6 and b[0] == f6.START and all(y - x == pd.Timedelta(days=30) for x, y in zip(b, b[1:])) and b[-1] + pd.Timedelta(days=30) == f6.END
    months, days = f6.months_days()
    assert months[0] == "2026-03" and months[-1] == "2027-03" and len(months) == 13 and days == (date(2027, 3, 1), date(2027, 3, 15))
    assert f6.MARKET_START == f6.START - pd.Timedelta(days=184) and f6.GRIDS_START == f6.START - pd.Timedelta(days=92)       # six / three months before, as F5's were
    order = [*ag.CANDLE, *audit.FEATURES, *(k for s in ag.SOURCES if s in f6.SRC_FEATURES for k in f6.SRC_FEATURES[s])]
    assert set(f6.SRC_FEATURES) == set(ag.SOURCES) - {"candles", "positioning"} and [k for k in order if k not in ag.DROP88] == ag.R89_FEATURES
    assert f6.MODELS["R89"][1] == ab.MODEL_MD5 and f6.FC["R89"] == Path("output/allgbm/r91/forecast.parquet") and f6.COINS_CSV.name == sq.F6_LIST.name
    assert f6.WHOLE_RULE == "aged" and f6.SESSION == pd.Timestamp("2027-04-01 10:00", tz=UTC) > f6.END       # decisions DJ1 and DI1 (2026-11-30), under R91's heading


def _daily(n=70, first="2026-01-01", last="2027-02-20", seed=1):
    rng = np.random.default_rng(seed)
    days = pd.date_range(pd.Timestamp(first, tz=UTC), pd.Timestamp(last, tz=UTC), freq="D")
    rows = [pd.DataFrame({"symbol": f"S{i:02d}USDT", "day": days, "quote_volume": (i + 1) * 1e6 * rng.uniform(0.9, 1.1, len(days)), "close": 100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(days))))})
            for i in range(n)]
    rows.append(pd.DataFrame({"symbol": "BTCUSDT", "day": days, "quote_volume": 1e12, "close": 50_000.0}))      # one of the twelve: the largest, and out
    return pd.concat(rows, ignore_index=True)


def test_the_selection_is_the_screeners_rule_and_the_coins_are_r91s_cells(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = _daily()
    m = f6.select(f6.blocks(), d)
    pd.testing.assert_frame_equal(m, universe.characteristics(d, f6.blocks(), set(__import__("ft2.__main__", fromlist=["PAIRS"]).PAIRS), 60))
    assert len(m) == 6 * 60 and "BTCUSDT" not in set(m["symbol"]) and set(m.loc[m["block"] == f6.START, "symbol"]) == {f"S{i:02d}USDT" for i in range(10, 70)}
    now = {"S69USDT": "PERPETUAL", "S68USDT": f6.TRADFI, "S67USDT": "PERPETUAL"}
    known = {"S67USDT": f6.TRADFI, "S66USDT": "PERPETUAL"}                           # a stock contract by EITHER list is out; a name in neither is kept and counted
    coins, rep = f6.coin_rows(m, now, known)
    assert rep["stock_etf_commodity_names"] == ["S67USDT", "S68USDT"] and rep["coin_names"] == 58 and len(coins) == 6 * 58 and len(rep["names_in_neither_list_kept"]) == 56
    assert not set(coins["symbol"]) & {"S67USDT", "S68USDT"} and "S10USDT" in rep["names_in_neither_list_kept"]

    ex = pd.DataFrame({"symbol": list(now), "contract_type": list(now.values()), "underlying_type": "COIN", "onboard_date": 1})
    with pytest.raises(SystemExit, match="a look is the read"):                       # today is before F6's last bar
        f6.lists(d, ex)
    with pytest.raises(SystemExit, match="a look is the read"):
        f6.build()
    _clock(monkeypatch, "2027-04-02 10:00")
    monkeypatch.setattr(universe, "F5_TYPES_CSV", tmp_path / "f5types.csv")
    pd.DataFrame({"symbol": list(known), "contract_type": list(known.values())}).to_csv(tmp_path / "f5types.csv", index=False)
    rep = f6.lists(d, ex)
    assert rep["coin_rows"] == 6 * 58 and rep["per_block"]["2026-09-17"] == {"members": 60, "coins": 58} and rep["blocks"][-1] == "2027-02-14"
    text = (f6.OUT / "screen_members_f6.csv").read_text().splitlines()
    assert text[0] == "block,symbol,liq_musd,vol_pct,play,age_days" and text[1].startswith("2026-09-17,S69USDT,") and len(text) == 361      # the frozen lists' own form
    with pytest.raises(SystemExit, match="once"):
        f6.lists(d, ex)
    for k in ("MEMBERS_CSV", "COINS_CSV", "TYPES_CSV"):
        monkeypatch.setattr(f6, k, tmp_path / "ft2" / getattr(f6, k).name)
    with pytest.raises(SystemExit, match="copy, commit and push"):                    # not yet in ft2/
        f6.frozen()
    (tmp_path / "ft2").mkdir()
    for k in ("MEMBERS_CSV", "COINS_CSV", "TYPES_CSV"):
        shutil.copy(f6.OUT / getattr(f6, k).name, getattr(f6, k))
    assert f6.frozen() == rep["md5"] and f6.names() == sorted(set(m["symbol"]))
    f6.COINS_CSV.write_text(f6.COINS_CSV.read_text().replace("S69USDT", "S09USDT", 1))
    with pytest.raises(SystemExit, match="not the ones"):
        f6.frozen()
    assert f6.selfcheck.__doc__ and f6.reach(pd.Series({"A": f6.END, "B": f6.START}), ["A", "B", "C"], f6.END - pd.Timedelta(days=1)) == {
        "names": 3, "with_rows": 2, "reaching": 1, "without_rows": ["C"], "ending_early": {"B": str(f6.START)}}


def test_an_hourly_source_that_cannot_be_built_is_absent_in_its_place_and_the_candles_are_never_excused(monkeypatch):
    def boom(M, grid, names):
        raise FileNotFoundError("no table")
    monkeypatch.setattr(ag, "SOURCES", {"candles": boom, "positioning": boom, "spot": boom, "wikipedia": lambda M, grid, names: {"wiki_dev": pd.DataFrame(1.0, index=grid, columns=names)}})
    notes: dict = {}
    S = f6.safe_sources(notes)
    grid = pd.date_range(f6.START, periods=3, freq="h")
    F = S["spot"](None, grid, ["A", "B"])
    assert list(F) == ["spot_tb24_dev", "spot_sr24_dev"] and all(v.isna().all().all() and v.shape == (3, 2) for v in F.values()) and "no table" in notes["spot"]
    assert S["wikipedia"](None, grid, ["A"])["wiki_dev"].iloc[0, 0] == 1.0 and list(notes) == ["spot"]
    for k in ("candles", "positioning"):
        with pytest.raises(FileNotFoundError):
            S[k](None, grid, ["A"])


def test_whole_is_read_on_the_aged_cells_as_amended_and_all_cells_are_printed_beside(monkeypatch):
    grid = pd.date_range(f6.START, periods=24 * 100, freq="h")
    idx = pd.date_range(f6.START - pd.Timedelta(days=100), grid[-1], freq="D")
    close = pd.DataFrame({"OLD": 1.0, "NEW": 1.0}, index=idx)
    close.loc[idx < f6.START - pd.Timedelta(days=30), "NEW"] = np.nan                # listed 30 days before the span: aged from day 55 on
    X = np.ones((len(grid), 2, 2))
    X[np.asarray(grid < f6.START + pd.Timedelta(days=54)), 1, 1] = np.nan           # its 12-week momentum is absent for 54 days (84 − 30)
    B = {"X": X, "scorable": np.ones((len(grid), 2), dtype=bool), "src_of": [("candles", "ret_1h"), ("candles", "mom_12w")], "M": bt.Market(close, close, close, close), "names": ["OLD", "NEW"], "grid": grid}
    monkeypatch.setattr(f6, "WHOLE_RULE", "as registered")                           # the line before decision DJ1's amendment
    w = f6.whole(B, ["ret_1h", "mom_12w"])
    assert w["rule"] == "as registered" and w["cover"]["ret_1h"] == {"all": 1.0, "aged": 1.0} and w["cover"]["mom_12w"]["all"] == pytest.approx(1 - 54 / 200) and w["cover"]["mom_12w"]["aged"] == 1.0
    assert w["under_the_floor"] == ["mom_12w"] == w["under_the_floor_as_registered"] and w["aged_cells_share"] == pytest.approx(1 - 55 / 200)
    monkeypatch.setattr(f6, "WHOLE_RULE", "aged")
    w = f6.whole(B, ["ret_1h", "mom_12w"])
    assert w["rule"] == "aged" and w["under_the_floor"] == [] and w["under_the_floor_as_registered"] == ["mom_12w"]
    X[np.asarray(grid >= f6.START + pd.Timedelta(days=97)), 0, 0] = np.nan           # an old coin's input absent for 3 of 100 days: under the floor by either reading
    assert f6.whole(B, ["ret_1h", "mom_12w"])["under_the_floor"] == ["ret_1h"]
    e = f6._ends(B, ["mom_12w"])["mom_12w"]
    assert e["first_30d"] == pytest.approx(0.5) and e["last_30d"] == 1.0


# ---- the rehearsal ---------------------------------------------------------------------------------------------------------------------
NAMES = [f"{c}{c}{c}USDT" for c in "ABCDEFGHIJKLMNOPQRSTUVWX"]                      # 24 coins: the tenth is 2 a bar, the fifth 4


def _world(tmp_path, monkeypatch, seed=7):
    """A random-walk market of 24 coins from R91's market start to F6's end in the tables the session reads, the lists `frozen` in a planted
    ft2/, the Data line's records, the registrations' headings; the candles are the real builder, the other 19 inputs planted noise."""
    monkeypatch.chdir(tmp_path)
    for d in ("data", "docs", "ft2", "output/f6"):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t5 = pd.date_range(f6.MARKET_START, f6.END + pd.Timedelta(days=1), freq="5min")
    n = len(t5)
    c5, fund, met, cost = [], [], [], []
    dd = pd.date_range(t5[0].floor("D"), t5[-1].floor("D") + pd.Timedelta(days=2), freq="D")
    for i, s in enumerate(NAMES):
        px = 10 * (i + 1) * np.exp(np.cumsum(rng.normal(0, 8.0, n)) / 1e4)
        op = np.concatenate([[px[0]], px[:-1]])
        c5.append(pd.DataFrame({"symbol": s, "open_time": t5 - ceiling.BAR, "open": op, "high": np.maximum(op, px) * 1.0003, "low": np.minimum(op, px) * 0.9997, "close": px, "volume": 1e4 / px,
                                "quote_volume": 1e4}))
        fund.append(pd.DataFrame({"symbol": s, "ts": pd.date_range(t5[0].floor("D"), t5[-1], freq="8h"), "rate": 1e-4, "interval_h": 8}))
        met.append(pd.DataFrame({"symbol": s, "ts": t5[::12], "oi": 1e6 * np.exp(np.cumsum(rng.normal(0, 0.002, len(t5[::12]))))}))
        cost.append(pd.DataFrame({"symbol": s, "day": dd, "spread_cal_bps": 3.0, f"imp_{bt.NOTIONAL}": 1.0, f"maker_adv_{bt.MAKER_H}": np.nan, f"maker_fill_{bt.MAKER_H}": np.nan}))
    C = pd.concat(c5, ignore_index=True)
    C.to_parquet("data/candles_5m_archive.parquet", index=False)
    C[["symbol", "open_time", "high", "low", "close", "volume"]].to_parquet("data/candles_5m.parquet", index=False)
    pd.concat(fund).to_parquet("data/funding_archive.parquet", index=False)
    pd.concat(met).to_parquet("data/metrics.parquet", index=False)
    pd.DataFrame({"symbol": "XXXUSDT", "day": dd, "spread_cal_bps": 1.0, f"imp_{bt.NOTIONAL}": 0.5, f"maker_adv_{bt.MAKER_H}": -1.5, f"maker_fill_{bt.MAKER_H}": 0.9}).to_parquet("data/cost_daily.parquet", index=False)
    pd.concat(cost).to_parquet("data/cost_daily_wide.parquet", index=False)
    for k in ("MEMBERS_CSV", "COINS_CSV", "TYPES_CSV"):
        monkeypatch.setattr(f6, k, tmp_path / "ft2" / getattr(f6, k).name)
    m = pd.DataFrame([{"block": b, "symbol": s, "liq_musd": 10.0 + i, "vol_pct": 5.0, "play": 1.0, "age_days": 400 + i} for b in f6.blocks() for i, s in enumerate(NAMES)])
    md5 = {f6.MEMBERS_CSV.name: f6.write_list(m, f6.MEMBERS_CSV), f6.COINS_CSV.name: f6.write_list(m, f6.COINS_CSV)}
    pd.DataFrame({"symbol": NAMES, "contract_type": "PERPETUAL"}).to_csv(f6.TYPES_CSV, index=False)
    f6._write("lists", {"md5": {**md5, f6.TYPES_CSV.name: f6._md5(f6.TYPES_CSV)}})
    for k in ("klines", "funding", "metrics", "mix", "costmerge"):
        f6._write(k, {"pass": True})
    shutil.copy(REPO / "r103_guard.json", tmp_path / "ft2" / "r103_guard.json")
    Path("docs/PLAN.md").write_text("# plan\n\n" + "".join(f"### {r} — registered\n\n" for r in ("R91", "R93", "R98", "R99", "R104", "R106")))

    def planted(M, grid, names):
        r = np.random.default_rng(11)
        return {k: pd.DataFrame(r.normal(size=(len(grid), len(names))), index=grid, columns=names) for k in ag.R89_FEATURES[len(ag.CANDLE):]}
    return {"candles": ag.src_candles, "planted": planted}


def test_the_rehearsal_the_sessions_steps_in_their_registered_order_behind_the_real_guards(tmp_path, monkeypatch):
    S = _world(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="a look is the read"):                       # the real clock: before F6's last bar nothing is built
        f6.build(S)
    _clock(monkeypatch, "2027-04-02 10:00")
    with pytest.raises(SystemExit, match="build` first"):
        f6.r91()
    (f6.OUT / "funding.json").write_text(json.dumps({"pass": False}))                 # a Data-line step that did not pass: void before any bar is loaded
    with pytest.raises(SystemExit):
        f6.build(S)
    assert json.loads((f6.OUT / "build.json").read_text())["status"] == "FAIL" and not f6.FC["R89"].exists()
    f6._write("funding", {"pass": True})

    v = f6.build(S)
    assert v["status"] == "PASS" and v["same_names_as_r89"] and v["features"] == 33 and v["max_abs_d_causal"] == 0.0 and v["span_as_registered"] and v["names_scored"] == 24 and v["blocks"] == 6
    assert v["rows"] == 180 * 24 and v["first"].startswith("2026-09-17 00:00") and v["last"].startswith("2027-03-15 23:00") and v["whole"]["under_the_floor"] == [] and v["sources_left_absent"] == {}
    assert v["models_as_registered"] and set(v["forecast_md5"]) == {"R89", "R98", "R105"} and len(set(v["forecast_md5"].values())) == 3
    fc = pd.read_parquet(f6.FC["R89"])
    assert list(fc.columns) == ["t", "symbol", "f", "z"] and fc["t"].min() == f6.START and fc["t"].max() < f6.END and fc["symbol"].nunique() == 24
    assert pd.read_parquet(f6.FC["R98"])[["t", "symbol"]].equals(fc[["t", "symbol"]]) and pd.read_parquet(f6.FC["R105"])[["t", "symbol"]].equals(fc[["t", "symbol"]])
    with pytest.raises(SystemExit, match="made once"):
        f6.build(S)
    assert f6.order()["next"].startswith("R91")

    with pytest.raises(SystemExit, match="R91 and R93"):                              # out of order: R98 and R99 want R91's and R93's rows first
        f6.r98()
    with pytest.raises(SystemExit, match="R91 and R93"):
        f6.r99()
    g = f6.r91()
    assert g["trades"] > 100 and g["verdict"] in ("CLEARS", "FAILS", "NOT DETECTABLE") and json.loads((ab.OUT / "r91" / "validity_book.json").read_text())["status"] == "PASS"
    with pytest.raises(SystemExit, match="already read F6"):
        f6.r91()
    with pytest.raises(SystemExit, match="no \\(R93, F6\\) row"):
        f6.r98()
    # R93's tape steps read the archive's trade files (planted in tests/test_p8_allbook.py): its ledger row is written here by hand
    pd.DataFrame({"read_at": ["rehearsal"], "registration": ["R93"], "fold": ["F6"], "strategy": ["by hand"], "params": ["{}"]}).to_csv(bt.READS, mode="a", header=False, index=False)
    assert f6.order()["next"].startswith("R98")
    g98 = f6.r98()
    assert g98["trades"] > 100 and (ab.OUT / "r98" / "gate.json").exists()
    g99 = f6.r99()
    v99 = json.loads((ab.OUT / "r99" / "validity_book.json").read_text())
    assert v99["status"] == "PASS" and v99["decision_days_n10"] == 180 and v99["decisions_at_midnight"] and v99["holds_whole_days"] and g99["trades"] > 50
    with pytest.raises(SystemExit, match="already read F6"):
        f6.r99()
    (tmp_path / "output/allgbm/r91/forecast.parquet").write_bytes(b"x")              # a forecast that is not the build's: refused
    with pytest.raises(SystemExit, match="not the file the build wrote"):
        f6.built()
    fc.to_parquet(f6.FC["R89"], index=False)

    monkeypatch.setattr(sq, "F_OUT", tmp_path / "output/squeeze/r104")
    r104 = sq.forward(lst=f6.COINS_CSV)                                               # R104's rows: after R99's (D), no ledger row
    assert r104["decides"].startswith("nothing") and json.loads((sq.F_OUT / "validity.json").read_text())["status"] == "PASS"
    monkeypatch.setattr(refitfwd, "OUT", tmp_path / "output/refit/r106")
    rows = refitfwd.forward(fc105=f6.FC["R105"], fc89=f6.FC["R89"], fc98=f6.FC["R98"])  # R106: the session's last read
    assert rows["a"]["paired"]["R89's file"]["same_cells"] and rows["a"]["paired"]["R98's file"]["same_cells"] and rows["b"]["positions"] > 50 and ("c" in rows or "c_void" in rows)
    led = pd.read_csv(bt.READS)
    assert list(led.loc[led["fold"] == "F6", "registration"]) == ["R91", "R93", "R98", "R99", "R106"] and f6.order()["next"].startswith("nothing")
