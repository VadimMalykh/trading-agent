"""Decision DN1's source audit (`ft2/notices.py`) on planted announcements, a planted contract list and planted bars, no network and no
price: the names a title EXTENDS the Monitoring Tag to (and not the ones it removes a tag from); a token without a live perpetual is out; a
perpetual younger than 30 days is a launch; a second notice on a name inside 7 days is a follow-up whatever its kind; F1 … F4 and F5 go to
their own lists; a perpetual's delisting keeps its contract as written; a contract that stops trading inside a hold has no cell at that
hold; the lists hold no price."""
import json

import numpy as np
import pandas as pd
import pytest

from ft2 import data, notices, upgrades


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def _bars(symbol, first, last):
    t = pd.date_range(first, last, freq="5min", tz="UTC", inclusive="left")
    return pd.DataFrame({"symbol": symbol, "open_time": t, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 100.0, "quote_volume": 1000.0})


def test_tag_names_reads_the_extension_and_not_the_removals():
    f = notices.tag_names
    assert f("Binance Will Extend the Monitoring Tag to Include BETA, BOND, WTC and XEM on 2023-10-04") == ["BETA", "BOND", "WTC", "XEM"]
    assert f("Binance Will Extend the Monitoring Tag to Include ANT, FIRO & ZEN, and Remove the Seed Tag for GMX & SUSHI on 2024-01-04") == ["ANT", "FIRO", "ZEN"]
    assert f("Binance Will Extend the Monitoring Tag to Include SNT & SUN and Remove the Monitoring Tag for MLN & ZEN on 2024-07-01") == ["SNT", "SUN"]
    assert f("Binance Will Extend the Monitoring Tag to Include STMX & TROY, Remove the Monitoring Tag for CVX & SUN, and Remove the Seed Tag for ARKM on 2025-01-02") == ["STMX", "TROY"]
    assert f("Binance Will Extend the Monitoring Tag to GPS on 2025-03-07") == ["GPS"]
    assert f("Binance Will Extend the Monitoring Tag to Include ACA, D, DATA & FLOW on 2026-01-02") == ["ACA", "D", "DATA", "FLOW"]
    assert f("Binance Will Change the Monitoring Tag Inclusion Frequency to Monthly and Extend the Monitoring Tag to Include AERGO, UFT & VIDT") == ["AERGO", "UFT", "VIDT"]
    assert f("Binance Will Remove the Monitoring Tag for ZEC and the Seed Tag for ENA, PYTH, TAO & W on 2025-07-09") == []
    assert f("Introducing Seed Tags & Monitoring Tags for Tokens with High Volatility and Risks") == []


def _plant(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data, "PROC", tmp_path / "data")
    monkeypatch.setattr(upgrades, "FIRST", tmp_path / "um_first_month.csv")
    monkeypatch.setattr(notices, "OUT", tmp_path / "output" / "notices")
    monkeypatch.setattr(notices, "LISTS", {"f14": tmp_path / "notices_f14.csv", "f5": tmp_path / "notices_f5.csv"})
    (tmp_path / "data").mkdir()
    rows = [  # (catalog, id, release, title, kind, symbol)
        (49, 1, "2024-01-04 07:00:00.250", "Binance Will Extend the Monitoring Tag to Include AAA, NOP & YNG, and Remove the Monitoring Tag for CCC on 2024-01-04", "monitoring", "AAA"),
        (161, 2, "2024-01-08 07:00", "Binance Will Delist AAA, BBB on 2024-01-22", "spot_delist", "AAA"),       # AAA: 4 days after its tag → a follow-up
        (161, 2, "2024-01-08 07:00", "Binance Will Delist AAA, BBB on 2024-01-22", "spot_delist", "BBB"),       # BBB: eligible, F2
        (161, 3, "2024-06-03 03:00", "Binance Futures Will Delist USDⓈ-M AAAUSDT and 1000DDDUSDT Perpetual Contracts (2024-06-05)", "perp_delist", "AAA"),
        (161, 3, "2024-06-03 03:00", "Binance Futures Will Delist USDⓈ-M AAAUSDT and 1000DDDUSDT Perpetual Contracts (2024-06-05)", "perp_delist", "1000DDD"),
        (49, 4, "2026-03-06 08:29", "Binance Will Extend the Monitoring Tag to Include BBB on 2026-03-06", "monitoring", "BBB"),   # F5
        (49, 5, "2026-10-01 08:00", "Binance Will Extend the Monitoring Tag to Include BBB on 2026-10-01", "monitoring", "BBB"),   # after F5
        (48, 6, "2024-02-01 08:00", "Binance Futures Will Launch USDⓈ-M AAAUSDT Perpetual Contract", "perp_launch", "AAA")]
    bn = pd.DataFrame([{"catalog": c, "id": i, "code": f"c{i}", "release": ts(r), "title": t, "kind": k, "symbol": s,
                        "effective": pd.NaT if "(2024-06-05)" not in t else ts("2024-06-05")} for c, i, r, t, k, s in rows])
    monkeypatch.setattr(notices, "announcements", lambda: bn)
    pd.DataFrame({"symbol": ["AAAUSDT", "BBBUSDT", "YNGUSDT", "1000DDDUSDT", "CCCUSDT", "OLDUSDT"],
                  "first_month": ["2023-01", "2023-01", "2023-12", "2023-01", "2023-01", "2021-01"],
                  "last_month": ["2024-06", "", "", "2024-06", "", "2022-05"]}).to_csv(tmp_path / "um_first_month.csv", index=False)
    bars = pd.concat([_bars("AAAUSDT", "2023-01-10", "2024-06-05 09:00"), _bars("BBBUSDT", "2023-01-10", "2026-09-10"), _bars("YNGUSDT", "2023-12-20", "2024-03-01"),
                      _bars("1000DDDUSDT", "2023-01-10", "2024-06-05 09:00")], ignore_index=True)
    bars["symbol"] = bars["symbol"].astype("category")
    bars.to_parquet(tmp_path / "data" / "candles_5m_archive.parquet", index=False)
    monkeypatch.setattr(notices, "member_symbols", lambda: pd.DataFrame({"block": [ts("2024-01-01")], "block_end": [ts("2024-01-31")], "symbol": ["BBBUSDT"]}))
    return bn


def test_events_the_lists_and_the_cells(tmp_path, monkeypatch):
    _plant(tmp_path, monkeypatch)
    E = notices.events()
    w = {(r.kind, r.tick): r.why for r in E.itertuples()}
    assert ("tag", "CCC") not in w                                                        # a tag REMOVED is not an event
    assert w[("tag", "AAA")] == "eligible" and w[("tag", "NOP")].startswith("no USDT perpetual") and w[("tag", "YNG")].startswith("the perpetual younger")
    assert w[("spot_delist", "AAA")].startswith("a follow-up within 7 days") and w[("spot_delist", "BBB")] == "eligible"
    assert w[("perp_delist", "AAA")] == "eligible" and w[("perp_delist", "1000DDD")] == "eligible"
    assert sorted(E[E["tick"] == "BBB"]["why"]) == ["eligible", "eligible", "outside F1 … F5"]
    a = E[(E["kind"] == "tag") & (E["tick"] == "AAA")].iloc[0]
    assert a["t0"] == ts("2024-01-04 07:00:00.250") and a["ts_known"] == a["t0"] and a["n_in_notice"] == 3 and a["fold"] == "F2" and not a["prior_tag"]
    assert bool(E[(E["kind"] == "perp_delist") & (E["tick"] == "AAA")]["prior_tag"].iloc[0]) and E[E["tick"] == "1000DDD"]["symbol"].iloc[0] == "1000DDDUSDT"
    assert bool(E[(E["kind"] == "spot_delist") & (E["tick"] == "BBB")]["member_at_t0"].iloc[0])
    out = tmp_path / "output" / "notices"
    f14, f5 = pd.read_csv(out / "notices_f14.csv"), pd.read_csv(out / "notices_f5.csv")
    assert len(f14) == 4 and len(f5) == 1 and f5["kind"].iloc[0] == "tag"
    assert not {"close", "open", "price", "y", "ret"} & set(f14.columns)                 # the lists hold no price
    for tag in ("f14", "f5"):
        (out / f"notices_{tag}.csv").rename(tmp_path / f"notices_{tag}.csv")
    L = notices.frozen()
    X = notices.cells(L, notices.coverage(L)).set_index(["kind", "symbol"])
    # the perpetual's delisting was released 2024-06-03 03:00 and its title dates the settlement 2024-06-05: a day fits before that day begins, three do not
    assert bool(X.loc[("perp_delist", "AAAUSDT"), "cell_1d"]) and not bool(X.loc[("perp_delist", "AAAUSDT"), "cell_3d"])       # the title's date, not the bars
    assert bool(X.loc[("tag", "AAAUSDT"), "cell_3d"]) and bool(X.loc[("spot_delist", "BBBUSDT"), "cell_3d"]) and bool(X.loc[("tag", "BBBUSDT"), "cell_1d"])
    txt = notices.audit(today=ts("2026-12-08"))
    assert "5 eligible rows" in txt and (out / "audit.json").exists() and (out / "cells.csv").exists()


def test_the_funding_step_counts_the_settlements_fills_a_hole_inside_a_names_extent_and_keeps_every_old_row(tmp_path, monkeypatch):
    """Decision DO's Data line: a name without a settlement in a row's hold is COUNTED (it would pay zero funding silently); the fetch adds
    every settlement the table lacks — a hole inside a name's old extent too — keeps every old row to the digit, leaves out anything stamped
    at or after F5's end, fetches only the lists asked for, and writes nothing when a file fails."""
    import hashlib
    from ft2 import archive
    _plant(tmp_path, monkeypatch)
    notices.events()
    out = tmp_path / "output" / "notices"
    for tag in ("f14", "f5"):
        (out / f"notices_{tag}.csv").rename(tmp_path / f"notices_{tag}.csv")
    L = notices.frozen()
    names14 = set(L[L["list"] == "f14"]["symbol"])
    full = {s: pd.date_range("2023-12-01", "2026-12-01", freq="8h", tz="UTC") for s in set(L["symbol"])}
    a = L[(L["kind"] == "tag") & (L["symbol"] == "AAAUSDT")].iloc[0]
    hole = (full["AAAUSDT"] > a.t0 - pd.Timedelta(days=1)) & (full["AAAUSDT"] < a.t0 + pd.Timedelta(days=2))          # a hole INSIDE the name's extent, over its tag row's hold
    old = pd.DataFrame({"symbol": "AAAUSDT", "ts": full["AAAUSDT"][~hole], "rate": 1e-4, "interval_h": np.int16(8)})   # every other name: no row at all
    path = tmp_path / "data" / "funding_archive.parquet"
    path.parent.mkdir(exist_ok=True)
    old.to_parquet(path, index=False)
    md5 = lambda: hashlib.md5(path.read_bytes()).hexdigest()  # noqa: E731
    before = md5()
    rep = notices.funding()                                                                                             # the count alone: nothing fetched, nothing written
    cov = pd.read_csv(out / "funding.csv")
    assert md5() == before and cov["ok_3d"].sum() == 1 and len(rep["short"]) == len(L) - 1 and "fetch_totals" not in rep            # AAA's June row sits outside the hole
    row = cov[(cov["symbol"] == "AAAUSDT") & (cov["kind"] == "tag")].iloc[0]
    assert row["n_3d"] == 3 and row["gap_h_3d"] > 40                                                                    # the hole takes two of the hold's three days
    calls = []
    counts = {"ok": 1, "skip": 0, "bad": 0, "err": 1, "missing": 0}
    monkeypatch.setattr(archive, "fetch_monthly", lambda kind, sym, sub="", months=None, **k: (calls.append((kind, sym, tuple(months))), dict(counts))[1])
    monkeypatch.setattr(data, "_read_zips", lambda kind, sym, pattern="*.zip", **k: pd.DataFrame({"calc_time": full[sym].as_unit("ms").asi8 + 1, "last_funding_rate": 2e-4, "funding_interval_hours": 8}))
    with pytest.raises(SystemExit):                                                                                     # a file failed: void, the table as it was
        notices.funding(fetch=True, fetch_tags=("f14",))
    assert md5() == before
    counts["err"] = 0
    calls.clear()
    rep = notices.funding(fetch=True, fetch_tags=("f14",))
    assert {c[0] for c in calls} == {"fundingRate"} and {c[1] for c in calls} == names14 and ("fundingRate", "AAAUSDT", ("2024-01", "2024-06")) in calls   # the rows' window months only
    T = pd.read_parquet(path)
    T["symbol"] = T["symbol"].astype(str)
    A = T[T["symbol"] == "AAAUSDT"].set_index("ts")["rate"]
    assert rep["old_rows_identical"] and (A[full["AAAUSDT"][~hole]] == 1e-4).all()                                      # the zips say 2e-4 on those stamps: the old rows stand
    filled = full["AAAUSDT"][hole]
    assert len(filled) > 0 and (A[filled] == 2e-4).all() and (T["ts"].dt.microsecond == 0).all()                        # the hole filled, stamps to the second
    others = T[T["symbol"] != "AAAUSDT"]
    assert set(others["symbol"]) == names14 - {"AAAUSDT"} and (others["ts"] < notices.FUND_END).all() and rep["stamps_at_or_after_F5s_end_left_out"] > 0   # nothing of F6's days comes in
    cov = pd.read_csv(out / "funding.csv")
    assert cov[cov["symbol"].isin(names14)]["ok_3d"].all() and (cov[cov["ok_3d"]]["n_3d"] == 9).all() and (cov[cov["ok_3d"]]["gap_h_3d"] <= 8.0).all()
    assert not {"rate", "close", "price"} & set(cov.columns)                                                            # the count holds no rate and no price
    txt = notices.audit(today=ts("2026-12-09"))
    assert "funding_3d" in txt


def test_a_row_on_a_contract_that_did_not_trade_before_its_notice_is_counted_dead(tmp_path, monkeypatch):
    """The archive keeps flat, volume-less bars after a contract is settled: a frozen row on such a contract has every bar it needs and
    no market. `activity` counts the bars that TRADED in the 24 hours before t0 (volume only, nothing after t0); under half is dead."""
    _plant(tmp_path, monkeypatch)
    notices.events()
    out = tmp_path / "output" / "notices"
    for tag in ("f14", "f5"):
        (out / f"notices_{tag}.csv").rename(tmp_path / f"notices_{tag}.csv")
    path = tmp_path / "data" / "candles_5m_archive.parquet"
    b = pd.read_parquet(path)
    b["symbol"] = b["symbol"].astype(str)
    b.loc[(b["symbol"] == "BBBUSDT") & (b["open_time"] >= ts("2024-01-01")) & (b["open_time"] < ts("2024-02-01")), "volume"] = 0.0          # BBB: settled before its January notice — flat, no trade
    t0 = ts("2024-01-04 07:00:00.250")
    thin = (b["symbol"] == "AAAUSDT") & (b["open_time"] >= t0.floor("5min") - pd.Timedelta(hours=24)) & (b["open_time"] < t0.floor("5min"))
    b.loc[thin & (b["open_time"].dt.minute % 10 == 0), "volume"] = 0.0                                                                      # AAA: thin — every other bar trades (144 of 288): alive
    b.loc[(b["symbol"] == "AAAUSDT") & (b["open_time"] >= t0.floor("5min")), "volume"] = 0.0                                               # nothing after t0 is looked at
    b["symbol"] = b["symbol"].astype("category")
    b.to_parquet(path, index=False)
    L = notices.frozen()
    A = notices.activity(L).set_index(["kind", "symbol", "list"])
    assert A.loc[("tag", "AAAUSDT", "f14"), "traded_24h_before"] == 144 and bool(A.loc[("tag", "AAAUSDT", "f14"), "live"])
    assert A.loc[("spot_delist", "BBBUSDT", "f14"), "traded_24h_before"] == 0 and not A.loc[("spot_delist", "BBBUSDT", "f14"), "live"] and A.loc[("spot_delist", "BBBUSDT", "f14"), "bars_24h_before"] == 288
    assert bool(A.loc[("tag", "BBBUSDT", "f5"), "live"]) and A.loc[("tag", "BBBUSDT", "f5"), "traded_24h_before"] == 288                   # the same name, alive at its 2026 notice
    txt = notices.audit(today=ts("2026-12-09"))
    J = json.loads((out / "audit.json").read_text())
    assert "BBBUSDT 2024-01-08 spot_delist (f14) traded 0" in J["dead_rows"] and not any("tag (f" in r for r in J["dead_rows"]) and "Alive at the notice?" in txt
    assert J["gate_kinds"]["('f14', 'spot_delist')"]["live_of_cells_3d"] == 0 and J["gate_kinds"]["('f14', 'tag')"]["live_of_cells_3d"] == 1
