"""Decision DN1's source audit (`ft2/notices.py`) on planted announcements, a planted contract list and planted bars, no network and no
price: the names a title EXTENDS the Monitoring Tag to (and not the ones it removes a tag from); a token without a live perpetual is out; a
perpetual younger than 30 days is a launch; a second notice on a name inside 7 days is a follow-up whatever its kind; F1 … F4 and F5 go to
their own lists; a perpetual's delisting keeps its contract as written; a contract that stops trading inside a hold has no cell at that
hold; the lists hold no price."""
import pandas as pd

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
