"""Decision DF1: the supply recorder and the free year — planted answers, no network."""
import gzip
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from ft2 import supply


def _rec(tmp_path, monkeypatch):
    monkeypatch.setenv("FT2_ROOT", str(tmp_path))
    monkeypatch.setenv("FT2_SUPPLY_PAUSE", "0")
    spec = importlib.util.spec_from_file_location("supply_live", Path(__file__).resolve().parents[1] / "scripts" / "supply_live.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _answer(url):
    if "coinpaprika" in url:
        return json.dumps([{"id": f"c{i}-coin", "symbol": f"C{i}", "rank": i + 1, "total_supply": 1000.0, "max_supply": 2000.0, "quotes": {"USD": {"price": 2.0, "market_cap": 500.0 + i}}} for i in range(1200)]).encode()
    p = int(url.rsplit("page=", 1)[1])
    return json.dumps([{"id": f"g{p}-{i}", "symbol": f"g{p}{i}", "market_cap_rank": (p - 1) * 250 + i + 1, "current_price": 4.0, "market_cap": 400.0, "circulating_supply": 100.0, "total_supply": 150.0,
                        "max_supply": None, "fully_diluted_valuation": 600.0} for i in range(250)]).encode()


def test_a_day_is_two_files_as_answered_one_log_row_a_source_and_the_table_reads_them_at_their_minute(tmp_path, monkeypatch):
    m = _rec(tmp_path, monkeypatch)
    assert m.main(fetch=_answer) == 0
    files = sorted(p.name for p in m.RAW.glob("*.jsonl.gz"))
    assert [f.split("_")[0] for f in files] == ["coingecko", "coinpaprika"]
    log = pd.read_csv(m.LOG)
    assert list(log["source"]) == ["coinpaprika", "coingecko"] and list(log["coins"]) == [1200, 2000] and set(log["status"]) == {"ok"}
    with gzip.open(m.RAW / files[0], "rt") as g:
        assert sum(1 for _ in g) == 8                                    # one line a page
    T = supply.live_table(m.RAW)
    assert len(T) == 3200 and T["known_at"].nunique() == 1
    cp = T[T["source"] == "coinpaprika"].iloc[0]
    assert cp["circulating"] == pytest.approx(250.0) and cp["total"] == 1000.0     # market cap / price
    cg = T[T["source"] == "coingecko"].iloc[0]
    assert cg["circulating"] == 100.0 and cg["fdv"] == 600.0 and pd.isna(cg["max"])


def test_a_failed_source_leaves_no_file_a_named_log_row_and_exit_one_and_the_other_source_is_kept(tmp_path, monkeypatch):
    m = _rec(tmp_path, monkeypatch)

    def short(url):
        return _answer(url) if "coinpaprika" in url else json.dumps([{"id": "x"}] * 5).encode()      # an error page in a list's clothes
    assert m.main(fetch=short) == 1
    assert [p.name.split("_")[0] for p in m.RAW.glob("*")] == ["coinpaprika"]
    log = pd.read_csv(m.LOG)
    assert log.loc[log["source"] == "coingecko", "status"].iloc[0].startswith("error:") and log.loc[log["source"] == "coinpaprika", "status"].iloc[0] == "ok"


def test_a_file_is_never_overwritten(tmp_path, monkeypatch):
    m = _rec(tmp_path, monkeypatch)
    t0 = m.now()
    m.RAW.mkdir(parents=True)
    m.record("coinpaprika", t0, _answer)
    with pytest.raises(FileExistsError):
        m.record("coinpaprika", t0, _answer)


def test_the_year_resolves_a_shared_ticker_by_rank_and_implies_supply_only_from_a_positive_price_and_cap():
    coins = [{"id": "pepe-old", "symbol": "PEPE", "rank": 0}, {"id": "pepe-pepe", "symbol": "PEPE", "rank": 40, "name": "Pepe"}, {"id": "pepe-fork", "symbol": "PEPE", "rank": 900},
             {"id": "dead-dead", "symbol": "DEAD", "rank": 0, "name": "Dead"}]
    res = supply.resolve(["PEPE", "DEAD", "NONE"], coins).set_index("base")
    assert res.loc["PEPE", "cp_id"] == "pepe-pepe" and res.loc["PEPE", "candidates"] == 3
    assert res.loc["DEAD", "cp_id"] == "dead-dead" and res.loc["DEAD", "rank"] == supply.UNRANKED and not res.loc["NONE", "resolved"]
    hist = {"pepe-pepe": [{"timestamp": "2026-01-01T00:00:00Z", "price": 2.0, "volume_24h": 5, "market_cap": 300}, {"timestamp": "2026-01-02T00:00:00Z", "price": 0.0, "volume_24h": 5, "market_cap": 300},
                          {"timestamp": "2026-01-03T00:00:00Z", "price": 3.0, "volume_24h": 5, "market_cap": 0}], "dead-dead": []}
    T = supply.year_table(res.reset_index(), hist)
    assert len(T) == 3 and set(T["base"]) == {"PEPE"}
    assert T["circ_implied"].iloc[0] == 150.0 and T["circ_implied"].iloc[1:].isna().all()
