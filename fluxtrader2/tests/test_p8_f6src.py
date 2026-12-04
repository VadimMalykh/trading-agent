"""The hourly sources' extension for F6 (`ft2/f6src.py`) on made-up files — no network, no F6 bar but the planted ones.

The month files: a whole month is never touched, a partial one is completed with its kept rows verbatim, a missing one is fetched once,
nothing past F6's end. The row check: appended rows pass; a changed, missing or duplicated row fails; a row never asked for is left out.
The steps, behind the session's guard: Coinbase and Korea end to end on planted month files (a name outside F6's lists is not extended;
a changed old row fails the step and the table is put back byte for byte); Hyperliquid resumed past its `.done` mark by append;
Wikipedia asked only for the days after each file's asked end; spot's orchestration; a list without a name in F6 fetches nothing."""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ft2 import archive, cb_ext as cx, coinbase as cb, f6, f6src as fs, hl as h, hl_ext as hx, krw, spot as sp, spot_ext as sx, wiki as w, wiki_ext as wx

UTC = "UTC"
T = lambda s: pd.Timestamp(s, tz=UTC)      # noqa: E731
OLD_FETCH = "2026-10-19 14:30 UTC"         # the first fetch ran inside October: its month file is partial


def _clock(monkeypatch, when: str = "2027-04-02 12:00") -> None:
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp(when, tz=tz)))


def _session(monkeypatch, tmp_path, names):
    monkeypatch.chdir(tmp_path)
    _clock(monkeypatch)
    monkeypatch.setattr(f6, "names", lambda: list(names))
    monkeypatch.setattr(f6, "frozen", lambda: {})
    monkeypatch.setattr(fs, "MONTHS", ["2026-09", "2026-10", "2026-11", "2026-12", "2027-01", "2027-02", "2027-03"])


def _cb_row(ts, v=1.0):                     # Coinbase: [time, low, high, open, close, volume]
    return [int(ts.timestamp()), v, v + 1.0, v, v + 0.5, 9.0]


def _kr_row(ts, v=1.0):                     # Bithumb / Upbit
    return {"candle_date_time_utc": f"{ts:%Y-%m-%dT%H:%M:%S}", "opening_price": v, "high_price": v + 1.0, "low_price": v, "trade_price": v + 0.5,
            "candle_acc_trade_price": 90.0, "candle_acc_trade_volume": 9.0, "timestamp": int((ts + pd.Timedelta(minutes=59)).timestamp() * 1000)}


def _hours(a, b):
    return pd.date_range(T(a) if isinstance(a, str) else a, T(b) if isinstance(b, str) else b, freq="h", inclusive="left")


def _plant_months(raw: Path, ids, row, idkey: str):
    """September whole; October fetched on the 19th at 14:30 — its file ends at 15:00 and holds the 14:00 bar in progress (value 99)."""
    for i in ids:
        d = raw / i
        d.mkdir(parents=True, exist_ok=True)
        (d / "2026-09.json").write_text(json.dumps({idkey: i, "month": "2026-09", "fetched": OLD_FETCH, "start": str(T("2026-09-01")), "end": str(T("2026-10-01")),
                                                    "rows": [row(t) for t in _hours("2026-09-01", "2026-10-01")]}))
        (d / "2026-10.json").write_text(json.dumps({idkey: i, "month": "2026-10", "fetched": OLD_FETCH, "start": str(T("2026-10-01")), "end": str(T("2026-10-19 15:00")),
                                                    "rows": [row(t) for t in _hours("2026-10-01", "2026-10-19 14:00")] + [row(T("2026-10-19 14:00"), 99.0)]}))


# ---- the month files -------------------------------------------------------------------------------------------------------------------
def test_a_whole_month_is_never_touched_a_partial_one_is_completed_and_a_missing_one_is_fetched_once(tmp_path):
    raw = tmp_path / "raw"
    _plant_months(raw, ["A-USD"], _cb_row, "product")
    held = (raw / "A-USD" / "2026-09.json").read_text()
    first = (raw / "A-USD" / "2026-10.json").read_text()
    calls = []

    def candles(i, a, b):
        calls.append((i, a, b))
        return [_cb_row(t, 5.0) for t in _hours(a - pd.Timedelta(hours=2), b)]                      # the venue answers two hours too many: they are not taken
    start_of = lambda r: pd.Timestamp(int(r[0]), unit="s", tz=UTC)                                   # noqa: E731
    months, until = ["2026-09", "2026-10", "2026-11", "2026-12"], T("2026-11-10")
    assert fs.month_state(raw, ["A-USD", "B-USD"], months, until) == {"ids": 2, "ids_without_a_folder": ["B-USD"], "held": 1, "partial": 1, "missing": 4,
                                                                       "partial_files": {f"2026-10: end {T('2026-10-19 15:00')}, fetched {OLD_FETCH}": 1}, "missing_by_month": {"2026-11": 2, "2026-09": 1, "2026-10": 1}}
    rep = fs.months_extend(raw, ["A-USD"], candles, {"idkey": "product"}, start_of, months, until)
    assert rep["A-USD"] == {"months_held": 1, "months_fetched": 1, "months_completed": 1, "rows": (24 * 13 - 14) + 24 * 9}                # the hours outside a month are not written
    assert calls == [("A-USD", T("2026-10-19 14:00"), T("2026-11-01")), ("A-USD", T("2026-11-01"), until)]            # December begins after `until`: not asked
    assert (raw / "A-USD" / "2026-09.json").read_text() == held and (raw / "A-USD" / f"2026-10.json{fs.BEFORE}").read_text() == first
    j = json.loads((raw / "A-USD" / "2026-10.json").read_text())
    old = json.loads(first)["rows"]
    assert j["rows"][:len(old) - 1] == old[:-1]                                                      # every row the old ingest kept, verbatim
    assert j["rows"][len(old) - 1] == _cb_row(T("2026-10-19 14:00"), 5.0) and len(j["rows"]) == 24 * 31       # the bar in progress is replaced by the closed one
    assert j["end"] == str(T("2026-11-01")) and j["completed"] == {"from": str(T("2026-10-19 14:00")), "first_fetched": OLD_FETCH, "first_end": str(T("2026-10-19 15:00")),
                                                                   "rows_kept": len(old) - 1, "rows_added": 24 * 13 - 14}
    nov = json.loads((raw / "A-USD" / "2026-11.json").read_text())
    assert nov["product"] == "A-USD" and nov["end"] == str(until) and len(nov["rows"]) == 24 * 9 and not (raw / "A-USD" / "2026-12.json").exists()
    n = len(calls)
    assert fs.months_extend(raw, ["A-USD"], candles, {"idkey": "product"}, start_of, months, until)["A-USD"]["months_held"] == 3 and len(calls) == n        # a second pass asks nothing
    assert fs.MONTHS[0] == "2026-06" and fs.MONTHS[-1] == "2027-03" and str(fs.LAST) == "2027-03-15" and set(fs.ACTIONS) == {"srcplan", *fs.STEPS}


# ---- the row check ---------------------------------------------------------------------------------------------------------------------
def test_old_rows_must_come_back_unchanged_and_a_row_never_asked_for_is_left_out():
    ts = pd.date_range(T("2026-10-01"), periods=48, freq="h")
    old = pd.concat([pd.DataFrame({"product": p, "ts": ts, "ts_known": ts + pd.Timedelta(hours=1), "close": np.arange(48.0) + i, "volume": np.nan}) for i, p in enumerate(["A-USD", None])], ignore_index=True)
    more = old.assign(ts=old["ts"] + pd.Timedelta(days=2), ts_known=old["ts_known"] + pd.Timedelta(days=2))
    new = pd.concat([old, more], ignore_index=True).sample(frac=1.0, random_state=0)                # the order is free; NaN equals NaN; a control's key is None
    r = fs.old_rows_same(old, new, "product", "ts", ("ts_known", "close", "volume"))
    assert r["pass"] and r["rows_checked"] == 96 and r["rows_new"] == 192 and r["rows_new_at_or_before_the_old_last_stamp"] == 0
    ch = new.copy()
    ch.loc[ch.index[5], "close"] += 1e-9
    assert fs.old_rows_same(old, ch, "product", "ts", ("ts_known", "close", "volume"))["old_rows_changed"] == 1
    st = new.copy()
    st.loc[st.index[5], "ts_known"] += pd.Timedelta(1, "ns")                                         # a stamp column is compared to the nanosecond
    assert not fs.old_rows_same(old, st, "product", "ts", ("ts_known", "close", "volume"))["pass"]
    gone = fs.old_rows_same(old, new[~((new["product"] == "A-USD") & (new["ts"] == ts[3]))], "product", "ts", ("close",))
    assert gone["old_rows_missing"] == 1 and gone["bad"] == {"A-USD": {"missing": 1}} and not gone["pass"]
    assert not fs.old_rows_same(old, pd.concat([new, new.iloc[:1]]), "product", "ts", ("close",))["pass"]                               # a doubled key
    filled = new.assign(close=np.where(new["ts"] >= ts[40], 7.0, new["close"]))                      # the rows after the cut may differ …
    r = fs.old_rows_same(old, filled, "product", "ts", ("close",), until=ts[39])
    assert r["pass"] and r["old_rows_never_asked_for"] == 16 and r["rows_checked"] == 80
    per_row = pd.Series(np.where(old["product"].isna(), ts[39], pd.NaT), index=old.index)            # … one cut a row; no cut = never asked
    r = fs.old_rows_same(old, filled, "product", "ts", ("close",), until=per_row)
    assert r["pass"] and r["old_rows_never_asked_for"] == 48 + 8 and not fs.old_rows_same(old, filled, "product", "ts", ("close",))["pass"]


# ---- Coinbase and Korea, end to end ------------------------------------------------------------------------------------------------------
def _venue_candles(row):
    calls = []

    def candles(i, a, b):
        calls.append((i, a, b))
        return [row(t, 5.0) for t in _hours(a, b)]
    return candles, calls


def test_coinbase_is_extended_for_the_kept_names_of_f6_and_a_changed_old_row_puts_the_table_back(tmp_path, monkeypatch):
    a, b = cx.r62_list()["kept"][:2]
    pa, pb = f"{cb.base(a)}-USD", f"{cb.base(b)}-USD"
    _session(monkeypatch, tmp_path, [a, "NEWCOINUSDT"])                                              # `b` is kept by R62 and not in F6; NEWCOIN is in F6 and on no frozen list
    monkeypatch.setattr(cb, "RAW", tmp_path / "raw" / "coinbase")
    monkeypatch.setattr(cb, "MEMBERS_PARQUET", tmp_path / "data" / "coinbase_1h_members.parquet")
    monkeypatch.setattr(cx, "r62_list", lambda: {"kept": [a, b]})
    _plant_months(cb.RAW, [pa, pb, cb.CONTROL], _cb_row, "product")
    U = cb.universe("members")
    cb.ingest(U=U)
    before = cb.load(U["parquet"])
    assert before["ts"].max() == T("2026-10-19 13:00") and set(before["product"]) == {pa, pb, cb.CONTROL}       # the bar in progress was never a row
    plan = fs.srcplan()["coinbase"]                                                                  # any day; F6's lists not frozen: the whole list
    assert plan["held"] == 3 and plan["partial"] == 3 and plan["missing"] == 15 and plan["table_last"].startswith("2026-10-19 13:00") and plan["kept"] == 2
    candles, calls = _venue_candles(_cb_row)
    with pytest.raises(SystemExit, match="a look is the read"):
        _clock(monkeypatch, "2027-03-31 12:00")
        fs.coinbase(candles)
    _clock(monkeypatch)
    rep = fs.coinbase(candles)
    assert rep["pass"] and rep["kept_by_r62_among_f6"] == 1 and rep["products"] == 2 and {c[0] for c in calls} == {pa, cb.CONTROL} and len(calls) == 2 * 6
    assert max(c[2] for c in calls) == f6.END and rep["old_rows"]["rows_checked"] == len(before) and rep["old_rows"]["rows_new_at_or_before_the_old_last_stamp"] == 0
    new = cb.load(U["parquet"])
    last = new.groupby("product")["ts"].max()
    assert last[pa] == last[cb.CONTROL] == f6.END - pd.Timedelta(hours=1) and last[pb] == T("2026-10-19 13:00")
    assert new.loc[(new["product"] == pa) & (new["ts"] == T("2026-10-19 14:00")), "close"].item() == 5.5                                # the closed bar, not the 99 in progress
    pd.testing.assert_frame_equal(new.merge(before[["product", "ts"]], on=["product", "ts"]).sort_values(["product", "ts"]).reset_index(drop=True),
                                  before.sort_values(["product", "ts"]).reset_index(drop=True))
    assert rep["reach"]["reaching"] == 2 and f6.src_line() == {"spot": None, "coinbase": True, "korea": None, "hl": None, "wiki": None}
    assert fs.coinbase(candles)["fetch_totals"]["months_held"] == 2 * 7 and len(calls) == 12         # a second run: nothing asked, still against the first before-copy

    # a row the table held comes back changed (a whole month's file is not what it was): the step fails and the table is the before-copy again
    f = cb.RAW / pa / "2026-09.json"
    j = json.loads(f.read_text())
    j["rows"][10][4] += 0.25
    f.write_text(json.dumps(j))
    mid = U["parquet"].read_bytes()
    Path(fs.before_copy(U["parquet"])).write_bytes(mid)                                              # the session's before-copy: the table as it stands now
    with pytest.raises(SystemExit) as e:
        fs.coinbase(candles)
    rec = json.loads((f6.OUT / "src_coinbase.json").read_text())
    assert e.value.code == 2 and rec["old_rows"]["old_rows_changed"] == 1 and rec["old_rows"]["bad"] == {pa: {"changed": 1}} and rec["tables_put_back"] == [str(U["parquet"])]
    assert U["parquet"].read_bytes() == mid and f6.src_line()["coinbase"] is False


def test_korea_is_extended_with_btc_and_the_control_and_an_error_leaves_the_table_as_it_was(tmp_path, monkeypatch):
    a = cx.r64_list(Path(cx.__file__).with_name("krw_members_r64.csv"))["kept"][0]
    _session(monkeypatch, tmp_path, [a])
    monkeypatch.setattr(cx, "r64_list", lambda: {"kept": [a]})
    U = krw.universe("bithumb")
    mk = {sym: m for m, sym in U["markets"].items() if sym}[a]
    _plant_months(U["raw"], [mk, "KRW-BTC", krw.CONTROL], _kr_row, "market")
    krw.ingest(U)
    before = U["parquet"].read_bytes()

    def down(i, a_, b_):
        raise RuntimeError("the venue is down")
    with pytest.raises(SystemExit):
        fs.korea(candles=down)
    rec = json.loads((f6.OUT / "src_korea.json").read_text())
    assert rec["pass"] is False and "the venue is down" in rec["error"] and U["parquet"].read_bytes() == before
    candles, calls = _venue_candles(_kr_row)
    rep = fs.korea(candles=candles)
    assert rep["pass"] and rep["markets"] == 3 and {c[0] for c in calls} == {mk, "KRW-BTC", krw.CONTROL} and rep["reach"]["reaching"] == 3
    new = krw.load(U["parquet"])
    assert new["ts"].max() == f6.END - pd.Timedelta(hours=1) and len(new) == 3 * len(_hours("2026-09-01", f6.END)) and rep["old_rows"]["old_rows_changed"] == 0


def test_a_list_with_no_name_in_f6_fetches_nothing_and_passes(tmp_path, monkeypatch):
    a = cx.r62_list()["kept"][0]
    _session(monkeypatch, tmp_path, ["NEWCOINUSDT"])
    monkeypatch.setattr(cb, "RAW", tmp_path / "raw" / "coinbase")
    monkeypatch.setattr(cb, "MEMBERS_PARQUET", tmp_path / "data" / "coinbase_1h_members.parquet")
    _plant_months(cb.RAW, [f"{cb.base(a)}-USD", cb.CONTROL], _cb_row, "product")
    cb.ingest(U=cb.universe("members"))
    before = cb.MEMBERS_PARQUET.read_bytes()
    candles, calls = _venue_candles(_cb_row)
    rep = fs.coinbase(candles)
    assert rep["pass"] and rep["kept_by_r62_among_f6"] == 0 and not calls and "fetch" not in rep and cb.MEMBERS_PARQUET.read_bytes() == before


# ---- Hyperliquid -------------------------------------------------------------------------------------------------------------------------
def _kline_zip(path: Path, hours, v=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(f"{int(t.timestamp() * 1e6)},{v},{v},{v},{v},0,{int((t + pd.Timedelta(hours=1)).timestamp() * 1e6) - 1},0,0,0,0,0" for t in hours)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(path.name.replace(".zip", ".csv"), rows + "\n")
    path.with_suffix(".zip.ok").touch()


def test_hyperliquid_resumes_past_its_done_mark_by_append_and_the_premium_months_come_in(tmp_path, monkeypatch):
    _session(monkeypatch, tmp_path, ["AAAUSDT"])
    monkeypatch.setattr(h, "RAW", tmp_path / "raw" / "hl")
    monkeypatch.setattr(h, "PARQUET", tmp_path / "data" / "hl_funding_1h.parquet")
    monkeypatch.setattr(h, "BN_PARQUET", tmp_path / "data" / "premium_1h.parquet")
    monkeypatch.setattr(h, "PAUSE", 0.0)
    monkeypatch.setattr(archive, "ROOT", tmp_path / "raw" / "binance")
    monkeypatch.setattr(hx, "r69_list", lambda: {"kept": ["AAAUSDT", "BBBUSDT"]})
    (h.RAW / "funding").mkdir(parents=True)
    (h.RAW / "symbols_20261001.json").write_text(json.dumps({"rows": [{"symbol": s, "coin": s[:3], "listed": True, "delisted": False, "mult": 1.0} for s in ("AAAUSDT", "BBBUSDT")]}))
    ms = lambda t: int(t.timestamp() * 1000) + 37                                                    # noqa: E731 — a settlement stamps a few ms after the hour
    old_hours = _hours("2026-09-01", "2026-09-11")
    for coin in ("AAA", "BBB"):
        (h.RAW / "funding" / f"{coin}.json").write_text(json.dumps({"coin": coin, "rows": [{"time": ms(t), "fundingRate": "0.0001", "premium": "0.0002", "coin": coin} for t in old_hours]}))
        (h.RAW / "funding" / f"{coin}.done").touch()
        _kline_zip(archive.ROOT / h.BN_KIND / f"{coin}USDT" / f"{coin}USDT-1h-2026-09.zip", _hours("2026-09-01", "2026-10-01"))
    h.ingest(path=h.PARQUET)
    h.bnprem_ingest(path=h.BN_PARQUET)
    old_file = json.loads((h.RAW / "funding" / "AAA.json").read_text())["rows"]
    posts = []

    def post(payload, **kw):
        posts.append(payload)
        hrs = _hours("2026-09-01", f6.END + pd.Timedelta(hours=1))
        return [{"time": ms(t), "fundingRate": "0.0003", "premium": "0.0004", "coin": payload["coin"]} for t in hrs if payload["startTime"] <= ms(t) <= payload["endTime"]][:h.PAGE]
    monkeypatch.setattr(h, "_post", post)
    asked = {}

    def monthly(kind, symbol, sub="", months=None, market="futures/um", root=None):
        asked[symbol] = (kind, sub, list(months))
        _kline_zip(archive.ROOT / kind / symbol / f"{symbol}-{sub}-2026-10.zip", _hours("2026-10-01", "2026-11-01"), 2.0)
        return {"ok": 1, "skip": 1, "bad": 0, "err": 0, "missing": len(months) - 2}
    daily = []
    monkeypatch.setattr(archive, "fetch_monthly", monthly)
    monkeypatch.setattr(archive, "fetch_daily", lambda kind, symbol, start, end, sub="", **kw: daily.append((kind, symbol, str(start), str(end), sub)) or {"ok": 0, "missing": 15})
    rep = fs.hl()
    assert rep["pass"] and rep["kept_by_r69_among_f6"] == 1 and {p["coin"] for p in posts} == {"AAA"} and posts[0]["startTime"] == ms(old_hours[-1]) + 1
    assert asked == {"AAAUSDT": (h.BN_KIND, "1h", fs.MONTHS)} and daily == [(h.BN_KIND, "AAAUSDT", "2027-03-01", "2027-03-15", "1h")]
    rows = json.loads((h.RAW / "funding" / "AAA.json").read_text())["rows"]
    assert rows[:len(old_file)] == old_file and rows[len(old_file)]["fundingRate"] == "0.0003" and (h.RAW / "funding" / "AAA.done").exists()      # appended: no old row rewritten
    assert json.loads((h.RAW / "funding" / "BBB.json").read_text())["rows"][-1]["time"] == ms(old_hours[-1])                                 # not in F6: not asked
    d = h.load(h.PARQUET)
    last = d.groupby("symbol")["ts"].max()
    assert last["AAAUSDT"] == f6.END - pd.Timedelta(hours=1) and last["BBBUSDT"] == old_hours[-1] and rep["old_rows"]["rows_checked"] == 2 * len(old_hours) and rep["old_rows_whose_frozen_mark_changed"] == 0
    bn = pd.read_parquet(h.BN_PARQUET)
    assert bn.loc[bn["symbol"] == "AAAUSDT", "ts"].max() == T("2026-10-31 23:00") and rep["old_rows_bnprem"]["pass"] and rep["reach"]["reaching"] == 1 and rep["reach_bnprem"]["reaching"] == 0


# ---- Wikipedia ---------------------------------------------------------------------------------------------------------------------------
def _wiki_world(tmp_path, monkeypatch):
    _session(monkeypatch, tmp_path, ["AAAUSDT"])
    monkeypatch.setattr(w, "RAW", tmp_path / "raw" / "wikipedia")
    monkeypatch.setattr(w, "PARQUET", tmp_path / "data" / "wiki_views.parquet")
    monkeypatch.setattr(w, "ARTICLES", tmp_path / "articles.csv")
    monkeypatch.setattr(w, "PAUSE", 0.0)
    pd.DataFrame({"base": ["AAA", "BBB"], "article": ["Aaa coin", "Bbb coin"], "source": ["own", "own"]}).to_csv(w.ARTICLES, index=False)
    monkeypatch.setattr(w, "bases", lambda: pd.DataFrame({"base": ["AAA", "BBB"], "symbols": ["AAAUSDT", "BBBUSDT"]}))
    monkeypatch.setattr(wx, "names_r72", lambda members=None: {"names": ["AAAUSDT"], "article": {"AAAUSDT": "Aaa coin"}})
    (w.RAW / "pageviews").mkdir(parents=True)
    days = pd.date_range("2026-08-01", "2026-10-28", freq="D")
    for title, v in (("Aaa coin", 100), ("AaaCoin", 3), ("Bbb coin", 50)):
        w._pv_file(title).write_text(json.dumps({"article": title, "asked": ["2021120100", "2026102800"], "fetched": "2026-10-29 03:00", "items": [{"t": f"{d:%Y%m%d}", "v": v} for d in days]}))
    (w.RAW / "redirects.json").write_text(json.dumps({"Aaa coin": ["AaaCoin"], "Bbb coin": []}))
    (w.RAW / "created.json").write_text(json.dumps({"Aaa coin": "2026-08-01T00:00:00Z", "Bbb coin": "2026-08-01T00:00:00Z"}))
    w.ingest(w.START, "2026-11-01")                                                                  # the table was built three days after the fetch: 10-29 … 10-31 are zeros nobody asked for
    urls = []

    def get(u, **kw):
        urls.append(u)
        a_, b_ = u.rstrip("/").split("/")[-2:]
        return {"items": [{"timestamp": f"{d:%Y%m%d}00", "views": 7} for d in pd.date_range(pd.Timestamp(a_[:8]) - pd.Timedelta(days=1), b_[:8], freq="D")]}      # a day too many: not taken
    return get, urls


def test_wikipedia_is_asked_only_for_the_days_after_each_files_asked_end(tmp_path, monkeypatch):
    get, urls = _wiki_world(tmp_path, monkeypatch)
    old_table = w.load()
    assert old_table["day"].max() == T("2026-10-31") and int(old_table.loc[old_table["day"] > T("2026-10-28"), "present"].sum()) == 0
    old_items = json.loads(w._pv_file("Aaa coin").read_text())["items"]
    rep = fs.wiki(get)
    assert rep["pass"] and rep["fetch"] == {"ok": 2, "empty": 0, "skip": 0, "err": 0, "nofile": 0} and rep["titles"] == 2 and rep["old_asked_ends"] == {"2026-10-28": 2}
    assert len(urls) == 2 and all(u.endswith("/daily/2026102900/2027031500") for u in urls) and not any("Bbb" in u for u in urls)
    j = json.loads(w._pv_file("Aaa coin").read_text())
    assert j["items"][:len(old_items)] == old_items and j["items"][len(old_items)] == {"t": "20261029", "v": 7} and j["asked"] == ["2021120100", "2027031500"] and j["items"][-1]["t"] == "20270315"
    assert rep["old_rows"]["old_rows_never_asked_for"] == 2 * 3 and rep["old_rows"]["old_rows_changed"] == 0 and rep["old_rows"]["rows_checked"] == len(old_table) - 6
    new = w.load()
    a_ = new[new["symbol"] == "AAAUSDT"].set_index("day")
    assert a_.index.max() == T("2027-03-15") and a_.loc[T("2026-10-29"), "views"] == 14 and bool(a_.loc[T("2026-10-29"), "present"]) and a_.loc[T("2026-10-28"), "views"] == 103
    b_ = new[new["symbol"] == "BBBUSDT"].set_index("day")
    assert not b_.loc[T("2026-10-29"):, "present"].any() and rep["reach"]["reaching"] == 1          # not in F6: its file is not extended
    assert fs.wiki_extend_title("Aaa coin", "2027031500", get) == "skip" and fs.wiki_extend_title("No such title", "2027031500", get) == "nofile" and len(urls) == 2


def test_a_wikipedia_error_fails_the_step_and_puts_the_table_back(tmp_path, monkeypatch):
    _, _ = _wiki_world(tmp_path, monkeypatch)
    before = w.PARQUET.read_bytes()

    def down(u, **kw):
        raise RuntimeError("wiki: 503")
    with pytest.raises(SystemExit):
        fs.wiki(down)
    rec = json.loads((f6.OUT / "src_wiki.json").read_text())
    assert rec["fetch"]["err"] == 2 and rec["pass"] is False and w.PARQUET.read_bytes() == before and f6.src_line()["wiki"] is False


# ---- spot: the orchestration (its fetcher and ingest are the module's own, tested in test_p8_spot.py) --------------------------------------
def test_spot_asks_the_archive_for_the_kept_names_months_and_the_last_months_days(tmp_path, monkeypatch):
    _session(monkeypatch, tmp_path, ["AAAUSDT"])
    monkeypatch.setattr(sp, "PARQUET", tmp_path / "data" / "spot_1h.parquet")
    monkeypatch.setattr(sx, "r68_list", lambda: {"kept": ["AAAUSDT", "BBBUSDT"]})
    monkeypatch.setattr(sp, "universe", lambda listed_only=False, only=None: {s[:-4] + "USDT": s for s in (only or ["AAAUSDT", "BBBUSDT"])})

    def table(hours_a, hours_b=()):
        parts = []
        for s, hrs in (("AAAUSDT", hours_a), ("BBBUSDT", hours_b)):
            ts = pd.DatetimeIndex(hrs)
            parts.append(pd.DataFrame({"spot_symbol": s, "symbol": s, "ts": ts, "ts_known": ts + pd.Timedelta(hours=1), **{c: 1.0 for c in ("open", "high", "low", "close", "volume", "quote_volume")},
                                       "count": 5, "taker_buy_volume": 0.5, "taker_buy_quote_volume": 0.5}))
        return pd.concat(parts, ignore_index=True)[sp.COLS]
    sp.PARQUET.parent.mkdir(parents=True)
    old = _hours("2026-09-01", "2026-10-01")
    table(old, old).to_parquet(sp.PARQUET, index=False)
    seen = {}

    def fetch(start, end, listed_only=False, only=None):
        seen["monthly"] = (start, end, listed_only, list(only))
        return {"symbols": 1, "ok": 9, "skip": 1, "bad": 0, "err": seen.get("err", 0), "missing": 0}

    def ingest(listed_only=True, only=None, path=None):
        table(_hours("2026-09-01", f6.END), old).to_parquet(path, index=False)
        return {"rows": 1}
    monkeypatch.setattr(sp, "fetch", fetch)
    monkeypatch.setattr(sp, "ingest", ingest)
    monkeypatch.setattr(archive, "fetch_daily", lambda kind, symbol, start, end, sub="", market="futures/um", root=None: seen.setdefault("daily", (kind, symbol, str(start), str(end), sub, market, root)) and {"ok": 15})
    rep = fs.spot()
    assert rep["pass"] and seen["monthly"] == ("2026-09-01", "2027-03-15", True, ["AAAUSDT"]) and seen["daily"] == ("klines", "AAAUSDT", "2027-03-01", "2027-03-15", "1h", "spot", sp.RAW)
    assert rep["old_rows"]["rows_checked"] == 2 * len(old) and rep["reach"] == {"names": 1, "with_rows": 1, "reaching": 1, "without_rows": [], "ending_early": {}}
    seen["err"] = 1                                                                                  # the fetch gave up on one file: the step fails whole, the table is put back
    with pytest.raises(SystemExit):
        fs.spot()
    rec = json.loads((f6.OUT / "src_spot.json").read_text())
    assert rec["fetch_errors"] == 1 and rec["old_rows"]["pass"] and not rec["pass"] and sp.PARQUET.read_bytes() == fs.before_copy(sp.PARQUET).read_bytes()
    seen["err"] = 0
    monkeypatch.setattr(sp, "ingest", lambda listed_only=True, only=None, path=None: table(_hours("2026-09-02", f6.END), old).to_parquet(path, index=False))      # a day of old rows gone
    before = fs.before_copy(sp.PARQUET).read_bytes()
    with pytest.raises(SystemExit):
        fs.spot()
    assert json.loads((f6.OUT / "src_spot.json").read_text())["old_rows"]["old_rows_missing"] == 24 and sp.PARQUET.read_bytes() == before
