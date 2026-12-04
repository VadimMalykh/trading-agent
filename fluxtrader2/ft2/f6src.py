"""R91's Forecast line on F6 — "each hourly source extended in TIME by its own fetcher for the names its FROZEN list keeps (no list
extended)": `ft2 f6 srcplan | spot | coinbase | korea | hl | wiki` (scripts/r91_chain.sh data: after the Data line, before the cover).

Written 2026-12-04 and tested on planted files only (tests/test_p8_f6src.py). Nothing here reads a label, a forecast or a value of F6
before the session: every action but `srcplan` refuses until `f6.SESSION`; `srcplan` reads file names, the month files' `fetched` and
`end` fields, the title files' `asked` and last item day, each table's last stamp — never a value.

One rule for the five: every row a table held before comes back unchanged (checked against data/<table>_before_f6.parquet), or the step
FAILS, the table is put back from its before-copy and the source stays as it was — absent past its table's end, which R91's Forecast
line allows ("an hourly source that cannot be extended is left absent, named in the read, and the read stands"). A failed step never
stops the session: the chain runs these steps soft and `f6.build` records each step's outcome (`f6.src_line`). A fetch that gave up on
a file or a coin fails the step whole (no source half-extended); the files it did bring stay, so a relaunch of the chain picks it up.

spot      the archive's monthly 1h spot klines of MONTHS, and the last month's days as daily files, for R68's kept names among F6's;
          `spot.ingest`.
coinbase  Coinbase's hourly candles for R62's kept names among F6's and the control USDT-USD, by `months_extend`; `coinbase.ingest`.
korea     Bithumb's hourly candles for R64's kept names among F6's, KRW-BTC and KRW-USDT, by `months_extend`; `krw.ingest`.
hl        Hyperliquid's settlement rows for R69's kept names among F6's — `hl.fetch` resumed from each file's last stamp (the `.done`
          mark removed: rows are appended, none rewritten) — and Binance's 1h premium index of MONTHS with the last month's days.
wiki      the daily views of the strict articles of F6's coins and of their redirects, appended after each title file's own asked end
          (`wiki_extend_title`: no day a file was asked for before is asked again); `wiki.ingest`.

`months_extend` (Coinbase, Korea): a month file that holds its whole month is never touched; a month not on disk is fetched once; a
PARTIAL month (the file's `end` is before the month's end — the month the first fetch ran in) is completed: the rows the old ingest
kept (start + 1 h ≤ the first `fetched`) stay verbatim, the hours from there on are fetched, the first file stays beside as
`<month>.json.before_f6`.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import archive, f6

HOUR = pd.Timedelta("1h")
LAST = (f6.END - pd.Timedelta(days=1)).date()                               # F6's last day
MONTHS = archive.months_between(f6.GRIDS_START.date(), LAST)                 # the hourly grids' start (R91's Forecast line) … F6's last month
STEPS = ("spot", "coinbase", "korea", "hl", "wiki")
BEFORE = ".before_f6"                                                        # a completed month's first file: <month>.json.before_f6


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _dump(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def kept(frozen_list: list[str]) -> list[str]:
    """The frozen list's names among F6's members — the list is never extended; a name first screened in F6 has the source absent."""
    N = set(f6.names())
    return [s for s in frozen_list if s in N]


def _tot(fetch: dict) -> dict:
    keys = sorted({k for v in fetch.values() for k in v})
    return {k: int(sum(v.get(k, 0) for v in fetch.values())) for k in keys}


def _errors(*counts: dict | None) -> int:
    """Files or coins a fetch gave up on (`err`, `bad`) — the step then fails whole and a re-run picks them up; a month the archive does
    not list (`missing`: a delisted name) is not an error."""
    return int(sum(c.get("err", 0) + c.get("bad", 0) for c in counts if c))


# ---- the row check ---------------------------------------------------------------------------------------------------------------------
def before_copy(table: Path | str) -> Path:
    """data/<table>_before_f6.parquet — made once: a second run of a step still checks against the table as the session found it."""
    table = Path(table)
    dst = table.with_name(f"{table.stem}_before_{f6.TAG}.parquet")
    if not dst.exists():
        tmp = dst.with_suffix(".tmp")
        shutil.copy2(table, tmp)
        os.replace(tmp, dst)
    return dst


def _ns(x) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(x, utc=True)).as_unit("ns")


def _norm(d: pd.DataFrame, key: str, tcol: str, cols: tuple[str, ...]) -> pd.DataFrame:
    k = d[key].astype(object)
    out = pd.DataFrame({"k": np.where(pd.isna(k), "", k.astype(str)), "t": _ns(d[tcol])})          # a control's rows carry no symbol: the key column is the venue's own id
    for c in cols:
        out[c] = _ns(d[c]).asi8 if pd.api.types.is_datetime64_any_dtype(d[c]) else d[c].to_numpy()
    return out


def old_rows_same(old: pd.DataFrame, new: pd.DataFrame, key: str, tcol: str, cols: tuple[str, ...], until=None) -> dict:
    """Every (key, stamp) row of `old` is in `new` with identical `cols` (NaN equal to NaN, a stamp column compared to the nanosecond).
    `until` — a stamp, or one per old row — leaves the old rows after it out of the check and counts them (Wikipedia: a day past a title
    file's asked end was never asked for; its row is a zero the ingest wrote, not data)."""
    o, n = _norm(old, key, tcol, cols), _norm(new, key, tcol, cols)
    not_asked = 0
    if until is not None:
        lim = _ns(pd.Series(until).to_numpy()) if np.ndim(until) else _utc(until)
        asked = np.asarray(o["t"] <= lim)                                                           # NaT: not asked
        not_asked, o = int((~asked).sum()), o[asked].reset_index(drop=True)
    dup = int(n.duplicated(["k", "t"]).sum())
    both = o.merge(n, on=["k", "t"], how="inner", suffixes=("", "__n"))                              # inner: no NaN is put into a column, so the dtypes stand
    diff = np.zeros(len(both), dtype=bool)
    for c in cols:
        u, v = both[c].to_numpy(), both[f"{c}__n"].to_numpy()
        diff |= ~((u == v) | (pd.isna(u) & pd.isna(v)))
    gone = o[["k", "t"]].merge(n[["k", "t"]].drop_duplicates(), on=["k", "t"], how="left", indicator=True)
    gone = gone[gone["_merge"] == "left_only"]
    old_last = o["t"].max() if len(o) else None
    inside = int((n["t"] <= old_last).sum()) - (len(o) - len(gone)) if len(o) else 0
    bad = {**{k: {"changed": int(v)} for k, v in both.loc[diff, "k"].value_counts().head(20).items()},
           **{k: {"missing": int(v)} for k, v in gone["k"].value_counts().head(20).items()}}
    return {"rows_checked": int(len(o)), "rows_new": int(len(n)), "old_rows_missing": int(len(gone)), "old_rows_changed": int(diff.sum()), "old_rows_never_asked_for": not_asked,
            "duplicate_keys_new": dup, "rows_new_at_or_before_the_old_last_stamp": inside, "old_last": str(old_last), "new_last": str(n["t"].max()) if len(n) else None,
            "bad": bad, "pass": bool(len(gone) == 0 and not diff.any() and dup == 0)}


def check(before: Path, table: Path | str, key: str, tcol: str, cols: tuple[str, ...], until=None) -> dict:
    c = [key, tcol, *cols]
    return old_rows_same(pd.read_parquet(before, columns=c), pd.read_parquet(table, columns=c), key, tcol, cols, until)


def _last(table: Path | str, key: str, tcol: str) -> pd.Series:
    d = pd.read_parquet(table, columns=[key, tcol])
    return pd.Series(_ns(d[tcol])).groupby(d[key].astype(str).to_numpy()).max()


def _step(name: str, tables: list[Path], body) -> dict:
    """The before-copies, `body(rep, before_of)`, the record. A failed check or an error puts every table back as the session found it."""
    f6._after(name)
    f6.frozen()
    rep: dict = {"source": name, "started": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "months": [MONTHS[0], MONTHS[-1]]}
    before: dict[Path, Path] = {}
    try:
        for t in tables:
            before[Path(t)] = before_copy(t)
        body(rep, before)
    except (Exception, SystemExit) as e:                                                             # noqa: BLE001 — the source stays as it was; the session goes on
        rep.update({"pass": False, "error": repr(e)[:500]})
    rep["pass"] = bool(rep.get("pass"))
    if not rep["pass"]:
        for t, b in before.items():
            shutil.copy2(b, t)
        rep["tables_put_back"] = [str(t) for t in before]
    f6._write(f"src_{name}", rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "fetch"}, indent=1, default=str), flush=True)
    if not rep["pass"]:
        print(f"f6 {name}: NOT extended — the table is as the session found it; the source goes absent past its last stamp (R91's Forecast line), the session goes on", flush=True)
        raise SystemExit(2)
    return rep


# ---- the month files (Coinbase, Korea) ---------------------------------------------------------------------------------------------------
def month_state(raw: Path, ids: list[str], months: list[str] | None = None, until: pd.Timestamp | None = None) -> dict:
    """No value read: per id and month `held` (the file reaches the month's end or `until`), `partial` (its `end` is earlier), `missing`."""
    months, until = MONTHS if months is None else months, f6.END if until is None else until
    out = {"ids": len(ids), "ids_without_a_folder": sorted(i for i in ids if not (raw / i).exists())[:40], "held": 0, "partial": 0, "missing": 0, "partial_files": {}, "missing_by_month": {}}
    for i in ids:
        for m in months:
            m0 = pd.Timestamp(f"{m}-01", tz="UTC")
            if m0 >= until:
                continue
            f = raw / i / f"{m}.json"
            if not f.exists():
                out["missing"] += 1
                out["missing_by_month"][m] = out["missing_by_month"].get(m, 0) + 1
                continue
            j = json.loads(f.read_text())
            if _utc(j["end"]) >= min(m0 + pd.offsets.MonthBegin(1), until):
                out["held"] += 1
            else:
                out["partial"] += 1
                k = f"{m}: end {j['end']}, fetched {j['fetched']}"
                out["partial_files"][k] = out["partial_files"].get(k, 0) + 1
    return out


def months_extend(raw: Path, ids: list[str], candles, head: dict, start_of, months: list[str] | None = None, until: pd.Timestamp | None = None) -> dict:
    """Per id and month up to `until` (F6's end): see the module's last paragraph. `candles(id, a, b)` returns the venue's rows with start
    in [a, b); `start_of(row)` a row's start."""
    months, until = MONTHS if months is None else months, f6.END if until is None else until
    now = f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC"
    rep = {}
    for i in ids:
        d = raw / i
        d.mkdir(parents=True, exist_ok=True)
        c = {"months_held": 0, "months_fetched": 0, "months_completed": 0, "rows": 0}
        for m in months:
            m0 = pd.Timestamp(f"{m}-01", tz="UTC")
            m1 = min(m0 + pd.offsets.MonthBegin(1), until)
            if m0 >= until:
                continue
            f = d / f"{m}.json"
            if not f.exists():
                rows = [r for r in candles(i, m0, m1) if m0 <= start_of(r) < m1]
                _dump(f, {**{k: v for k, v in head.items() if k != "idkey"}, head["idkey"]: i, "month": m, "fetched": now, "start": str(m0), "end": str(m1), "rows": rows})
                c["months_fetched"] += 1
                c["rows"] += len(rows)
                continue
            j = json.loads(f.read_text())
            if _utc(j["end"]) >= m1:
                c["months_held"] += 1
                continue
            fetched0 = pd.Timestamp(j["fetched"].replace(" UTC", ""), tz="UTC")
            a = min(_utc(j["end"]), fetched0.floor("h"))                                             # the first hour the old ingest did not keep
            old = [r for r in j["rows"] if start_of(r) + HOUR <= fetched0]                           # the ingest's own rule: a bar in progress at the fetch is not a row
            new = [r for r in candles(i, a, m1) if a <= start_of(r) < m1]
            if not (d / f"{m}.json{BEFORE}").exists():
                shutil.copy2(f, d / f"{m}.json{BEFORE}")
            _dump(f, {**j, "fetched": now, "end": str(m1), "rows": old + new,
                      "completed": {"from": str(a), "first_fetched": j["fetched"], "first_end": j["end"], "rows_kept": len(old), "rows_added": len(new)}})
            c["months_completed"] += 1
            c["rows"] += len(new)
        rep[i] = c
        print(f"f6 {head['idkey']} {i}: {c}", flush=True)
    return rep


# ---- the five steps ----------------------------------------------------------------------------------------------------------------------
def spot() -> dict:
    from . import spot as sp, spot_ext as sx

    def body(rep, before):
        K = kept(sx.r68_list()["kept"])
        rep["kept_by_r68_among_f6"] = len(K)
        if K:                                                                                        # `only=[]` would mean every symbol of the listing
            mp = sp.universe(True, K)
            rep["fetch"] = sp.fetch(f"{MONTHS[0]}-01", str(LAST), listed_only=True, only=K)
            rep["fetch_daily"] = _tot({s: archive.fetch_daily("klines", s, LAST.replace(day=1), LAST, sub=sp.INTERVAL, market="spot", root=sp.RAW) for s in mp})
            f6._write("src_spot", rep)                                                               # before the ingest: a killed ingest leaves the fetch's record
            rep["ingest"] = sp.ingest(listed_only=True, path=sp.PARQUET)
        rep["old_rows"] = check(before[sp.PARQUET], sp.PARQUET, "spot_symbol", "ts", ("ts_known", "open", "high", "low", "close", "volume", "quote_volume", "count",
                                                                                      "taker_buy_volume", "taker_buy_quote_volume"))
        rep["reach"] = f6.reach(_last(sp.PARQUET, "symbol", "ts"), K, f6.END - 2 * HOUR)
        rep["fetch_errors"] = _errors(rep.get("fetch"), rep.get("fetch_daily"))
        rep["pass"] = rep["old_rows"]["pass"] and rep["fetch_errors"] == 0
    return _step("spot", [sp.PARQUET], body)


def coinbase(candles=None) -> dict:
    from . import cb_ext as cx, coinbase as cb
    U = cb.universe("members")

    def body(rep, before):
        K = kept(cx.r62_list()["kept"])
        pid_of = {sym: pid for pid, sym in U["products"].items() if sym}
        pids = [cb.CONTROL] + sorted(pid_of[s] for s in K if s in pid_of)
        rep.update({"kept_by_r62_among_f6": len(K), "products": len(pids)})
        if K:
            rep["fetch"] = months_extend(cb.RAW, pids, candles or (lambda pid, a, e: cb._candles(pid, a, e, 3600)), {"idkey": "product"},
                                         lambda r: pd.Timestamp(int(r[0]), unit="s", tz="UTC"))
            rep["fetch_totals"] = _tot(rep["fetch"])
            f6._write("src_coinbase", rep)
            cb.ingest(U=U)
        rep["old_rows"] = check(before[U["parquet"]], U["parquet"], "product", "ts", ("ts_known", "open", "high", "low", "close", "volume"))
        rep["reach"] = f6.reach(_last(U["parquet"], "product", "ts"), pids, f6.END - 2 * HOUR)
        rep["pass"] = rep["old_rows"]["pass"]
    return _step("coinbase", [U["parquet"]], body)


def korea(venue: str = "bithumb", candles=None) -> dict:
    from . import cb_ext as cx, krw
    U = krw.universe(venue)

    def body(rep, before):
        K = kept(cx.r64_list()["kept"])
        mk_of = {sym: mk for mk, sym in U["markets"].items() if sym}
        mkts = sorted({mk_of[s] for s in [krw.BTC, *K] if s in mk_of} | {krw.CONTROL})                # BTC is the premium's base, KRW-USDT the control: neither is a name
        rep.update({"venue": venue, "kept_by_r64_among_f6": len(K), "markets": len(mkts)})
        if K:
            rep["fetch"] = months_extend(U["raw"], mkts, candles or (lambda mk, a, e: krw._candles(U, mk, a, e)), {"idkey": "market", "venue": venue},
                                         lambda r: krw._parse_start(r["candle_date_time_utc"]))
            rep["fetch_totals"] = _tot(rep["fetch"])
            f6._write("src_korea", rep)
            krw.ingest(U)
        rep["old_rows"] = check(before[U["parquet"]], U["parquet"], "market", "ts", ("ts_known", "open", "high", "low", "close", "volume_krw", "volume", "last_tick"))
        rep["reach"] = f6.reach(_last(U["parquet"], "market", "ts"), mkts, f6.END - 2 * HOUR)
        rep["pass"] = rep["old_rows"]["pass"]
    return _step("korea", [U["parquet"]], body)


def hl() -> dict:
    from . import hl as h, hl_ext as hx

    def body(rep, before):
        K = kept(hx.r69_list()["kept"])
        rep["kept_by_r69_among_f6"] = len(K)
        if K:
            mp = h.universe(K)                                                                       # coin → symbol, from the saved listing
            for coin in mp:
                (h.RAW / "funding" / f"{coin}.done").unlink(missing_ok=True)                         # `fetch_coin` then resumes after the file's last stamp
            rep["fetch"] = h.fetch(h.START, f"{f6.END:%Y-%m-%d %H:%M}", only=K)
            rep["bnprem"] = h.bnprem_fetch(f"{MONTHS[0]}-01", str(LAST), only=K)
            rep["bnprem_daily"] = _tot({s: archive.fetch_daily(h.BN_KIND, s, LAST.replace(day=1), LAST, sub=h.BN_INTERVAL) for s in mp.values()})
            f6._write("src_hl", rep)
            rep["ingest"], rep["bnprem_ingest"] = h.ingest(path=h.PARQUET), h.bnprem_ingest(path=h.BN_PARQUET)
        rep["old_rows"] = check(before[h.PARQUET], h.PARQUET, "coin", "ts", ("ts_known", "stamp", "lag_s", "rate", "premium"))
        rep["old_rows_bnprem"] = check(before[h.BN_PARQUET], h.BN_PARQUET, "symbol", "ts", ("ts_known", "open", "high", "low", "close"))
        # described, not a condition: `frozen` marks a run of ≥ 24 zero premiums — a run that began in the old table's last day is marked only now
        rep["old_rows_whose_frozen_mark_changed"] = check(before[h.PARQUET], h.PARQUET, "coin", "ts", ("frozen",))["old_rows_changed"]
        rep["reach"] = f6.reach(_last(h.PARQUET, "symbol", "ts"), K, f6.END - 2 * HOUR)
        rep["reach_bnprem"] = f6.reach(_last(h.BN_PARQUET, "symbol", "ts"), K, f6.END - 2 * HOUR)
        rep["fetch_errors"] = _errors(rep.get("fetch"), rep.get("bnprem"), rep.get("bnprem_daily"))
        rep["pass"] = rep["old_rows"]["pass"] and rep["old_rows_bnprem"]["pass"] and rep["fetch_errors"] == 0
    return _step("hl", [h.PARQUET, h.BN_PARQUET], body)


def wiki_asked_end(title: str) -> pd.Timestamp | None:
    """The last day a title's file was asked for (None without a file)."""
    from . import wiki as w
    f = w._pv_file(title)
    return pd.Timestamp(json.loads(f.read_text())["asked"][1][:8], tz="UTC") if f.exists() else None


def wiki_extend_title(title: str, b_: str, get=None) -> str:
    """One title's days AFTER its file's asked end, up to `b_` (YYYYMMDD00), appended: 'ok' / 'empty' / 'skip' / 'err' / 'nofile'. The
    items the file held stay verbatim and no day at or before the old asked end is asked again; a title without a file stays without."""
    from . import wiki as w
    f = w._pv_file(title)
    if not f.exists():
        return "nofile"
    old = json.loads(f.read_text())
    a0, b0 = old["asked"]
    if b0 >= b_:
        return "skip"
    a_new = (pd.Timestamp(b0[:8]) + pd.Timedelta(days=1)).strftime("%Y%m%d00")
    time.sleep(w.PAUSE)
    try:
        body = (get or w._get)(w.PV_API.format(article=w._pv_title(title), a=a_new, b=b_))
    except RuntimeError as ex:
        print(f"{title}: {ex}", file=sys.stderr, flush=True)
        return "err"
    new = [{"t": x["timestamp"][:8], "v": x["views"]} for x in (body or {}).get("items", []) if x["timestamp"][:8] > b0[:8]]
    now = str(pd.Timestamp.now("UTC"))
    _dump(f, {**old, "asked": [a0, b_], "fetched": now, "items": old["items"] + new, "extended": [*old.get("extended", []), {"asked": [a_new, b_], "fetched": now, "items": len(new)}]})
    return "ok" if new else "empty"


def wiki(get=None) -> dict:
    from . import wiki as w, wiki_ext as wx

    def body(rep, before):
        L = wx.names_r72(f6.COINS_CSV)                                                               # the strict articles of F6's coins (the frozen article list)
        arts = list(dict.fromkeys(L["article"][s] for s in L["names"]))
        rj = w.RAW / "redirects.json"
        rd = json.loads(rj.read_text()) if rj.exists() else {}
        titles = list(dict.fromkeys(t for a in arts for t in (a, *rd.get(a, []))))
        old = pd.read_parquet(before[w.PARQUET], columns=["article"])
        cut = {a: wiki_asked_end(a) for a in old["article"].astype(str).unique()}                    # read BEFORE any file is extended
        rep.update({"strict_names_among_f6": len(L["names"]), "articles": len(arts), "titles": len(titles), "asked_to": f"{LAST:%Y-%m-%d}",
                    "old_asked_ends": pd.Series([str(v.date()) if v is not None else "no file" for v in cut.values()]).value_counts().to_dict()})
        if arts:
            tot = {"ok": 0, "empty": 0, "skip": 0, "err": 0, "nofile": 0}
            for i, t in enumerate(titles):
                res = wiki_extend_title(t, f"{LAST:%Y%m%d}00", get)
                tot[res] += 1
                if res != "skip" and (i < 40 or i % 50 == 0):
                    print(f"{i + 1:>5}/{len(titles)} {t[:50]:<50} {res}", flush=True)
            rep["fetch"] = tot
            f6._write("src_wiki", rep)
            rep["ingest"] = w.ingest(w.START, f"{f6.END:%Y-%m-%d}")
        o = pd.read_parquet(before[w.PARQUET], columns=["symbol", "day", "views", "present", "ts_known", "article"])
        n = pd.read_parquet(w.PARQUET, columns=["symbol", "day", "views", "present", "ts_known"])
        rep["old_rows"] = old_rows_same(o, n, "symbol", "day", ("views", "present", "ts_known"), until=o["article"].astype(str).map(cut))
        rep["reach"] = f6.reach(_last(w.PARQUET, "symbol", "day"), [s for s in L["names"]], pd.Timestamp(LAST, tz="UTC"))
        rep["pass"] = rep["old_rows"]["pass"] and not (arts and rep["fetch"]["err"])
    return _step("wiki", [w.PARQUET], body)


# ---- the plan: any day, no value read ----------------------------------------------------------------------------------------------------
def _table_last(path: Path | str, tcol: str) -> str | None:
    return str(pd.read_parquet(path, columns=[tcol])[tcol].max()) if Path(path).exists() else None


def _counts(x) -> dict:
    return {str(k): int(v) for k, v in pd.Series(list(x), dtype=object).value_counts().sort_index().items()}


def srcplan() -> dict:
    """What the five steps will find on this disk — the frozen lists' names (among F6's once its lists are frozen, else the whole lists:
    an upper bound), the files held, partial and missing, each table's last stamp. Reads no value of any table or file."""
    from . import cb_ext as cx, coinbase as cb, hl as h, hl_ext as hx, krw, spot as sp, spot_ext as sx, wiki as w
    f6_frozen = f6.MEMBERS_CSV.exists()
    pick = kept if f6_frozen else list
    rep: dict = {"at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "names": "the frozen lists among F6's members" if f6_frozen else "the frozen lists whole (F6's lists are not selected yet)",
                 "months": [MONTHS[0], MONTHS[-1]], "last_day": str(LAST)}

    def part(name, fn):
        try:
            rep[name] = fn()
        except (Exception, SystemExit) as e:                                                         # noqa: BLE001 — a plan: a source whose files are not on this disk says so
            rep[name] = {"error": repr(e)[:300]}

    def _spot():
        K = pick(sx.r68_list()["kept"])
        mp = sp.universe(True, K)
        last = [max((f.name[len(s) + len(sp.INTERVAL) + 2:-4] for f in (sp.RAW / "klines" / s).glob(f"{s}-{sp.INTERVAL}-????-??.zip")), default="none") for s in mp]
        return {"kept": len(K), "spot_symbols": len(mp), "last_month_file": _counts(last), "table_last": _table_last(sp.PARQUET, "ts")}

    def _coinbase():
        K = pick(cx.r62_list()["kept"])
        U = cb.universe("members")
        pid_of = {sym: pid for pid, sym in U["products"].items() if sym}
        return {"kept": len(K), **month_state(cb.RAW, [cb.CONTROL] + sorted(pid_of[s] for s in K if s in pid_of)), "table_last": _table_last(U["parquet"], "ts")}

    def _korea():
        K = pick(cx.r64_list()["kept"])
        U = krw.universe("bithumb")
        mk_of = {sym: mk for mk, sym in U["markets"].items() if sym}
        return {"kept": len(K), **month_state(U["raw"], sorted({mk_of[s] for s in [krw.BTC, *K] if s in mk_of} | {krw.CONTROL})), "table_last": _table_last(U["parquet"], "ts")}

    def _hl():
        K = pick(hx.r69_list()["kept"])
        mp = h.universe(K)
        files = {c: h.RAW / "funding" / f"{c}.json" for c in mp}
        last = [f"{pd.Timestamp(json.loads(f.read_text())['rows'][-1]['time'], unit='ms', tz='UTC'):%Y-%m-%d}" if f.exists() and json.loads(f.read_text())["rows"] else "no rows" for f in files.values()]
        bn = [max((f.name[len(s) + len(h.BN_INTERVAL) + 2:-4] for f in (archive.ROOT / h.BN_KIND / s).glob(f"{s}-{h.BN_INTERVAL}-????-??.zip")), default="none") for s in mp.values()]
        return {"kept": len(K), "coins": len(mp), "files": int(sum(f.exists() for f in files.values())), "done_marks": int(sum(f.with_suffix(".done").exists() for f in files.values())),
                "last_row_day": _counts(last), "bnprem_last_month_file": _counts(bn), "table_last": _table_last(h.PARQUET, "ts"), "bnprem_table_last": _table_last(h.BN_PARQUET, "ts")}

    def _wiki():
        files = sorted((w.RAW / "pageviews").glob("*.json"))
        J = [json.loads(f.read_text()) for f in files]
        return {"title_files": len(files), "asked_end": _counts(j["asked"][1][:8] for j in J), "last_item_day": _counts(j["items"][-1]["t"] if j["items"] else "no items" for j in J),
                "table_last_day": _table_last(w.PARQUET, "day")}

    for name, fn in (("spot", _spot), ("coinbase", _coinbase), ("korea", _korea), ("hl", _hl), ("wiki", _wiki)):
        part(name, fn)
    f6._write("srcplan", rep)
    print(json.dumps(rep, indent=1, default=str), flush=True)
    return rep


ACTIONS = {"srcplan": srcplan, "spot": spot, "coinbase": coinbase, "korea": korea, "hl": hl, "wiki": wiki}
