"""R91's session on F6 (docs/PLAN.md §8: R91, R93, R98, R99, R104, R106) — `ft2 f6 <action>`.

What the six registrations left "named, written at the read", written on 2026-11-30 and tested on planted frames only
(tests/test_p8_f6.py). NO F6 bar is read before the session: every action except `selfcheck`, `wholecheck` and `order` refuses until F6's last bar
has passed (`allbook.F6_END`) and the session's hour has come (`SESSION`, decision DI1), and nothing here changes a rule, a gate or a number of any registration.

The order (scripts/r91_chain.sh runs it; R91's When line):
  lists      the screener's unchanged rule on F6's six 30-day blocks (`universe.characteristics`, explicit starts), the exchange's contract
             types fetched at the read, the coin rows → output/f6/. Copied to ft2/ and COMMITTED before any other F6 file is fetched.
  klines · funding · metrics · mix
             the Data line for the lists' names (the market's months as monthly files, the last month's days as daily files); every row
             a table held before is checked back unchanged (`next60data`'s row check against data/<table>_before_f6.parquet).
  costmerge  the record of `scripts/costwide_merge.py` on `ft2 costwide`'s rows for F6's names (the chain's step).
  cover      `allgbm.cover` on the coin list — features only.
  build      R91's validity (0)–(2), then ONE build and the three frozen files scored on it: R89's → output/allgbm/r91/forecast.parquet,
             R98's → output/allgbm/r98/forecast_f6.parquet, R105's → output/refit/r106/forecast.parquet. No statistic is computed.
  r91        `allbook.forward` on R89's forecast (its own guard; the gate; the ledger row).        then: ft2 allbook tapefetch|tape --name r93
  r98        `allbook._guard98`, `allbook.forward` on R98's forecast.                              then: ft2 allbook tapefetch|tape --name r98
  r99        `allbook.daybook` with the md5 `build` wrote for R89's forecast.                      then: ft2 allbook tapefetch|tape --name r99,
                                                                                                   ft2 squeeze forward, ft2 refit forward
  order      what the ledger holds of F6 and which read is next (any day; reads no bar).
  selfcheck  label-free, any day: the selection code on F5's nine blocks must give the frozen ft2/screen_members_f5.csv byte for byte.
  wholecheck label-free, any day: the amended "whole" line (decision DJ1) on F5's and F3+F4's spent builds, candles and positioning only.

  srcplan · spot · coinbase · korea · hl · wiki
             the hourly sources extended in TIME for the names their frozen lists keep (ft2/f6src.py, written 2026-12-04; the chain's
             `data` stage after `mix`, each step soft). A step that fails puts its table back and the source goes absent past its last
             stamp — R91's Forecast line; `build` records each step's outcome and still leaves a source that cannot be BUILT absent
             in its place, named. `srcplan`: any day, no value read.

  rows91 · rows93 · rows98 · rows99 · rows99fetch · rows99e
             the DESCRIBED rows of each block (ft2/f6rows.py, written 2026-12-06; the `read` chain's last, soft steps) — from the fills, legs
             and forecasts the reads saved; each refuses until its registration's (·, F6) row is in the ledger; they decide nothing.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import allbook as ab
from . import allgbm as ag
from . import archive, data, folds, universe
from . import backtest as bt
from . import next60data as nd

OUT = Path("output/f6")
HERE = Path(__file__).parent
START, END = ab.F6_START, ab.F6_END                          # bound at import: the span is the registration's whatever clock a guard is given
MARKET_START, GRIDS_START = pd.Timestamp("2026-03-17", tz="UTC"), pd.Timestamp("2026-06-17", tz="UTC")       # R91's Forecast line
METRICS_FROM = date(2026, 8, 15)                             # the positioning features look back ≤ 9 days before the first scored bar (F5's line: a month)
MEMBERS_CSV, COINS_CSV, TYPES_CSV = HERE / "screen_members_f6.csv", HERE / "screen_members_f6_coins.csv", HERE / "f6_contract_types.csv"
TRADFI = "TRADIFI_PERPETUAL"
TAG = "f6"                                                   # the before-copies: data/<table>_before_f6.parquet
FC = {"R89": Path("output/allgbm/r91/forecast.parquet"), "R98": Path("output/allgbm/r98/forecast_f6.parquet"), "R105": Path("output/refit/r106/forecast.parquet")}
MODELS = {"R89": (ag.MODEL_FILE, ag.MODEL_MD5), "R98": (HERE / "r98_model.txt", "266bc0df94232460da19b775a4dc77e2")}      # R105's file is checked by `refitfwd.forecast_file`
WHOLE = 0.99                                                 # R91's Forecast line: the candle and positioning inputs' cover, or the read is void
AGED = pd.Timedelta(days=85)                                 # a coin with this many days of bars can have a 12-week momentum (printed beside; see WHOLE_RULE)
WHOLE_RULE = "aged"                                          # R91's Validity (2) as AMENDED 2026-11-30 (decision DJ1, Vadim's word, before any F6 bar is read): every
#                                                              candle and positioning input ≥ WHOLE on the scorable cells of coins with ≥ AGED of bars in the session's
#                                                              market; the cover on all cells is printed beside. "as registered" = on all scorable cells (the line
#                                                              before the amendment: F5's cover check read mom_12w at 95 %, F3+F4's at 90 % — young coins).
SESSION = pd.Timestamp("2027-04-01 10:00", tz="UTC")         # decision DI1 (2026-11-30): the archive publishes a month's funding file on the next month's 1st, ≈ 08:30 UTC —
#                                                              the session runs on or after this hour (the registrations say "on or after 2027-03-18": unchanged)
SRC_FEATURES = {"book": ("depth_imb_1", "depth_imb_1_dm"), "coinbase": ("cbprem_dev", "cbprem_chg_1d"), "korea": ("krprem_dev",), "spot": ("spot_tb24_dev", "spot_sr24_dev"),
                "mix": ("mix_cnt24_dev", "mix_size24_dev"), "hyperliquid": ("hl_gap24_dev",), "wikipedia": ("wiki_dev",)}       # an absent hourly source keeps its columns, all NaN
ORDER = (("R91", "ft2 f6 r91"), ("R93", "ft2 allbook tapefetch --name r93 && ft2 allbook tape --name r93"), ("R98", "ft2 f6 r98, then ft2 allbook tapefetch|tape --name r98"),
         ("R99", "ft2 f6 r99, then ft2 allbook tapefetch|tape --name r99, ft2 squeeze forward"), ("R106", "ft2 refit forward --fc89 … --fc98 …"))


def _md5(p: Path | str) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def _write(name: str, rep: dict) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rep, indent=1, default=str))
    return rep


def _after(what: str) -> None:
    if pd.Timestamp.now("UTC") < max(ab.F6_END, SESSION):
        raise SystemExit(f"f6 {what}: F6's last bar is {ab.F6_END:%Y-%m-%d} and the session runs on or after {SESSION:%Y-%m-%d %H:%M} UTC (decision DI1: March's funding file) — nothing of F6 "
                         "is fetched, built or read before it (a look is the read)")


# ---- the lists ---------------------------------------------------------------------------------------------------------------------------
def blocks() -> list[pd.Timestamp]:
    """F6's six 30-day block starts."""
    return list(pd.date_range(START, END, freq=pd.Timedelta(days=bt.REFIT_DAYS), inclusive="left"))


def select(starts: list[pd.Timestamp], daily: pd.DataFrame | None = None, exclude=None, k: int = universe.SCREEN_K) -> pd.DataFrame:
    """`universe.screen_select`'s own steps with explicit block starts: every listed USDT perpetual's 1d klines up to the day before the
    last start, `universe.characteristics`, the twelve out. `daily` (symbol, day, quote_volume, close) replaces the fetch (the tests)."""
    from .__main__ import PAIRS
    if daily is None:
        months = archive.months_between(universe.SCREEN_FROM, (max(starts) - pd.Timedelta(days=1)).date())
        syms = universe.candidates()
        print(f"{len(syms)} USDT perpetuals listed by the archive; reading 1d klines {months[0]} .. {months[-1]}", flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            daily = pd.concat(list(ex.map(lambda s: universe._daily_1d(s, months), syms)), ignore_index=True)
    return universe.characteristics(daily, starts, set(PAIRS if exclude is None else exclude), k)


def write_list(m: pd.DataFrame, path: Path) -> str:
    """The frozen lists' own form (`screen_select`'s `to_csv`); returns the file's md5."""
    path.parent.mkdir(parents=True, exist_ok=True)
    m.assign(block=pd.to_datetime(m["block"], utc=True).dt.strftime("%Y-%m-%d")).to_csv(path, index=False, float_format="%.6g")
    return _md5(path)


def exchange_types() -> pd.DataFrame:
    """fapi exchangeInfo as it answers now: one row a listed contract."""
    import urllib.request
    with urllib.request.urlopen("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=60) as r:
        S = json.loads(r.read())["symbols"]
    return pd.DataFrame([{"symbol": s["symbol"], "contract_type": s.get("contractType"), "underlying_type": s.get("underlyingType"), "onboard_date": s.get("onboardDate")} for s in S])


def coin_rows(m: pd.DataFrame, now: dict[str, str], known: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """R91's Cells line: the rows of every name whose contract type is not TRADIFI_PERPETUAL in ft2/f5_contract_types.csv (`known`) or in
    exchangeInfo fetched at the read (`now`); a name in neither — delisted before the read — is kept and counted."""
    names = sorted(set(m["symbol"].astype(str)))
    out = sorted(s for s in names if TRADFI in (now.get(s), known.get(s)))
    neither = sorted(s for s in names if s not in now and s not in known)
    types = pd.Series([now.get(s) or known.get(s) or "in neither" for s in names]).value_counts().to_dict()
    coins = m[~m["symbol"].astype(str).isin(out)].reset_index(drop=True)
    return coins, {"names": len(names), "coin_names": int(coins["symbol"].nunique()), "rows": int(len(m)), "coin_rows": int(len(coins)), "stock_etf_commodity_names": out,
                   "names_in_neither_list_kept": neither, "types": types}


def lists(daily: pd.DataFrame | None = None, now: pd.DataFrame | None = None) -> dict:
    """Once: the member list, the contract types, the coin list → output/f6/ with their md5. Nothing else of F6 is on disk yet."""
    _after("lists")
    if (OUT / "lists.json").exists():
        raise SystemExit(f"f6 lists: {OUT / 'lists.json'} exists — the lists are selected once; they are frozen in ft2/ and committed")
    m = select(blocks(), daily)
    now = exchange_types() if now is None else now
    known = pd.read_csv(universe.F5_TYPES_CSV)
    mine = now[now["symbol"].isin(set(m["symbol"]))].sort_values("symbol").reset_index(drop=True)
    coins, rep = coin_rows(m, dict(zip(now["symbol"], now["contract_type"])), dict(zip(known["symbol"], known["contract_type"])))
    OUT.mkdir(parents=True, exist_ok=True)
    mine.to_csv(OUT / TYPES_CSV.name, index=False)
    rep = {"selected_at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "blocks": [f"{b:%Y-%m-%d}" for b in blocks()], **rep,
           "per_block": {f"{b:%Y-%m-%d}": {"members": int((m["block"] == b).sum()), "coins": int((coins["block"] == b).sum())} for b in blocks()},
           "md5": {MEMBERS_CSV.name: write_list(m, OUT / MEMBERS_CSV.name), COINS_CSV.name: write_list(coins, OUT / COINS_CSV.name), TYPES_CSV.name: _md5(OUT / TYPES_CSV.name)}}
    _write("lists", rep)
    print(json.dumps(rep, indent=1, default=str), flush=True)
    print(f"NEXT (the laptop): copy {OUT}/{{{MEMBERS_CSV.name},{COINS_CSV.name},{TYPES_CSV.name}}} into ft2/, commit, `vm.sh push` — before any other F6 file is fetched", flush=True)
    return rep


def frozen() -> dict:
    """The three lists in ft2/ are the ones `lists` wrote (validity (0): frozen before the Data line, their md5 in the read)."""
    p = OUT / "lists.json"
    if not p.exists():
        raise SystemExit("f6: no output/f6/lists.json — `ft2 f6 lists` first")
    want = json.loads(p.read_text())["md5"]
    have = {q.name: _md5(q) for q in (MEMBERS_CSV, COINS_CSV, TYPES_CSV) if q.exists()}
    if have != want:
        raise SystemExit(f"f6: the lists in ft2/ are not the ones `ft2 f6 lists` wrote ({have} against {want}) — copy, commit and push them first")
    return have


def selfcheck(daily: pd.DataFrame | None = None) -> dict:
    """Label-free, any day: `select` on F5's block starts against the frozen F5 list (md5 778ca0a5…). Daily bars before 2026-09 only."""
    starts = [a for a, _ in bt.blocks("F5", pd.Timestamp(folds.FOLDS["F5"][1], tz="UTC"), bt.REFIT_DAYS)]
    m = select(starts, daily)
    md5 = write_list(m, OUT / "selfcheck_f5.csv")
    want = ag.R89_MD5[universe.F5_MEMBERS_CSV.name]
    rep = {"blocks": len(starts), "rows": int(len(m)), "names": int(m["symbol"].nunique()), "md5": md5, "frozen_md5": want, "pass": md5 == want}
    _write("selfcheck", rep)
    print(json.dumps(rep, indent=1), flush=True)
    if not rep["pass"]:
        raise SystemExit(2)
    return rep


# ---- the Data line -----------------------------------------------------------------------------------------------------------------------
def names() -> list[str]:
    return universe.screen_symbols(MEMBERS_CSV)


def months_days() -> tuple[list[str], tuple[date, date]]:
    """The market's month files (MARKET_START's month … the month of F6's last day) and the days of that last month — fetched as DAILY
    files too, because its monthly file is published only on the next month's first days."""
    last = (END - pd.Timedelta(days=1)).date()
    return archive.months_between(MARKET_START.date(), last), (last.replace(day=1), last)


@contextlib.contextmanager
def _nd():
    """`next60data`'s table helpers with this line's folder and before-copy tag — and back."""
    old = (nd.OUT, nd.TAG)
    nd.OUT, nd.TAG = OUT, TAG
    try:
        yield nd
    finally:
        nd.OUT, nd.TAG = old


def _tot(fetch: dict) -> dict:
    keys = sorted({k for v in fetch.values() for k in v})
    return {k: int(sum(v.get(k, 0) for v in fetch.values())) for k in keys}


def _done(name: str, rep: dict) -> dict:
    _write(name, rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "fetch"}, indent=1, default=str), flush=True)
    if not rep["pass"]:
        raise SystemExit(2)
    return rep


def reach(last: pd.Series, N: list[str], until: pd.Timestamp) -> dict:
    """Of the names `N`: how many have a row at all, and how many a last stamp at or after `until`."""
    last = last.reindex(N)
    return {"names": len(N), "with_rows": int(last.notna().sum()), "reaching": int((last >= until).sum()), "without_rows": sorted(last.index[last.isna()])[:40],
            "ending_early": {s: str(t) for s, t in last[last < until].sort_values().items()}}


def klines() -> dict:
    _after("klines")
    frozen()
    N = names()
    months, (d0, d1) = months_days()
    with _nd():
        nd.before_copy(nd.SLICE)
        rep = {"names": len(N), "months": [months[0], months[-1]], "days": [str(d0), str(d1)]}
        rep["fetch"] = {s: {**archive.fetch_monthly("klines", s, sub="5m", months=list(months)), **{f"daily_{k}": v for k, v in archive.fetch_daily("klines", s, d0, d1, sub="5m").items()}} for s in N}
        rep["fetch_totals"] = _tot(rep["fetch"])
        _write("klines", rep)                                                  # before the ingest: a killed ingest leaves the fetch's record
        rep["ingest"] = nd.stream_klines(list(dict.fromkeys([*nd.held(nd.SLICE), *N])))
        rep["old_rows"] = nd.check_table(nd.SLICE, "open_time", (("open", "high", "low"), ("close", "volume", "quote_volume")))
    have = data.load(nd.SLICE, columns=["symbol", "open_time"], symbols=N)
    last = pd.to_datetime(have["open_time"], utc=True).groupby(have["symbol"].astype(str)).max()
    last.rename("last_open_time").to_csv(OUT / "klines_last.csv")
    rep["reach"] = reach(last, N, END - pd.Timedelta(minutes=10))             # a coin delisted inside F6 ends early: listed, not a failure
    rep["pass"] = bool(rep["old_rows"]["pass"])
    return _done("klines", rep)


def funding() -> dict:
    """`fundevent.funding_update` (every old row kept to the digit, or exit 2), then the reach: a name whose BARS reach F6's end must have
    a funding stamp inside the last day — the archive publishes funding as MONTHLY files only, on the next month's first day, so a session
    before then has no funding for the last month's days: the step fails and says so."""
    from . import fundevent
    _after("funding")
    frozen()
    N = names()
    months, _ = months_days()
    with _nd():
        nd.before_copy("funding_archive")
    rep = fundevent.funding_update(N, months)
    rep["fetch_totals"] = _tot(rep["fetch"])
    f = pd.read_parquet(data.PROC / "funding_archive.parquet", columns=["symbol", "ts"])
    last = pd.to_datetime(f["ts"], utc=True).groupby(f["symbol"].astype(str)).max()
    bars = pd.read_csv(OUT / "klines_last.csv", index_col=0, parse_dates=["last_open_time"])["last_open_time"] if (OUT / "klines_last.csv").exists() else pd.Series(dtype="datetime64[ns, UTC]")
    alive = sorted(s for s in N if s in bars.index and bars[s] >= END - pd.Timedelta(minutes=10))
    rep["reach"] = reach(last, alive, END - pd.Timedelta(days=1))
    rep["pass"] = bool(rep["old_rows_identical"] and len(alive) > 0 and rep["reach"]["reaching"] == len(alive))
    if not rep["pass"] and rep["old_rows_identical"]:
        print(f"f6 funding: {len(alive) - rep['reach']['reaching']} of {len(alive)} names with bars to F6's end have no funding row in its last day — the month's funding file is not "
              "published yet (run on or after the 1st of the next month), or `ft2 f6 klines` has not run", flush=True)
    return _done("funding", {k: v for k, v in rep.items() if k not in ("appended", "last_per_name_after")})


def metrics() -> dict:
    _after("metrics")
    frozen()
    N = names()
    d1 = END.date()
    with _nd():
        nd.before_copy("metrics")
        rep = {"names": len(N), "from": str(METRICS_FROM), "to": str(d1)}
        rep["fetch"] = {s: archive.fetch_daily("metrics", s, METRICS_FROM, d1) for s in N}
        rep["fetch_totals"] = _tot(rep["fetch"])
        _write("metrics", rep)
        rep["ingest"] = nd.stream_metrics(list(dict.fromkeys([*nd.held("metrics"), *N])))
        rep["old_rows"] = nd.check_table("metrics", "ts", (("oi", "oi_value", "top_ls_count"), ("top_ls_sum", "global_ls", "taker_ratio")))
    m = pd.read_parquet(data.PROC / "metrics.parquet", columns=["symbol", "ts"])
    m = m[m["symbol"].isin(N)]
    rep["reach"] = reach(pd.to_datetime(m["ts"], utc=True).groupby(m["symbol"].astype(str)).max(), N, END - pd.Timedelta(days=1))
    rep["pass"] = bool(rep["old_rows"]["pass"])
    return _done("metrics", rep)


def mix() -> dict:
    from . import mix as mx
    _after("mix")
    frozen()
    cols = ("count", "quote_volume", "close", "taker_buy_quote_volume")
    with _nd():
        before = nd.before_copy("perp_mix_1h")
        rep = {"ingest": mx.ingest(verbose=False)}
        rep["old_rows"] = nd.old_rows_in(nd._read(before, "ts", cols), nd._read(mx.PARQUET, "ts", cols), "ts", cols)
    rep["pass"] = bool(rep["old_rows"]["pass"])
    return _done("mix", rep)


def costmerge(old: str, new: str, out: str) -> dict:
    """`scripts/costwide_merge.py OLD NEW OUT` with its outcome on record: the first end-to-end check that a fresh `ft2 costwide` (the
    frozen CY1 coefficients) reproduces the rebuilt rows — overlapping rows identical, or VOID before any read."""
    _after("costmerge")
    argv, rep = sys.argv, {"old": old, "new": new, "out": out, "pass": False}
    sys.argv = ["costwide_merge.py", old, new, out]
    try:
        runpy.run_path(str(HERE.parent / "scripts" / "costwide_merge.py"), run_name="__main__")
        rep.update({"pass": True, "md5": _md5(out)})
    except SystemExit as e:
        rep["void"] = str(e)
    finally:
        sys.argv = argv
    return _done("costmerge", rep)


def data_line() -> dict:
    """Validity (1): each step's record says PASS."""
    out = {}
    for k in ("klines", "funding", "metrics", "mix", "costmerge"):
        p = OUT / f"{k}.json"
        out[k] = bool(json.loads(p.read_text()).get("pass")) if p.exists() else None
    return out


def src_line() -> dict:
    """The hourly sources' extension (ft2/f6src.py), a record and NOT a validity condition: True = extended with every old row unchanged,
    False = the step failed and the table was put back, None = the step did not run — the source is absent past its table's last stamp."""
    out = {}
    for k in ("spot", "coinbase", "korea", "hl", "wiki"):
        p = OUT / f"src_{k}.json"
        out[k] = bool(json.loads(p.read_text()).get("pass")) if p.exists() else None
    return out


# ---- the build and the three forecasts ---------------------------------------------------------------------------------------------------
def safe_sources(notes: dict) -> dict:
    """`allgbm.SOURCES` under R91's Forecast line: an HOURLY source that cannot be built is left absent — its features all NaN, in
    their place — and named in `notes`; the candles and the positioning are never excused."""
    def wrap(name, fn):
        def f(M, grid, names_):
            try:
                return fn(M, grid, names_)
            except Exception as e:                                                # noqa: BLE001
                notes[name] = repr(e)[:300]
                return {k: pd.DataFrame(np.nan, index=grid, columns=names_) for k in SRC_FEATURES[name]}
        return f
    return {k: (wrap(k, fn) if k in SRC_FEATURES else fn) for k, fn in ag.SOURCES.items()}


def whole(B: dict, features: list[str]) -> dict:
    """The cover of the candle and positioning inputs on the scorable cells — as R91's line reads, and on the cells of coins that have
    ≥ AGED of bars (a coin listed under twelve weeks before the bar cannot have a 12-week momentum)."""
    X, sc, names_ = B["X"], B["scorable"], [k for _, k in B["src_of"]]
    first = B["M"].close.apply(pd.Series.first_valid_index).reindex(B["names"])
    aged = sc & (np.asarray(B["grid"])[:, None] >= (pd.DatetimeIndex(first) + AGED).to_numpy()[None, :])
    rows = {}
    for k in features:
        has = ~np.isnan(X[:, :, names_.index(k)])
        rows[k] = {"all": float((has & sc).sum() / max(sc.sum(), 1)), "aged": float((has & aged).sum() / max(aged.sum(), 1))}
    key = "aged" if WHOLE_RULE == "aged" else "all"
    return {"rule": WHOLE_RULE, "floor": WHOLE, "aged_cells_share": float(aged.sum() / max(sc.sum(), 1)), "cover": rows, "under_the_floor": sorted(k for k, r in rows.items() if r[key] < WHOLE),
            "under_the_floor_as_registered": sorted(k for k, r in rows.items() if r["all"] < WHOLE)}


def wholecheck() -> dict:
    """Label-free, any day (decision DJ1's check, 2026-11-30): the amended "whole" line on the two SPENT builds whose cover files showed the
    12-week momentum under 99 % — F5's coin cells and F3+F4's members, candles and positioning only; no forecast, no label statistic."""
    S = {k: ag.SOURCES[k] for k in ("candles", "positioning")}
    builds = {"F5 coins": (universe.F5_COINS_CSV, ("F5",), folds.bounds("F5")[1], ag.F5_START, ag.F5_GRIDS),
              "F3+F4": (universe.F34_MEMBERS_CSV, ("F3", "F4"), folds.bounds("F4")[1], pd.Timestamp("2024-03-01", tz="UTC"), pd.Timestamp("2024-06-01", tz="UTC"))}
    rep = {}
    for k, (lst, fn, end, start, grids) in builds.items():
        B = ag.build(lst, fn, S, end, start, grids)
        rep[k] = {"scorable_cells": int(B["scorable"].sum()), **whole(B, [f for _, f in B["src_of"] if f not in ag.DROP88])}
    rep["pass"] = all(not r["under_the_floor"] for r in rep.values())
    _write("wholecheck", rep)
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def _ends(B: dict, features: list[str]) -> dict:
    """Each input's cover on the first and the last 30 scored days (a source not extended in time goes absent at its table's end)."""
    X, sc, names_, g = B["X"], B["scorable"], [k for _, k in B["src_of"]], B["grid"]
    a, b = np.asarray(g < g[0] + pd.Timedelta(days=30)), np.asarray(g >= g[-1] - pd.Timedelta(days=30))
    cov = lambda k, r: float((~np.isnan(X[r][:, :, names_.index(k)]) & sc[r]).sum() / max(sc[r].sum(), 1))      # noqa: E731
    return {k: {"first_30d": cov(k, a), "last_30d": cov(k, b)} for k in features}


def build(sources: dict | None = None, guard: bool = True) -> dict:
    """R91's validity (0)–(2) and the session's ONE build; the three frozen files scored on it and saved in R89's form (t, symbol, f, z).
    No IC, no book, no statistic: the reads follow, each behind its own guard. A FAIL leaves no forecast (exit 2)."""
    import lightgbm as lgb
    from . import refitfwd
    _after("build")
    if guard:
        ab._guard91(ab.REG91)                                                    # the block, F6 ended, (R91, F6) not in the ledger
    if (OUT / "build.json").exists() and json.loads((OUT / "build.json").read_text()).get("status") == "PASS":
        raise SystemExit(f"f6 build: {OUT / 'build.json'} says PASS — the build is made once; the reads use its files")
    v: dict = {"registration": "R91 (R93, R98, R99, R104 and R106 read this build's files)", "started": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "span": [str(START), str(END)],
               "market_from": str(MARKET_START), "grids_from": str(GRIDS_START), "lists_md5": frozen(), "data_line": data_line(),
               "models_md5": {k: _md5(p) for k, (p, _) in MODELS.items()}}
    v["models_as_registered"] = all(v["models_md5"][k] == m for k, (_, m) in MODELS.items())
    if not (v["models_as_registered"] and all(x is True for x in v["data_line"].values())):
        _write("build", {**v, "status": "FAIL"})
        print(f"validity FAIL before any bar is loaded — {json.dumps({k: v[k] for k in ('data_line', 'models_as_registered')})}; wrote {OUT}/build.json", flush=True)
        raise SystemExit(2)
    notes: dict = {}
    S = safe_sources(notes) if sources is None else sources
    B = ag.build(str(COINS_CSV), (), S, END, MARKET_START, GRIDS_START, span=(START, END))
    names_ = [k for _, k in B["src_of"]]
    cols = [i for i, k in enumerate(names_) if k not in ag.DROP88]
    used = [names_[i] for i in cols]
    cp = [k for (s, k) in B["src_of"] if s in ("candles", "positioning") and k not in ag.DROP88]
    grid = B["grid"]
    v.update({"features": len(used), "same_names_as_r89": used == ag.R89_FEATURES, "sources_left_absent": notes, "hourly_sources_extended": src_line(), "whole": whole(B, cp) if cp else None, "max_abs_d_causal": ag._causal(B, S),
              "names_scored": len(B["names"]), "blocks": int(len(np.unique(B["block"]))), "scorable_cells": int(B["scorable"].sum()), "rows": int(len(grid)), "first": str(grid[0]), "last": str(grid[-1]),
              "span_as_registered": bool(grid[0] == START and grid[-1] == END - pd.Timedelta(hours=1)), "market_last_bar": str(B["M"].index[-1]), "cover_at_the_ends": _ends(B, used)})
    B["cover"].to_csv(OUT / "cover.csv", index=False)
    ok = v["same_names_as_r89"] and v["max_abs_d_causal"] in (None, 0.0) and v["span_as_registered"] and v["whole"] is not None and not v["whole"]["under_the_floor"]
    if not ok:
        _write("build", {**v, "status": "FAIL"})
        print(f"validity FAIL — the read is void, no forecast is written; wrote {OUT}/build.json", flush=True)
        raise SystemExit(2)
    names, z = B["names"], B["z"]
    for k, (p, _) in MODELS.items():
        f = ag.trees_score(lgb.Booster(model_file=str(p)), B["X"], B["scorable"], cols)
        o = pd.DataFrame({"t": np.repeat(grid.to_numpy(), len(names)), "symbol": np.tile(np.asarray(names), len(grid)), "f": f.ravel(), "z": z.ravel()})
        FC[k].parent.mkdir(parents=True, exist_ok=True)
        o[~np.isnan(o["f"])].to_parquet(FC[k], index=False)
    refitfwd.forecast_file(B, FC["R105"])
    v.update({"forecast_md5": {k: _md5(p) for k, p in FC.items()}, "status": "PASS", "finished": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC"})
    _write("build", v)
    print(json.dumps({k: x for k, x in v.items() if k != "cover_at_the_ends"}, indent=1, default=str), flush=True)
    return v


def built() -> dict:
    """The build's record, PASS, with the three forecast files on disk as it wrote them."""
    p = OUT / "build.json"
    v = json.loads(p.read_text()) if p.exists() else {}
    if v.get("status") != "PASS":
        raise SystemExit("f6: no PASS in output/f6/build.json — `ft2 f6 build` first")
    for k, q in FC.items():
        if not q.exists() or _md5(q) != v["forecast_md5"][k]:
            raise SystemExit(f"f6: {q} is not the file the build wrote ({v['forecast_md5'][k]})")
    return v


# ---- the reads, in their registered order ------------------------------------------------------------------------------------------------
def r91() -> dict:
    built()
    return ab.forward(FC["R89"])                                                 # R91's guard, validity (3)–(4), the gate, (R91, F6)


def r98() -> dict:
    built()
    ab._guard98()                                                                # (R91, F6) and (R93, F6) first
    return ab.forward(FC["R98"], ab.NAME98, ab.REG98, guard=ab._guard98)


def r99() -> dict:
    return ab.daybook(FC["R89"], forecast_md5=built()["forecast_md5"]["R89"])


def order() -> dict:
    """The ledger's F6 rows and the next read."""
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold", "read_at"])
    done = {reg: r.loc[(r["registration"] == reg) & (r["fold"] == "F6"), "read_at"].tolist() for reg, _ in ORDER}
    nxt = next((f"{reg}: {cmd}" for reg, cmd in ORDER if not done[reg]), "nothing — every registered read of F6 has its row")
    rep = {"F6_ended": bool(pd.Timestamp.now("UTC") >= ab.F6_END), "ledger": done, "next": nxt}
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def cover() -> None:
    _after("cover")
    frozen()
    ag.cover("cover_f6_coins", str(COINS_CSV), (), END, MARKET_START, GRIDS_START, span=(START, END))
    print(f"wrote {ag.OUT / 'cover_f6_coins'}/", flush=True)


def main(action: str, args: list[str] | None = None) -> None:
    acts = {"lists": lists, "selfcheck": selfcheck, "klines": klines, "funding": funding, "metrics": metrics, "mix": mix, "cover": cover, "build": build, "r91": r91, "r98": r98,
            "r99": r99, "order": order, "wholecheck": wholecheck}
    if action == "costmerge":
        if len(args or []) != 3:
            raise SystemExit("f6 costmerge OLD NEW OUT")
        costmerge(*args)
        return
    if action == "n60":                                                          # R108 (II): the next sixty's chain (ft2/f6next.py)
        from . import f6next
        f6next.main(args)
        return
    if action == "rowsdu1":                                                      # R118: one hedged sentence against the decision day's own block
        from . import f6rows
        if len(args or []) != 1:
            raise SystemExit("f6 rowsdu1 <sentence>: " + " | ".join(f6rows.du1_books()))
        f6rows.rows_du1(args[0])
        return
    if action.startswith("rows"):
        from . import f6rows
        acts = f6rows.ACTIONS
    elif action not in acts:
        from . import f6src
        acts = f6src.ACTIONS
    acts[action]()
