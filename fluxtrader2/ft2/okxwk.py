"""R126 (docs/PLAN.md §8, REGISTERED 2026-12-25 ≈ 14:25 UTC): R109's book (A), not a token of the rule changed, on OKX's own prices of
the same 29 US stock perpetuals on R109's 18 weekends — priced by walking OKX's recorded 400-level order book. An EXPLORATION of a second
venue for size: its own registration, NO ledger row, NOT a confirmation of R109 or R124.

  ft2 okxwk probe   the layout of ONE order-book file of a MID-WEEK day (no cell's bar is in it) and how far the funding history reaches —
                    printed for a person; it writes under the root's probe/ only
  ft2 okxwk fetch   the names' 5m bars, funding and the order-book files of every planned cell's two bars → data/raw/external/okx_wk/
  ft2 okxwk check   validity (4), label-free: counts and walked costs only — no return, no label, no mean of a move
  ft2 okxwk read    ONCE → output/okxwk/ (refuses a draft, a second run, a missing or failed check)

`tradfi`'s `closures`, `cells_plan`, `build_cells`, `sides`, `book`, `_tw` and `wkpaper`'s `walk` / `snap_cost` are called as they are;
nothing in either module is edited. What the registration left to the code, written BEFORE any bar, book file or funding row of OKX
was fetched:

  - The names: `r126_okx_names_20261225.csv` (md5 checked) — the 29 `<BASE>-USDT-SWAP` of OKX's instrument list saved 2026-12-25, with
    OKX's own listing time as `onboard`. The plan = `cells_plan` on them, the closures from 2026-05-16 00:00 UTC on (R109's 18),
    asserted at 29 names / 475 rows / 18 weekends. The registration's Cells line counts 476: its rule ("a name listed on OKX at
    least a day before the closure", by `cells_plan` as committed) gives 475 — MUU was listed 2026-07-02 09:30 UTC and the closure of
    the weekend of 2026-07-04 begins Thursday 20:00 New York (07-03 00:00 UTC: Friday was a holiday), 14.5 h later. The draft's count
    took that closure from Friday; the RULE stands and the count is corrected (PLAN §8, the erratum under the block, written before
    any bar of OKX was fetched).
  - The bars: OKX's `history-candles`, 5m, CONFIRMED bars only, from each name's listing to 2026-09-14 23:55 UTC; the request never
    names a time at or after 2026-09-15 00:00 UTC. The 1h bars of the Code line are NOT fetched: the beta's hourly returns are taken
    from the 5m bars by R109's own `hourly`, as in R109 — a second source would be a second number.
  - Volume: `volume` = the bar's contracts (`vol`), `quote_volume` = `volCcyQuote`. A plan row enters only with volume > 0 in the
    bar that opens at T1 and in the one that opens at the reopening + 1 h (dropped BEFORE the feature — R123's line).
  - The order-book files: OKX's public history listing (module 4, 400 levels), the files that cover each planned cell's entry bar and
    exit bar. A state = the book as rebuilt at the instant t + 30 s × i, i = 0 … 9, of the bar that opens at t (the paper book's
    sweep). How a state is rebuilt is written AFTER the probe (the section "the book's states"), before the fetch of any cell's file.
  - The crossing: a BUY walks the asks, a SELL the bids (`wkpaper.snap_cost`'s `buy_N` / `sell_N`, bps against the state's mid). A
    long position buys at the entry and sells at the exit; a short the reverse. A leg's cost = the median over its bar's states of
    the side it crosses. A leg with fewer than FIVE states has NO COST ROW (validity (5): such a POSITION voids the read). A leg
    whose walk runs out of book at more than half of the states it has has NO MARKET: its position is counted and is out of M.
  - The hedge: R110's line — 2 × |beta| × the mean quoted half-spread (the median over a bar's states) of the OTHER cells of the
    weekend, entry and exit bars pooled; `tradfi.HEDGE_BPS` where no other cell has a state.
  - The statistic: `tradfi.stats` reads ONE cost column whatever the side, and cannot leave a position out. Here the cost depends on
    the side crossed and a position without a market is out of M, so `stats126` is `stats`' own loop, statement for statement, through
    `book126` — which calls `tradfi.book` itself on a frame whose legs column is the drawn side's (cost + hedge − HEDGE_BPS) and then
    drops the positions without a market. A planted test holds it equal to `tradfi.stats` to 1e-9 where the two sides cost the same
    and every position has a market; validity (1) runs the SAME path on R109's own sample and must return +90.506.
    In a shuffle a position's cost and market are those of the side the shuffle gives it.
  - The bar: M = the mean net-of-all return of the positions with a market, at 10,000; t_w over its weekend means; p = the share of
    shuffles whose net mean is at or above M. "The gross mean passes both": the gross mean of ALL the rule's positions (a gross
    return needs no book), its weekend t ≥ 2.0 and its shuffle p ≤ 0.05.
  - Validity (2): the article's text between its title and its footer is compared line for line with 2026-12-25's (the page's menus
    are not the rule); a different line STOPS the step with exit 3 before anything is fetched — a person reads the printed
    difference; `FT2_R126_RULES=same` is that person's word that no closed-hours rule changed.
  - Funding: `price`'s convention — the rates stamped inside (entry bar's close, exit bar's close], in bps of a long's cost. A
    position needs a stamp at or before its entry and one at or after its exit, and the count inside its hold must equal the
    count the neighbouring stamps' spacing implies — else it is a hole and voids the read (never zero).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import tradfi as tf
from . import wkpaper as wk

REG = "R126"
HEAD = f"### {REG} — REGISTERED"
HERE = Path(__file__).parent
NAMES = HERE / "r126_okx_names_20261225.csv"
NAMES_MD5 = "33cd9b07b22b6d4169796f1371570aef"
PLAN126 = {"names": 29, "cells": 475, "weekends": 18}       # the registration's count says 476: see the head
RAW = Path("data/raw/external/okx_wk")
OUT = Path("output/okxwk")
PLAN_MD = Path("docs/PLAN.md")
END = tf.END                                                       # 2026-09-15 00:00 UTC: nothing at or after it is asked for or read
FROM = tf.ORDERBOOK_FROM["EQUITY"]                                 # 2026-05-16 00:00 UTC: R109's first closure
BAR = pd.Timedelta(minutes=5)
STEP_S, STATES, MIN_STATES = 30, 10, 5
SIZES = wk.SIZES                                                   # 10,000 (the registered size), 25,000 and 50,000 (described)
T126, P126, NO_MARKET_MAX, MIN_WEEKENDS = 2.0, 0.05, 0.10, 14
THIN = ("CBRS", "AAOI", "ARM", "NBIS", "LITE", "COIN")             # EK (cclx)'s six
PAGE_REWRITTEN = date(2026, 8, 31)                                 # OKX's rule page: "updated" that day (described split)
API = "https://www.okx.com"
RULES_URL = f"{API}/help/stock-perpetuals"
RULES_SAVED = Path("data/raw/external/venue_rules_20261225/okx_stock_perpetuals_global_20261225.html")
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36", "Accept-Language": "en"}
PROBE = ("NVDA-USDT", date(2026, 6, 10))                           # a Wednesday: no closure, no cell's bar


def _ms(t) -> int:
    return int(pd.Timestamp(t).value // 10**6)


def _reg() -> str:
    """Validity (0) and the draft's guard: a commit id, the REGISTERED heading, not read before."""
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if (OUT / "read.json").exists():
        raise SystemExit(f"{REG} is READ — {OUT / 'read.json'} exists; it is read once")
    if HEAD not in PLAN_MD.read_text(encoding="utf-8"):
        raise SystemExit(f"{REG}: {PLAN_MD} carries no '{HEAD}' heading — a draft is not coded against, fetched for or read")
    return commit


# ---------------------------------------------------------------------------------------------------------------- the names and the plan
def names(path: Path | str | None = None) -> pd.DataFrame:
    """The 29 OKX contracts: symbol (OKX's instId), base, binance (R109's symbol of the same stock), utype, onboard (OKX's listing)."""
    p = NAMES if path is None else Path(path)
    if path is None and hashlib.md5(p.read_bytes()).hexdigest() != NAMES_MD5:
        raise SystemExit(f"{REG} VOID: {p} is not the registered names file ({NAMES_MD5})")
    d = pd.read_csv(p)
    d["onboard"] = pd.to_datetime(d.list_time_ms, unit="ms", utc=True)
    d["utype"] = "EQUITY"
    f5 = pd.read_csv(tf.TYPES)
    want = set(f5[(f5.contract_type == "TRADIFI_PERPETUAL") & (f5.underlying_type == "EQUITY")].symbol)
    if set(d.binance) != want or not (d.symbol == d.base + "-USDT-SWAP").all() or not (d.binance == d.base + "USDT").all():
        raise SystemExit(f"{REG} VOID: the names are not R109's 29 stocks ({sorted(set(d.binance) ^ want)})")
    if not ((d.ct_val == 1) & (d.ct_mult == 1)).all():
        raise SystemExit(f"{REG} VOID: a contract is not one share — the walk reads a level's size as shares")
    return d[["symbol", "base", "binance", "utype", "onboard"]].sort_values(["onboard", "symbol"]).reset_index(drop=True)


def plan_of(nm: pd.DataFrame, frozen: bool = True) -> pd.DataFrame:
    """R109's 18 closures for these names by `cells_plan`, a name listed on OKX a day or more before the closure."""
    p = tf.cells_plan(nm, end=END)
    p = p[p["mode"] == "orderbook"].sort_values(["saturday", "symbol"]).reset_index(drop=True)
    got = {"names": int(p.symbol.nunique()), "cells": int(len(p)), "weekends": int(p.saturday.nunique())}
    if frozen and got != PLAN126:
        raise SystemExit(f"{REG} VOID: the plan is {got}, registered {PLAN126}")
    return p


def early_plan(nm: pd.DataFrame) -> pd.DataFrame:
    """Described only: the closures before 2026-05-16 (this exchange's index was FIXED over them), by the same `cells_plan`."""
    p = tf.cells_plan(nm, end=END)
    return p[p["mode"] == "fixed"].sort_values(["saturday", "symbol"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------- http
def _get(url: str, timeout: int = 60, tries: int = 6) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise
        except Exception:                                          # noqa: BLE001 — a reset, a timeout
            if k == tries - 1:
                raise
        time.sleep(1.5 * (k + 1))
    raise RuntimeError("unreachable")


def _api(path: str, get=None) -> list:
    """One public call; OKX's envelope {"code": "0", "data": […]} — any other code is an error, never an empty answer."""
    j = json.loads((get or _get)(API + path))
    if str(j.get("code")) != "0":
        raise RuntimeError(f"OKX {path}: code {j.get('code')} {str(j.get('msg'))[:120]}")
    return j["data"]


# ---------------------------------------------------------------------------------------------------------------- the bars
def fetch_bars(inst: str, start: pd.Timestamp, root: Path | None = None, get=None, pause: float = 0.11) -> dict:
    """The name's confirmed 5m bars with start ≤ open < END, raw rows as served (newest first a page), one gz a name. The first request
    asks for bars BEFORE END; no request names a later time."""
    root = RAW if root is None else root
    f = root / "candles5m" / f"{inst}.jsonl.gz"
    if f.exists():
        return {"skip": 1}
    f.parent.mkdir(parents=True, exist_ok=True)
    a, z = _ms(start), _ms(END)
    rows, after, pages = [], z, 0
    while after > a:
        page = _api(f"/api/v5/market/history-candles?instId={inst}&bar=5m&after={after}&limit=100", get)
        pages += 1
        if not page:
            break
        ts = [int(r[0]) for r in page]
        assert max(ts) < after and max(ts) < z, f"{inst}: a bar at or after the time asked for"
        rows += [r for r in page if int(r[0]) >= a]
        after = min(ts)
        time.sleep(pause)
    tmp = f.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as g:
        for r in rows:
            g.write(json.dumps(r) + "\n")
    tmp.rename(f)
    return {"ok": 1, "rows": len(rows), "pages": pages}


def load_bars(symbols: list[str], root: Path | None = None) -> pd.DataFrame:
    """`build_cells`' frame from the raw rows: confirmed bars only, nothing at or after END (asserted: validity (3))."""
    root = RAW if root is None else root
    out = []
    for s in symbols:
        f = root / "candles5m" / f"{s}.jsonl.gz"
        if not f.exists():
            continue
        with gzip.open(f, "rt") as g:
            r = [json.loads(ln) for ln in g if ln.strip()]
        if not r:
            continue
        d = pd.DataFrame(r).iloc[:, :9]
        d.columns = ["ts", "open", "high", "low", "close", "vol", "vol_ccy", "vol_quote", "confirm"]
        d = d[d.confirm.astype(str) == "1"]
        o = pd.DataFrame({"symbol": s, "open_time": pd.to_datetime(d.ts.astype("int64"), unit="ms", utc=True)})
        for a, b in (("high", "high"), ("low", "low"), ("close", "close"), ("volume", "vol"), ("quote_volume", "vol_quote")):
            o[a] = d[b].astype("float64").to_numpy()
        out.append(o)
    if not out:
        return pd.DataFrame(columns=["symbol", "open_time", "high", "low", "close", "volume", "quote_volume"])
    p = pd.concat(out, ignore_index=True).drop_duplicates(["symbol", "open_time"], keep="last").sort_values(["symbol", "open_time"]).reset_index(drop=True)
    assert p.open_time.max() < END, "a bar at or after 2026-09-15 — validity (3)"
    return p


# ---------------------------------------------------------------------------------------------------------------- the history listing
def listing(module: int, family: str, first: date, last: date, get=None) -> list[dict]:
    """OKX's public history files of one instrument family for the days first … last: [{filename, url, size_mb, date_ms}, …]."""
    assert pd.Timestamp(last, tz="UTC") < END, "a history file of a day at or after 2026-09-15 is never listed"
    d = _api(f"/api/v5/public/market-data-history?module={module}&instType=SWAP&instFamilyList={family}&dateAggrType=daily"
             f"&begin={_ms(pd.Timestamp(first, tz='UTC'))}&end={_ms(pd.Timestamp(last, tz='UTC'))}", get)
    out = []
    for x in d:
        for det in x.get("details", []):
            for g in det.get("groupDetails", []):
                out.append({"filename": g.get("filename"), "url": g.get("url"), "size_mb": float(g.get("sizeMB") or 0), "date_ms": int(g.get("dateTs") or 0)})
    return out


# ---------------------------------------------------------------------------------------------------------------- the probe
def _members(path: Path):
    """(member name, a text line iterator) for a .zip, .tar.gz or .gz file — whatever the listing serves."""
    import io
    import tarfile
    import zipfile
    head = path.read_bytes()[:4]
    if head[:2] == b"PK":
        z = zipfile.ZipFile(path)
        for n in z.namelist():
            yield n, io.TextIOWrapper(z.open(n), encoding="utf-8", errors="replace")
    elif head[:2] == b"\x1f\x8b":
        try:
            t = tarfile.open(path, "r:gz")
            for m in t:
                if m.isfile():
                    yield m.name, io.TextIOWrapper(t.extractfile(m), encoding="utf-8", errors="replace")
        except tarfile.ReadError:
            yield path.name, gzip.open(path, "rt", encoding="utf-8", errors="replace")
    else:
        yield path.name, open(path, encoding="utf-8", errors="replace")


def probe() -> None:
    """ONE mid-week file's layout, in counts and a few clipped lines, and the reach of the two funding sources. No cell's bar is read."""
    _reg()
    family, day = PROBE
    root = RAW / "probe"
    root.mkdir(parents=True, exist_ok=True)
    for module, what in ((4, "order book, 400 levels"), (3, "funding rate"), (2, "1m bars"), (1, "trades")):
        try:
            L = listing(module, family, day, day)
            print(f"listing module {module} ({what}) {family} {day}: {len(L)} files", [(x["filename"], x["size_mb"], pd.Timestamp(x["date_ms"], unit="ms", tz="UTC").isoformat()) for x in L][:4], flush=True)
            if L:
                print("   url:", str(L[0]["url"])[:160], flush=True)
        except Exception as e:                                     # noqa: BLE001
            print(f"listing module {module} ({what}): FAILED {e!r}"[:300], flush=True)
    L = listing(4, family, day, day)
    if not L:
        raise SystemExit("probe: the 400-level listing is empty for the probe day")
    f = root / L[0]["filename"]
    if not f.exists():
        f.write_bytes(_get(L[0]["url"], timeout=600))
    print(f"file {f.name}: {f.stat().st_size:,} bytes, md5 {hashlib.md5(f.read_bytes()).hexdigest()}, first bytes {f.read_bytes()[:4]!r}", flush=True)
    for name, lines in _members(f):
        n, keys, actions, tsmin, tsmax, snaps, first = 0, {}, {}, None, None, [], []
        lv = {"snapshot": [], "update": []}
        seq = 0
        for ln in lines:
            n += 1
            if n <= 3:
                first.append(ln[:700])
            try:
                j = json.loads(ln)
            except Exception:                                      # noqa: BLE001
                keys["<not json>"] = keys.get("<not json>", 0) + 1
                continue
            for k in j:
                keys[k] = keys.get(k, 0) + 1
            a = str(j.get("action", "?"))
            actions[a] = actions.get(a, 0) + 1
            t = j.get("ts")
            if t is not None:
                t = int(t)
                tsmin = t if tsmin is None else min(tsmin, t)
                tsmax = t if tsmax is None else max(tsmax, t)
                if a == "snapshot":
                    snaps.append(t)
            if a in lv and len(lv[a]) < 2000:
                lv[a].append((len(j.get("asks", [])), len(j.get("bids", []))))
            seq += 1 if ("seqId" in j or "prevSeqId" in j) else 0
        print(f"member {name}: {n:,} lines; keys {keys}; actions {actions}; lines with a sequence id {seq:,}", flush=True)
        for i, ln in enumerate(first):
            print(f"   line {i + 1}: {ln}", flush=True)
        if tsmin is not None:
            print(f"   ts {pd.Timestamp(tsmin, unit='ms', tz='UTC')} … {pd.Timestamp(tsmax, unit='ms', tz='UTC')}", flush=True)
        if snaps:
            g = np.diff(np.array(sorted(snaps))) / 1000.0
            print(f"   snapshots {len(snaps)}: first {pd.Timestamp(min(snaps), unit='ms', tz='UTC')}, gaps s " + (f"median {np.median(g):.0f} max {g.max():.0f}" if len(g) else "(one)"), flush=True)
        for a, v in lv.items():
            if v:
                v = np.array(v)
                print(f"   {a}: levels a line (asks, bids) median {np.median(v[:, 0]):.0f}, {np.median(v[:, 1]):.0f}; max {v[:, 0].max()}, {v[:, 1].max()}", flush=True)
    for label, inst in (("NVDA-USDT-SWAP", "NVDA-USDT-SWAP"),):
        try:
            d = _api(f"/api/v5/public/funding-rate-history?instId={inst}&after={_ms(END)}&limit=100")
            ts = sorted(int(r["fundingTime"]) for r in d)
            print(f"funding by the call, {label}, stamps before 2026-09-15: {len(d)} rows" + (f", {pd.Timestamp(ts[0], unit='ms', tz='UTC')} … {pd.Timestamp(ts[-1], unit='ms', tz='UTC')}; "
                  f"spacings h {sorted(set(np.diff(ts) // 3_600_000))}; keys {sorted(d[0].keys())}" if d else ""), flush=True)
            d = _api(f"/api/v5/public/funding-rate-history?instId={inst}&after={_ms('2026-05-20')}&limit=100")
            ts = sorted(int(r["fundingTime"]) for r in d)
            print(f"funding by the call, {label}, stamps before 2026-05-20: {len(d)} rows" + (f", {pd.Timestamp(ts[0], unit='ms', tz='UTC')} … {pd.Timestamp(ts[-1], unit='ms', tz='UTC')}" if d else ""), flush=True)
        except Exception as e:                                     # noqa: BLE001
            print(f"funding by the call: FAILED {e!r}"[:300], flush=True)


ACTIONS = {"probe": probe}


def main(action: str) -> None:
    ACTIONS[action]()
