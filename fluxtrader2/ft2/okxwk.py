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
  - THE AMENDMENT (PLAN §8, "R126 — AMENDMENT (SPCX while OKX ran it as a pre-market contract)", REGISTERED 2026-12-25 ≈ 17:20 UTC,
    written after the label-free check and before any return was read): SPCX-USDT-SWAP is not a cell of a weekend whose closure
    begins before 2026-06-12 16:30 UTC, the contract's `preMktSwTime` in OKX's instrument list. Four of the 475 rows leave (the
    weekends of 05-16, 05-23, 05-30, 06-06) BEFORE the volume line and the feature — the name is then in no beta's "others", no
    others' mean and no hedge line of those weekends: the plan is 471 rows, asserted. The closures before 2026-05-16 (described)
    lose it by the same clause. Every step refuses while that heading is a draft.
  - Added 2026-12-25 for R127 (`ft2/okxf6.py`, the same rule on OKX's weekends after this block's cut), after this block was read:
    the functions that assert or count against the cut take it as an argument (`end`, `end_ms`) whose default is THIS block's
    2026-09-15 — every call of this module's own steps is unchanged, and its tests hold that.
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
AMEND = f"### {REG} — AMENDMENT (SPCX while OKX ran it as a pre-market contract) — REGISTERED"
HERE = Path(__file__).parent
NAMES = HERE / "r126_okx_names_20261225.csv"
NAMES_MD5 = "33cd9b07b22b6d4169796f1371570aef"
PLAN_RULE = {"names": 29, "cells": 475, "weekends": 18}     # R126's own rule (its Cells line says 476: see the head)
PLAN126 = {"names": 29, "cells": 471, "weekends": 18}       # after the amendment: SPCX's four rows before its `preMktSwTime` leave
PREMKT = {"SPCX-USDT-SWAP": pd.Timestamp(1781281800000, unit="ms", tz="UTC")}    # OKX's instrument list saved 2026-12-25: 2026-06-12 16:30 UTC; no other of the 29 carries the field
RAW = Path("data/raw/external/okx_wk")
OUT = Path("output/okxwk")
PLAN_MD = Path("docs/PLAN.md")
END = tf.END                                                       # 2026-09-15 00:00 UTC: nothing at or after it is asked for or read
FROM = tf.ORDERBOOK_FROM["EQUITY"]                                 # 2026-05-16 00:00 UTC: R109's first closure
BAR = pd.Timedelta(minutes=5)
PAGE = 300                                                         # bars a request (the call serves 300; 100 a request was 2.6 h from the work VM)
STEP_S, STATES, MIN_STATES = 30, 10, 5
SIZES = wk.SIZES                                                   # 10,000 (the registered size), 25,000 and 50,000 (described)
T126, P126, NO_MARKET_MAX, MIN_WEEKENDS = 2.0, 0.05, 0.10, 14
THIN = ("CBRS", "AAOI", "ARM", "NBIS", "LITE", "COIN")             # EK (cclx)'s six
PAGE_REWRITTEN = date(2026, 8, 31)                                 # OKX's rule page: "updated" that day (described split)
API = "https://www.okx.com"
RULES_URL = f"{API}/en-us/help/stock-perpetuals"                  # the page whose text of 2026-12-25 has the registered md5 (32202388…)
RULES_SAVED = Path("data/raw/external/venue_rules_20261225/okx_stock_perpetuals_20261225.html")
RULES_HTML_MD5, RULES_TXT_MD5 = "f7341e7e08b5d3ec27450345395341bb", "32202388545bd87b334fcf75644dd0cc"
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
    text = PLAN_MD.read_text(encoding="utf-8")
    for h in (HEAD, AMEND):
        if h not in text:
            raise SystemExit(f"{REG}: {PLAN_MD} carries no '{h}' heading — a draft is not coded against, fetched for or read")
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
    rule = _count(p)
    p = not_premarket(p)
    got = _count(p)
    if frozen and (rule, got) != (PLAN_RULE, PLAN126):
        raise SystemExit(f"{REG} VOID: the plan is {rule} by the rule and {got} after the amendment, registered {PLAN_RULE} and {PLAN126}")
    return p


def _count(p: pd.DataFrame) -> dict:
    return {"names": int(p.symbol.nunique()), "cells": int(len(p)), "weekends": int(p.saturday.nunique())}


def not_premarket(p: pd.DataFrame) -> pd.DataFrame:
    """The amendment's clause: a name is not a cell of a weekend whose closure begins before OKX's `preMktSwTime` of its contract."""
    until = p.symbol.map(PREMKT)
    return p[~(p.close < until).fillna(False).to_numpy(dtype=bool)].reset_index(drop=True)


def early_plan(nm: pd.DataFrame) -> pd.DataFrame:
    """Described only: the closures before 2026-05-16 (this exchange's index was FIXED over them), by the same `cells_plan`."""
    p = tf.cells_plan(nm, end=END)
    return not_premarket(p[p["mode"] == "fixed"].sort_values(["saturday", "symbol"]).reset_index(drop=True))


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
def fetch_bars(inst: str, start: pd.Timestamp, root: Path | None = None, get=None, pause: float = 0.06, end: pd.Timestamp | None = None) -> dict:
    """The name's confirmed 5m bars with start ≤ open < END, raw rows as served (newest first a page), one gz a name. The first request
    asks for bars BEFORE END; no request names a later time."""
    root = RAW if root is None else root
    f = root / "candles5m" / f"{inst}.jsonl.gz"
    if f.exists():
        return {"skip": 1}
    f.parent.mkdir(parents=True, exist_ok=True)
    a, z = _ms(start), _ms(END if end is None else end)
    rows, after, pages = [], z, 0
    while after > a:
        page = _api(f"/api/v5/market/history-candles?instId={inst}&bar=5m&after={after}&limit={PAGE}", get)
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


def load_bars(symbols: list[str], root: Path | None = None, end: pd.Timestamp | None = None) -> pd.DataFrame:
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
    assert p.open_time.max() < (END if end is None else end), "a bar at or after the cut — validity (3)"
    return p


# ---------------------------------------------------------------------------------------------------------------- the history listing
def listing(module: int, family: str, first: date, last: date, get=None, end: pd.Timestamp | None = None) -> list[dict]:
    """OKX's public history files of one instrument family for the days first … last: [{filename, url, size_mb, date_ms}, …]."""
    assert pd.Timestamp(last, tz="UTC") < (END if end is None else end), "a history file of a day at or after the cut is never listed"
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


# ---------------------------------------------------------------------------------------------------------------- validity (2): the rule page
def page_text(b: bytes) -> str:
    """The saved text's own conversion (scripts/el_rules_probe.py, 2026-12-25), token for token."""
    import html
    import re
    t = b.decode("utf-8", "replace")
    t = re.sub(r"(?s)<(script|style)[^>]*>.*?</\1>", " ", t)
    t = re.sub(r"<(p|li|h\d|tr|br|div)[^>]*>", "\n", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(re.sub(r"[ \t]+", " ", t))
    return re.sub(r"\n\s*\n+", "\n", t)


def article(text: str) -> list[str]:
    """The article's own lines: after the line "Article", before the footer's "©" line. [] when the page has no such frame."""
    L = [ln.strip() for ln in text.split("\n")]
    L = [ln for ln in L if ln]
    try:
        a = L.index("Article")
        z = next(i for i in range(a, len(L)) if L[i].startswith("©"))
    except (ValueError, StopIteration):
        return []
    return L[a + 1:z]


def rules_check(get=None, word: str | None = None, root: Path | None = None) -> dict:
    """Validity (2), BEFORE the fetch: OKX's rule page now against 2026-12-25's. A different article line stops the step (exit 3)."""
    import difflib
    saved = RULES_SAVED.read_bytes()
    if hashlib.md5(saved).hexdigest() != RULES_HTML_MD5 or hashlib.md5(page_text(saved).encode()).hexdigest() != RULES_TXT_MD5:
        raise SystemExit(f"{REG} VOID (validity (2)): {RULES_SAVED} is not the page saved 2026-12-25 (text md5 {RULES_TXT_MD5})")
    new = (get or _get)(RULES_URL)
    root = RAW if root is None else root
    (root / "rules").mkdir(parents=True, exist_ok=True)
    (root / "rules" / f"okx_stock_perpetuals_{pd.Timestamp.now('UTC'):%Y%m%dT%H%M%S}.html").write_bytes(new)
    old_a, new_a = article(page_text(saved)), article(page_text(new))
    rep = {"saved_text_md5": RULES_TXT_MD5, "new_text_md5": hashlib.md5(page_text(new).encode()).hexdigest(), "article_lines_saved": len(old_a), "article_lines_now": len(new_a),
           "article_equal": bool(old_a) and old_a == new_a}
    rep["whole_text_equal"] = rep["new_text_md5"] == RULES_TXT_MD5
    if not rep["article_equal"]:
        rep["diff"] = list(difflib.unified_diff(old_a, new_a, lineterm="", n=0))[:120]
        word = os.environ.get("FT2_R126_RULES", "") if word is None else word
        print("validity (2): OKX's rule page differs from 2026-12-25's article:", *[x[:300] for x in rep["diff"]], sep="\n  ", flush=True)
        if word != "same":
            print(f"{REG} STOPPED before the fetch (validity (2)): a person reads the difference; FT2_R126_RULES=same is the word that no closed-hours rule changed", flush=True)
            raise SystemExit(3)
        rep["word"] = "same"
    print(f"validity (2): the rule page's article, {len(new_a)} lines against {len(old_a)} saved — {'EQUAL line for line' if rep['article_equal'] else 'DIFFERENT, passed on the word same'}"
          f" (the whole page's text {'equal' if rep['whole_text_equal'] else 'differs — menus and frame'})", flush=True)
    return rep


# ---------------------------------------------------------------------------------------------------------------- funding
MONTHS = ["2026-02", "2026-03", "2026-04", "2026-05", "2026-06", "2026-07", "2026-08"]     # OKX's monthly files (UTC+8 months); August's ends 2026-08-31 08:00 UTC
SEP = (date(2026, 9, 1), date(2026, 9, 14))                                               # September by DAILY files: the monthly one holds F6's days
STATIC = "https://static.okx.com/cdn/okex/traderecords/swaprates"


def _fund_rows(b: bytes) -> pd.DataFrame:
    import io
    import zipfile
    z = zipfile.ZipFile(io.BytesIO(b))
    d = pd.concat([pd.read_csv(io.BytesIO(z.read(n))) for n in z.namelist()], ignore_index=True)
    assert list(d.columns[:3]) == ["instrument_name", "funding_rate", "funding_time"], f"a funding file's columns are {list(d.columns)}"
    return pd.DataFrame({"symbol": d.instrument_name.astype(str), "ts": pd.to_datetime(d.funding_time.astype("int64"), unit="ms", utc=True), "rate": d.funding_rate.astype("float64")})


def fetch_funding(nm: pd.DataFrame, root: Path | None = None, get=None) -> dict:
    """The names' monthly files to 2026-08 and the all-names DAILY files 2026-09-01 … 14. A daily file is asked for only if, by the
    files already here, its last stamp falls before END (the days are UTC+8 days: a file's stamps end at 08:00 UTC of its date).
    A month for which OKX keeps no file of a listed name (404) is filled from that month's daily all-names files — the same history,
    cut by day (added 2026-12-25 after the fetch found SPCX's May file missing; before the check, no return read)."""
    root = RAW if root is None else root
    get = _get if get is None else get
    d = root / "funding"
    d.mkdir(parents=True, exist_ok=True)
    tot = {"ok": 0, "skip": 0, "none": [], "none_filled_by_daily_files": 0, "err": [], "held_back": []}
    gaps = set()
    for r in nm.itertuples():
        first = f"{(r.onboard + pd.Timedelta(hours=8)):%Y-%m}"
        for m in MONTHS:
            if m < first:
                continue
            f = d / f"{r.symbol}-fundingrates-{m}.zip"
            if f.exists():
                tot["skip"] += 1
                continue
            try:
                b = get(f"{STATIC}/monthly/{m.replace('-', '')}/{r.symbol}-fundingrates-{m}.zip")
                _fund_rows(b)
            except urllib.error.HTTPError as e:
                (tot["none"] if e.code == 404 else tot["err"]).append(f.name)
                if e.code == 404:                                  # OKX keeps no monthly file of this name: the month's DAILY all-names files hold its rows
                    gaps.add(m)
                continue
            except Exception as e:                                 # noqa: BLE001
                tot["err"].append(f"{f.name}: {e!r}"[:160])
                continue
            f.write_bytes(b)
            tot["ok"] += 1
            time.sleep(0.05)
    for m in sorted(gaps):
        for day in pd.date_range(f"{m}-01", pd.Timestamp(f"{m}-01") + pd.offsets.MonthEnd(0)).date:
            f = d / f"allswap-fundingrates-{day}.zip"
            if f.exists():
                continue
            try:
                b = get(f"{STATIC}/daily/{day:%Y%m%d}/allswap-fundingrates-{day}.zip")
                _fund_rows(b)
                f.write_bytes(b)
                tot["none_filled_by_daily_files"] += 1
            except Exception as e:                                 # noqa: BLE001
                tot["err"].append(f"{f.name}: {e!r}"[:160])
    lag = pd.Timedelta(0)
    day = SEP[0]
    while day <= SEP[1]:
        f = d / f"allswap-fundingrates-{day}.zip"
        if pd.Timestamp(day, tz="UTC") + lag >= END:
            tot["held_back"].append(str(day))
        elif f.exists():
            tot["skip"] += 1
        else:
            try:
                b = get(f"{STATIC}/daily/{day:%Y%m%d}/allswap-fundingrates-{day}.zip")
                _fund_rows(b)
                f.write_bytes(b)
                tot["ok"] += 1
            except Exception as e:                                 # noqa: BLE001
                tot["err"].append(f"{f.name}: {e!r}"[:160])
        if f.exists():
            lag = max(lag, _fund_rows(f.read_bytes()).ts.max() - pd.Timestamp(day, tz="UTC") + pd.Timedelta(milliseconds=1))
        day = (pd.Timestamp(day) + pd.Timedelta(days=1)).date()
    return tot


def load_funding(symbols: list[str], root: Path | None = None, end: pd.Timestamp | None = None) -> tuple[pd.DataFrame, int]:
    """(symbol, ts, rate) of the names and the count of THEIR rows at or after END in the files (validity (3): it must be 0)."""
    root = RAW if root is None else root
    parts = [_fund_rows(f.read_bytes()) for f in sorted((root / "funding").glob("*.zip"))]
    if not parts:
        return pd.DataFrame({"symbol": [], "ts": pd.to_datetime([], utc=True), "rate": []}), 0
    f = pd.concat(parts, ignore_index=True)
    end = END if end is None else end
    past = int((f.ts >= end).sum())
    f = f[f.symbol.isin(symbols) & (f.ts < end)]
    return f.drop_duplicates(["symbol", "ts"], keep="last").sort_values(["symbol", "ts"]).reset_index(drop=True), past


def fund_holes(c: pd.DataFrame, fund: pd.DataFrame) -> np.ndarray:
    """Per cell, True = a HOLE: no stamp at or before the entry bar's close, none at or after the exit bar's close, or a count inside
    the hold that is not what the two neighbouring stamps' distance and the name's spacing there imply."""
    F = {k: g.ts.to_numpy().astype("datetime64[ns]").astype("int64") for k, g in fund.groupby("symbol")}
    out = np.ones(len(c), dtype=bool)
    for j, r in enumerate(c.itertuples()):
        f = F.get(r.symbol)
        if f is None or len(f) < 3:
            continue
        te, tx = (r.t1 + BAR).value, (r.ta + BAR).value
        i0, i1 = np.searchsorted(f, te, side="right") - 1, np.searchsorted(f, tx, side="left")
        if i0 < 0 or i1 >= len(f):
            continue
        inside = i1 - i0 - 1
        near = np.diff(f[max(0, i0 - 6):i1 + 7])
        step = float(np.median(near))
        out[j] = not (step > 0 and abs((f[i1] - f[i0]) / step - (inside + 1)) < 0.01)
    return out


# ---------------------------------------------------------------------------------------------------------------- the order-book files
def bar_days(plan: pd.DataFrame, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row a (cell, bar): bar 'e' (opens at T1) or 'a' (opens at the reopening + 1 h), its open `t` and the UTC day of its file."""
    rows = []
    end = END if end is None else end
    for r in plan.itertuples():
        for b, t in (("e", r.reopen - tf.LEAD), ("a", r.reopen + tf.EXIT_A)):
            a, z = t - pd.Timedelta(seconds=902), t + pd.Timedelta(seconds=STEP_S * (STATES - 1))
            assert a.date() == z.date() == t.date() and pd.Timestamp(t.date(), tz="UTC") + pd.Timedelta(days=1) <= end, f"{r.symbol} {t}: the bar's window leaves its day or the cut"
            rows.append({"symbol": r.symbol, "saturday": r.saturday, "bar": b, "t": t, "day": t.date()})
    return pd.DataFrame(rows)


def book_name(symbol: str, day: date) -> str:
    return f"{symbol}-L2orderbook-400lv-{day}.tar.gz"


def fetch_books(plan: pd.DataFrame, root: Path | None = None, get=None, workers: int = 4, pause: float = 0.3, end: pd.Timestamp | None = None) -> dict:
    """Every planned cell's two files by OKX's own listing (name and size kept), one name-day once. Nothing of a day from 2026-09-15."""
    from concurrent.futures import ThreadPoolExecutor
    root = RAW if root is None else root
    get = _get if get is None else get
    jobs = bar_days(plan, end)[["symbol", "day"]].drop_duplicates().sort_values(["day", "symbol"]).to_records(index=False).tolist()

    def one(job):
        s, day = job
        f = root / "books" / s / book_name(s, day)
        meta = f.with_suffix(".json")
        if f.exists() and meta.exists():
            return {**json.loads(meta.read_text()), "status": "skip"}
        try:
            time.sleep(pause)
            L = [x for x in listing(4, s[:-5], day, day, get, end) if x["filename"] == f.name]
            if not L:
                return {"symbol": s, "day": str(day), "status": "unlisted"}
            b = get(L[0]["url"], 900)
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_bytes(b)
            tmp.rename(f)
            m = {"symbol": s, "day": str(day), "file": f.name, "listed_mb": L[0]["size_mb"], "bytes": len(b)}
            meta.write_text(json.dumps(m))
            return {**m, "status": "ok"}
        except Exception as e:                                     # noqa: BLE001
            return {"symbol": s, "day": str(day), "status": "err", "error": repr(e)[:200]}

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, jobs))
    tot = {k: sum(r["status"] == k for r in res) for k in ("ok", "skip", "unlisted", "err")}
    have = [r for r in res if r["status"] in ("ok", "skip")]
    ratio = [r["bytes"] / (r["listed_mb"] * 2**20) for r in have if r.get("listed_mb")]
    return {"name_days": len(jobs), **tot, "bytes": int(sum(r["bytes"] for r in have)), "bytes_over_listed_size": [round(min(ratio), 3), round(max(ratio), 3)] if ratio else None,
            "unlisted": [f"{r['symbol']} {r['day']}" for r in res if r["status"] == "unlisted"], "errors": [r for r in res if r["status"] == "err"][:20]}


# ---------------------------------------------------------------------------------------------------------------- the book's states
# The layout, as the probe found it on one mid-week file (NVDA-USDT-SWAP 2026-06-10, 71 MB, md5 13eb0834…; 2,497,537 lines):
LAYOUT = ("a file = one name, one UTC day: a .tar.gz with one member, a JSON object a line — instId, action, ts (ms), asks, bids. "
          "action 'snapshot' (96 a day, every 900 s, the first at 00:00:00.001): the book whole, 400 levels a side, best first, a level = [price, size in contracts "
          "(one share), number of orders]. action 'update' (about every 10 ms): only the levels that changed, size '0' = the level is gone. No sequence number. "
          "A state at an instant = the last snapshot at or before it, then every update with ts at or before it, in the file's order; before the file's first "
          "snapshot there is no state.")
END_MS = _ms(END)
BAND = 0.01                                                        # EK's one-sided scan: dollars within 1 % of the mid
ONE_SIDED = 0.10


def _levels(book: dict, rev: bool) -> list[tuple[float, float]]:
    return sorted(book.items(), reverse=rev)


def _apply(book: dict, rows: list) -> None:
    for r in rows:
        p, q = float(r[0]), float(r[1])
        if q == 0:
            book.pop(p, None)
        else:
            book[p] = q


def scan_file(path: Path, bars: list, day_scan: bool = True, sizes=SIZES, end_ms: int | None = None) -> dict:
    """ONE pass over a name-day's file. Per bar open t in `bars`: the states at t + 30 s × i (i = 0 … 9) — `wkpaper.snap_cost`'s row of
    the book as rebuilt at that instant, None where there is no snapshot yet or the book is empty or crossed. `day_scan`: at every
    snapshot of the day, each side's dollars within 1 % of the mid (EK's one-sided scan). Lines with ts at or after END are counted."""
    import tarfile
    end_ms = END_MS if end_ms is None else end_ms
    wins = sorted((_ms(t), _ms(t) - 902_000, [_ms(t) + 1000 * STEP_S * i for i in range(STATES)]) for t in bars)
    for a, b in zip(wins, wins[1:]):
        assert a[2][-1] < b[1], "two bars' windows overlap"
    out = {"bars": {str(w[0]): [] for w in wins}, "lines": 0, "past_end": 0, "snapshots": 0, "one_sided": 0, "crossed_snapshots": 0, "broken": False, "ts_max": None}
    bids, asks, valid, w, last = {}, {}, False, 0, None

    def emit(key):
        c = wk.snap_cost(_levels(bids, True), _levels(asks, False), sizes) if valid else None
        out["bars"][key].append(None if c is None else {k: (None if not np.isfinite(v) else float(v)) for k, v in c.items()})

    try:
        with tarfile.open(path, "r:gz") as tar:
            members = [m for m in tar if m.isfile()]
            assert len(members) == 1, f"{path.name}: {len(members)} members"
            for ln in tar.extractfile(members[0]):
                i = ln.find(b'"ts":"')
                if i < 0:
                    continue
                ts = int(ln[i + 6:ln.index(b'"', i + 6)])
                out["lines"] += 1
                last = ts
                if ts >= end_ms:
                    out["past_end"] += 1
                    continue
                snap = b'"action":"snapshot"' in ln[:120]
                if snap and day_scan:
                    j = json.loads(ln)
                    out["snapshots"] += 1
                    if j["bids"] and j["asks"] and float(j["asks"][0][0]) >= float(j["bids"][0][0]):
                        mid = (float(j["bids"][0][0]) + float(j["asks"][0][0])) / 2
                        bu = sum(float(p) * float(q) for p, q, *_ in j["bids"] if float(p) >= mid * (1 - BAND))
                        au = sum(float(p) * float(q) for p, q, *_ in j["asks"] if float(p) <= mid * (1 + BAND))
                        out["one_sided"] += int(min(bu, au) < ONE_SIDED * max(bu, au))
                    else:
                        out["crossed_snapshots"] += 1
                if w >= len(wins):
                    if not day_scan:
                        break
                    continue
                t0, a, inst = wins[w]
                if ts < a:
                    continue
                while inst and ts > inst[0]:
                    emit(str(t0))
                    inst.pop(0)
                if not inst:
                    w, valid = w + 1, False
                    bids.clear(); asks.clear()
                    if w < len(wins) and ts >= wins[w][1]:          # never: the windows are hours apart (asserted above)
                        raise AssertionError("a line belongs to two windows")
                    continue
                j = json.loads(ln)
                if snap:
                    bids.clear(); asks.clear()
                    valid = True
                if valid:
                    _apply(bids, j["bids"]); _apply(asks, j["asks"])
    except (EOFError, OSError, tarfile.TarError, ValueError) as e:
        out["broken"] = repr(e)[:160]
    out["ts_max"] = last
    return out


def _scan_job(job) -> dict:
    path, symbol, day, bars, cache, *rest = job
    end_ms = rest[0] if rest else None
    if Path(cache).exists():
        return json.loads(Path(cache).read_text())
    if not Path(path).exists():
        r = {"missing": True, "bars": {str(_ms(t)): [] for t in bars}, "lines": 0, "past_end": 0, "snapshots": 0, "one_sided": 0, "crossed_snapshots": 0, "broken": False, "ts_max": None}
    else:
        r = scan_file(Path(path), bars, end_ms=end_ms)
        r["missing"] = False
        r["bytes"] = Path(path).stat().st_size
    r.update({"symbol": symbol, "day": str(day)})
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(cache).with_suffix(".tmp")
    tmp.write_text(json.dumps(r))
    tmp.rename(cache)
    return r


def scan_all(plan: pd.DataFrame, root: Path | None = None, workers: int | None = None, end: pd.Timestamp | None = None) -> list[dict]:
    """Every planned name-day's file scanned once (cached under <root>/states/): the two-hour job of the check."""
    from multiprocessing import Pool
    root = RAW if root is None else root
    bd = bar_days(plan, end)
    tail = () if end is None else (_ms(end),)
    jobs = [(str(root / "books" / s / book_name(s, d)), s, d, list(g.t), str(root / "states" / f"{s}-{d}.json")) + tail for (s, d), g in bd.groupby(["symbol", "day"])]
    workers = int(os.environ.get("FT2_R126_WORKERS", "0")) or workers or min(8, os.cpu_count() or 1)
    if workers <= 1:
        return [_scan_job(j) for j in jobs]
    with Pool(workers) as pool:
        return list(pool.imap_unordered(_scan_job, jobs, chunksize=1))


def leg_table(plan: pd.DataFrame, scans: list[dict], sizes=SIZES, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row a (cell, bar): the states it has, the median quoted half-spread and, per size and side, the median walked cost over the
    states where the walk completes and the count where it runs out of book."""
    S = {(r["symbol"], r["day"]): r for r in scans}
    rows = []
    for r in bar_days(plan, end).itertuples():
        sc = S.get((r.symbol, str(r.day)))
        st = [x for x in (sc["bars"].get(str(_ms(r.t)), []) if sc else []) if x is not None]
        row = {"symbol": r.symbol, "saturday": r.saturday, "bar": r.bar, "t": r.t, "n_states": len(st), "file": bool(sc) and not sc.get("missing", True)}
        for col in ("half", "mid", "bid_usd", "ask_usd"):
            row[col] = float(np.median([x[col] for x in st])) if st else np.nan
        for n in sizes:
            for side in ("buy", "sell"):
                v = [x[f"{side}_{n}"] for x in st]
                ok = [x for x in v if x is not None]
                row[f"{side}_{n}"] = float(np.median(ok)) if ok else np.nan
                row[f"{side}_{n}_short"] = len(v) - len(ok)
        rows.append(row)
    return pd.DataFrame(rows)


def _side_cost(n_states, cost, short) -> tuple[np.ndarray, np.ndarray]:
    """(the leg's cost, no market): NaN cost for a leg without a cost row (fewer than MIN_STATES) or without a market."""
    norow = n_states < MIN_STATES
    nm = ~norow & (short > n_states / 2)
    return np.where(norow | nm, np.nan, cost), nm


def attach_costs(c: pd.DataFrame, legs: pd.DataFrame, sizes=SIZES) -> pd.DataFrame:
    """Per cell: `norow` (a leg with fewer than five states), per size the long's round trip (buy at the entry, sell at the exit) and
    the short's (sell, buy), `nmL_N` / `nmS_N` (that side's leg has no market), and the hedge by R110's line."""
    c = c.reset_index(drop=True).copy()
    L = legs.set_index(["symbol", "saturday", "bar"])
    key_e = pd.MultiIndex.from_arrays([c.symbol, c.saturday, ["e"] * len(c)])
    key_a = pd.MultiIndex.from_arrays([c.symbol, c.saturday, ["a"] * len(c)])
    e, a = L.reindex(key_e).reset_index(drop=True), L.reindex(key_a).reset_index(drop=True)
    ne, na = e.n_states.fillna(0).to_numpy(), a.n_states.fillna(0).to_numpy()
    c["n_e"], c["n_a"], c["half_e"], c["half_a"] = ne, na, e.half.to_numpy(), a.half.to_numpy()
    c["norow"] = (ne < MIN_STATES) | (na < MIN_STATES)
    for n in sizes:
        be, nbe = _side_cost(ne, e[f"buy_{n}"].to_numpy(), e[f"buy_{n}_short"].fillna(0).to_numpy())
        se, nse = _side_cost(ne, e[f"sell_{n}"].to_numpy(), e[f"sell_{n}_short"].fillna(0).to_numpy())
        ba, nba = _side_cost(na, a[f"buy_{n}"].to_numpy(), a[f"buy_{n}_short"].fillna(0).to_numpy())
        sa, nsa = _side_cost(na, a[f"sell_{n}"].to_numpy(), a[f"sell_{n}_short"].fillna(0).to_numpy())
        c[f"costL_{n}"], c[f"costS_{n}"] = be + sa, se + ba
        c[f"nmL_{n}"], c[f"nmS_{n}"] = (nbe | nsa) & ~c.norow.to_numpy(), (nse | nba) & ~c.norow.to_numpy()
    beta, he, ha, h = c.beta.abs().to_numpy(), c.half_e.to_numpy(), c.half_a.to_numpy(), np.full(len(c), tf.HEDGE_BPS)
    for i in c.groupby("saturday").indices.values():               # R110's line (`price110`): the OTHER cells' quoted half-spreads, entry and exit pooled
        for j, row in enumerate(i):
            o = np.concatenate([np.delete(he[i], j), np.delete(ha[i], j)])
            o = o[np.isfinite(o)]
            if len(o):
                h[row] = 2 * beta[row] * o.mean()
    c["hedge"] = h
    return c


# ---------------------------------------------------------------------------------------------------------------- the cells, the book, the statistic
def cells_of(plan: pd.DataFrame, perp: pd.DataFrame, vol_line: bool = True, end: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    """The read's ONE path from a plan and bars to cells: (R123's volume line,) then `build_cells` — R109's feature, call for call."""
    info = {}
    if vol_line:
        plan, info = tf.w_volume(plan, perp)
    return tf.build_cells(plan, perp, tf.closures("EQUITY", date(2025, 12, 1), (END if end is None else end).date())), info


def with_funding(c: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    """`fundA` by R109's own `price` (the rates stamped inside the hold, bps of a long's cost); its proxy legs are not this block's."""
    none = pd.DataFrame({"symbol": pd.Series(dtype=str), "day": pd.Series(dtype="datetime64[ns, UTC]"), "leg": pd.Series(dtype=float)})
    return tf.price(c, none, fund).drop(columns=["legsA", "legsB"])


def book126(c: pd.DataFrame, s: np.ndarray, n: int = tf.NOTIONAL) -> dict:
    """`tradfi.book` itself on the frame whose legs column is the side's own round trip + the cell's hedge − HEDGE_BPS (`book` takes
    the flat hedge off itself); then the positions without a market (or a cost row) leave the net rows. The gross of ALL stays."""
    cost = np.where(s > 0, c[f"costL_{n}"].to_numpy(), c[f"costS_{n}"].to_numpy())
    k = tf.book(c.assign(legsA=cost + c.hedge.to_numpy() - tf.HEDGE_BPS), "A", s)
    ok = np.isfinite(k["net"])
    return {"on": k["on"], "ok": ok, "gross_all": k["gross"], "week_all": k["week"], "gross": k["gross"][ok], "fee": k["fee"][ok], "net": k["net"][ok], "week": k["week"][ok]}


def _mean(v: np.ndarray) -> float:
    return float(v.mean()) if len(v) else np.nan


def stats126(c: pd.DataFrame, order: list, n: int = tf.NOTIONAL, draws: int = tf.DRAWS, seed: int = tf.SEED, quiet: bool = False) -> dict:
    """`tradfi.stats`' loop, statement for statement, through `book126`. The MDE comes FIRST, from the shuffles alone."""
    rng = np.random.default_rng(seed)
    x, wkd = c.x.to_numpy(), c.saturday.to_numpy()
    idx = {w: np.flatnonzero(wkd == w) for w in np.unique(wkd)}
    dg, dn, ds_ = np.empty(draws), np.empty(draws), np.empty(draws)
    for j in range(draws):
        xs = x.copy()
        for i in idx.values():
            xs[i] = x[rng.permutation(i)]
        d = book126(c, tf.sides(xs, wkd), n)
        dg[j], dn[j], ds_[j] = _mean(d["gross_all"]), _mean(d["net"]), tf._tw(d["net"], d["week"])[1] if len(d["net"]) else np.nan
    fin = np.isfinite(dn)
    out = {"book": "A", "size": n, "draws": draws, "draws_with_a_net": int(fin.sum()), "null_sd_gross": float(dg.std(ddof=1)), "null_mean_gross": float(dg.mean()), "null_mean_net": float(dn[fin].mean())}
    out["mde"] = 2.8 * float(np.nanmedian(ds_))
    if not quiet:
        print(f"  book (A) at {n:,}: MDE (2.8 × the weekend standard error of the net mean, the median over {draws} shuffles — no real x) = {out['mde']:.1f} bps a position; "
              f"the shuffle's sd of the gross mean {out['null_sd_gross']:.1f}", flush=True)
    k = book126(c, tf.sides(x, wkd), n)
    wm, wse, nw = tf._tw(k["net"], k["week"]) if len(k["net"]) else (np.nan, np.nan, 0)
    gm, gse, _ = tf._tw(k["gross_all"], k["week_all"])
    half = {w: (0 if i < len(order) / 2 else 1) for i, w in enumerate(order)}
    hv = np.array([half[w] for w in k["week_all"]])
    npos, nok = int(k["on"].sum()), int(k["ok"].sum())
    out.update({"positions": npos, "positions_with_a_market": nok, "no_market": npos - nok, "no_market_share": (npos - nok) / npos if npos else np.nan, "weekends": nw,
                "M_gross": _mean(k["gross_all"]), "M_gross_with_a_market": _mean(k["gross"]), "M_fee": _mean(k["fee"]), "M_net": _mean(k["net"]),
                "weekend_mean_net": wm, "se_w": wse, "t_w": wm / wse if wse and wse > 0 else np.nan, "t_w_gross": gm / gse if gse and gse > 0 else np.nan,
                "u_net": float((_mean(k["net"]) - dn[fin].mean()) / dn[fin].std(ddof=1)), "p_net": float((dn[fin] >= _mean(k["net"])).mean()),
                "u_gross": float((_mean(k["gross_all"]) - dg.mean()) / dg.std(ddof=1)), "p_gross": float((dg >= _mean(k["gross_all"])).mean()),
                "half1_gross": float(k["gross_all"][hv == 0].mean()) if (hv == 0).any() else np.nan,
                "half2_gross": float(k["gross_all"][hv == 1].mean()) if (hv == 1).any() else np.nan})
    out["verdict"] = verdict126(out)
    return out


def verdict126(s: dict) -> str:
    """R126's Bar line."""
    if s["no_market_share"] > NO_MARKET_MAX:
        return "NOT TRADEABLE AS PRICED"
    if s["M_net"] > 0 and s["t_w"] >= T126 and s["p_net"] <= P126:
        return "PAYS ON OKX"
    if s["t_w_gross"] >= T126 and s["p_gross"] <= P126 and s["M_net"] <= 0:
        return "UNDER THE COST"
    return "NOT DETECTABLE"


def _row(c: pd.DataFrame, n: int = tf.NOTIONAL, s: np.ndarray | None = None) -> dict:
    """A described row: the registered book's own positions (or the sides handed in) cut some way, at size n."""
    s = c.side.to_numpy() if s is None else s
    if not (s != 0).any():
        return {"cells": int(len(c)), "positions": 0}
    k = book126(c, s, n)
    m, se, nw = tf._tw(k["net"], k["week"]) if len(k["net"]) else (np.nan, np.nan, 0)
    cost = np.where(s > 0, c[f"costL_{n}"].to_numpy(), c[f"costS_{n}"].to_numpy())[s != 0]
    r1 = lambda v: None if not np.isfinite(v) else round(float(v), 1)   # noqa: E731
    return {"cells": int(len(c)), "positions": int(k["on"].sum()), "no_market": int((~k["ok"]).sum()), "weekends": nw, "M_gross": r1(_mean(k["gross_all"])), "M_fee": r1(_mean(k["fee"])),
            "M_net": r1(_mean(k["net"])), "t_w": None if not (se and se > 0) else round(m / se, 2), "round_trip_cost_median": r1(np.nanmedian(cost)) if np.isfinite(cost).any() else None,
            "round_trip_cost_mean": r1(np.nanmean(cost)) if np.isfinite(cost).any() else None}


# ---------------------------------------------------------------------------------------------------------------- validity (1)
def v1() -> tuple[dict, pd.DataFrame]:
    """Before any OKX bar is priced: THIS block's path (`cells_of`, `book126`) on R109's own names, bars and proxy costs returns
    `read.json`'s gross of book (A), +90.506, to 1e-6 (and, beside, its net)."""
    p = tf.R109 / "read.json"
    md5 = hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None
    if md5 != tf.R109_READ_MD5:
        raise SystemExit(f"{REG} VOID (validity (1)): {p} is {md5}, R109's read is {tf.R109_READ_MD5}")
    want = json.loads(p.read_text())["books"]["A"]
    nm = tf.names()
    eq = list(nm.symbol[nm.utype == "EQUITY"])
    plan = tf.cells_plan(nm)
    plan = plan[(plan.utype == "EQUITY") & (plan["mode"] == "orderbook")]
    pe = tf._load_perp(eq)
    fund = pd.read_parquet(tf.FUNDING, columns=["symbol", "ts", "rate"])
    fund = fund[fund.symbol.astype(str).isin(eq) & (fund.ts < END)].assign(symbol=lambda d: d.symbol.astype(str))
    c, _ = cells_of(plan, pe, vol_line=False)
    c = tf.price(c, tf.cost_rows(pe), fund)
    c[f"costL_{tf.NOTIONAL}"] = c[f"costS_{tf.NOTIONAL}"] = c.legsA
    c["hedge"] = tf.HEDGE_BPS
    c["side"] = tf.sides(c.x.to_numpy(), c.saturday.to_numpy())
    k = book126(c, c.side.to_numpy())
    rep = {"read_json_md5": md5, "cells": int(len(c)), "positions": int(k["on"].sum()), "weekends": int(c.saturday.nunique()), "M_gross": _mean(k["gross_all"]),
           "M_gross_read": float(want["M_gross"]), "M_net": _mean(k["net"]), "M_net_read": float(want["M_net"])}
    rep["pass"] = bool(abs(rep["M_gross"] - rep["M_gross_read"]) <= 1e-6 and abs(rep["M_gross_read"] - tf.R109_GROSS_A) < 1e-3)
    print(f"validity (1): this block's path on R109's sample — book (A) gross {rep['M_gross']:+.6f} against the read's {rep['M_gross_read']:+.6f} on {rep['positions']} positions, "
          f"{rep['weekends']} weekends ({rep['cells']} cells); beside: net {rep['M_net']:+.4f} against {rep['M_net_read']:+.4f} — {'PASS' if rep['pass'] else 'FAIL'}", flush=True)
    if not rep["pass"]:
        raise SystemExit(f"{REG} VOID (validity (1)): the read's code does not reproduce R109's gross mean — no OKX bar was priced")
    return rep, c


# ---------------------------------------------------------------------------------------------------------------- fetch, check, read
def fetch() -> None:
    """R126's fetch, on the work VM, after the registration's commit: validity (2) first, then the bars, the funding files, the books."""
    commit = _reg()
    nm = names()
    plan = plan_of(nm)
    OUT.mkdir(parents=True, exist_ok=True)
    rules = rules_check()
    from concurrent.futures import ThreadPoolExecutor

    def one(r):
        try:
            out = fetch_bars(r.symbol, r.onboard)
        except Exception as e:                                     # noqa: BLE001
            out = {"err": repr(e)[:200]}
        print(f"bars {r.symbol:18s} {out}", flush=True)
        return r.symbol, out

    with ThreadPoolExecutor(4) as ex:                              # four names at a time: under the call's 20 requests a 2 s
        bars = dict(ex.map(one, list(nm.itertuples())))
    fund = fetch_funding(nm)
    print("funding", {k: (v if isinstance(v, int) else len(v)) for k, v in fund.items()}, fund["none"][:8], fund["err"][:5], fund["held_back"], flush=True)
    books = fetch_books(plan)
    print("books", {k: v for k, v in books.items() if k not in ("errors", "unlisted")}, "unlisted", books["unlisted"][:10], "errors", books["errors"][:5], flush=True)
    rep = {"registration": REG, "fetched_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "plan": PLAN126, "validity_2": rules, "bars": bars, "funding": fund, "books": books}
    (OUT / "fetch.json").write_text(json.dumps(rep, indent=1, default=str))
    if any("err" in v for v in bars.values()) or fund["err"] or books["err"]:
        raise SystemExit(2)


def _frames(nm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    perp = load_bars(list(nm.symbol))
    fund, past = load_funding(list(nm.symbol))
    return perp, fund, past


def priced(plan: pd.DataFrame, perp: pd.DataFrame, fund: pd.DataFrame, legs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Plan + bars + funding + the legs' table → the cells with their sides, costs, hedge, funding and holes."""
    c, vol = cells_of(plan, perp)
    if c.empty:
        return c, vol
    c = attach_costs(with_funding(c, fund), legs)
    c["side"] = tf.sides(c.x.to_numpy(), c.saturday.to_numpy())
    c["fund_hole"] = fund_holes(c, fund)
    return c, vol


def _counts(c: pd.DataFrame) -> dict:
    n = c.groupby("saturday").size()
    p = c[c.side != 0].groupby("saturday").size()
    return {"cells": int(len(c)), "names": int(c.symbol.nunique()), "weekends_with_cells": int(len(n)), "positions": int((c.side != 0).sum()), "weekends_with_a_book": int(len(p)),
            "cells_a_weekend": {str(k): int(v) for k, v in n.items()}, "positions_a_weekend": {str(k): int(v) for k, v in p.items()}}


def _q(v, qs=(0.5, 0.9)) -> list:
    v = np.asarray(v, dtype="float64")
    v = v[np.isfinite(v)]
    return [None if not len(v) else round(float(np.quantile(v, q)), 2) for q in qs] + [None if not len(v) else round(float(v.mean()), 2)]


def cost_tables(c: pd.DataFrame, legs: pd.DataFrame, sizes=SIZES) -> dict:
    """Counts and walked costs only (bps): every cell's legs, both sides; then the positions' own round trips by the side they cross."""
    pos = c[c.side != 0]
    s = pos.side.to_numpy()
    out = {"all_cells_legs [median, 90 %, mean]": {}, "positions_round_trip [median, 90 %, mean]": {}, "positions_without_a_market": {}}
    for n in sizes:
        out["all_cells_legs [median, 90 %, mean]"][str(n)] = {"buy": _q(legs[f"buy_{n}"]), "sell": _q(legs[f"sell_{n}"]),
                                                             "legs_where_the_walk_runs_out_at_more_than_half": int(((legs[f"buy_{n}_short"] > legs.n_states / 2) | (legs[f"sell_{n}_short"] > legs.n_states / 2)).sum())}
        rt = np.where(s > 0, pos[f"costL_{n}"].to_numpy(), pos[f"costS_{n}"].to_numpy())
        out["positions_round_trip [median, 90 %, mean]"][str(n)] = _q(rt)
        out["positions_without_a_market"][str(n)] = int(np.where(s > 0, pos[f"nmL_{n}"].to_numpy(), pos[f"nmS_{n}"].to_numpy()).sum())
    out["quoted_half_spread_a_leg [median, 90 %, mean]"] = _q(legs.half)
    out["hedge_a_position [median, 90 %, mean]"] = _q(pos.hedge)
    out["touch_usd_a_leg [median, 10 %]"] = [round(float(np.nanmedian(np.minimum(legs.bid_usd, legs.ask_usd))), 0), round(float(np.nanquantile(np.minimum(legs.bid_usd, legs.ask_usd), 0.1)), 0)]
    return out


def selftest_states(tmp: Path) -> dict:
    """A planted name-day rebuilt to the cent: a snapshot, updates (a level replaced, one deleted, one added), a state before the
    file's first snapshot, a second snapshot that replaces the book."""
    import io
    import tarfile
    t = pd.Timestamp("2026-06-07 22:00", tz="UTC")
    T = _ms(t)
    L = [{"action": "update", "ts": T - 800_000, "asks": [["101", "5", "1"]], "bids": []},                                   # before any snapshot: no state
         {"action": "snapshot", "ts": T - 600_000 + 1, "asks": [["100.10", "50", "3"], ["100.20", "100", "2"], ["100.50", "1000", "9"]], "bids": [["99.90", "60", "1"], ["99.80", "200", "4"], ["99.00", "1000", "2"]]},
         {"action": "update", "ts": T + 29_000, "asks": [["100.10", "0", "0"]], "bids": [["99.90", "20", "1"]]},                # the best ask goes, the best bid thins
         {"action": "update", "ts": T + 59_000, "asks": [["100.15", "30", "1"]], "bids": []},
         {"action": "snapshot", "ts": T + 119_000, "asks": [["100.30", "400", "1"]], "bids": [["100.10", "400", "1"]]},
         {"action": "update", "ts": T + 400_000, "asks": [], "bids": [["100.20", "1", "1"]]}]
    body = "".join(json.dumps({"instId": "TEST-USDT-SWAP", "action": x["action"], "ts": str(x["ts"]), "asks": x["asks"], "bids": x["bids"]}, separators=(",", ":")) + "\n" for x in L).encode()   # the files' own form
    f = tmp / book_name("TEST-USDT-SWAP", t.date())
    tmp.mkdir(parents=True, exist_ok=True)
    with tarfile.open(f, "w:gz") as tar:
        ti = tarfile.TarInfo("TEST-USDT-SWAP-L2orderbook-400lv.data")
        ti.size = len(body)
        tar.addfile(ti, io.BytesIO(body))
    r = scan_file(f, [t], sizes=(10_000,))
    st = r["bars"][str(T)]
    mid0 = (99.90 + 100.10) / 2
    buy0 = (10_000 / (5_005 / 100.10 + 4_995 / 100.20) - mid0) / mid0 * 1e4          # 50 @ 100.10 = 5,005 USDT, the rest at 100.20
    mid1 = (99.90 + 100.20) / 2                                                      # after the first update
    sell1 = (mid1 - 10_000 / (1_998 / 99.90 + 8_002 / 99.80)) / mid1 * 1e4
    mid2 = (99.90 + 100.15) / 2
    ok = (len(st) == STATES and abs(st[0]["mid"] - mid0) < 1e-9 and abs(st[0]["buy_10000"] - buy0) < 1e-9 and abs(st[1]["mid"] - mid1) < 1e-9 and abs(st[1]["sell_10000"] - sell1) < 1e-9
          and abs(st[2]["mid"] - mid2) < 1e-9 and abs(st[4]["mid"] - 100.20) < 1e-9 and abs(st[9]["mid"] - 100.20) < 1e-9 and r["snapshots"] == 2 and r["past_end"] == 0)
    g = scan_file(f, [t - pd.Timedelta(minutes=10)], sizes=(10_000,))["bars"][str(T - 600_000)]                                 # its first instant precedes the first snapshot by 1 ms
    ok = ok and g[0] is None and g[1] is not None and abs(g[1]["mid"] - mid0) < 1e-9
    return {"pass": bool(ok), "states": len(st), "state_0_mid": st[0]["mid"], "state_0_buy_10000_bps": st[0]["buy_10000"], "by_hand": buy0}


def check() -> None:
    """Validity (4), label-free — read by a person before the read. Counts, stamps and walked costs only: no return, no label, no mean
    of a move is printed or written."""
    import tempfile
    commit = _reg()
    nm = names()
    plan = plan_of(nm)
    fetch_rep = json.loads((OUT / "fetch.json").read_text()) if (OUT / "fetch.json").exists() else None
    perp, fund, fund_past = _frames(nm)
    last = perp.groupby("symbol").open_time.agg(["min", "max", "size"])
    with tempfile.TemporaryDirectory() as td:
        st = selftest_states(Path(td))
    scans = scan_all(plan)
    legs = leg_table(plan, scans)
    c, vol = priced(plan, perp, fund, legs)
    cnt = _counts(c)
    pos = c[c.side != 0]
    Qv = {k: g.set_index("open_time").quote_volume for k, g in perp.groupby("symbol")}
    entry_usd = np.array([float(Qv[r.symbol].get(r.t1, 0.0)) for r in pos.itertuples()])
    bd = bar_days(plan)
    one = sorted(f"{r['symbol']} {r['day']} ({r['one_sided']} of {r['snapshots']})" for r in scans if r["snapshots"] and r["one_sided"] > r["snapshots"] / 2)
    fstep = {}
    for k, g in fund.groupby("symbol"):
        d = g.ts.diff().dropna().dt.total_seconds() / 3600
        for v, m in d.round(2).value_counts().items():
            fstep[str(v)] = fstep.get(str(v), 0) + int(m)
    rep = {"registration": REG, "checked_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "plan": PLAN126,
           "fetch": None if fetch_rep is None else {"at": fetch_rep["fetched_at"], "commit": fetch_rep["commit"], "validity_2": {k: v for k, v in fetch_rep["validity_2"].items() if k != "diff"},
                                                    "bars_with_an_error": [k for k, v in fetch_rep["bars"].items() if "err" in v], "funding": fetch_rep["funding"], "books": fetch_rep["books"]},
           "layout": LAYOUT, "planted_file_rebuilt": st,
           "bars": {"names": int(perp.symbol.nunique()), "rows": int(len(perp)), "first": str(perp.open_time.min()), "last": str(perp.open_time.max()),
                    "names_whose_last_bar_is_before_2026-09-14": sorted(last.index[last["max"] < END - pd.Timedelta(days=1)]),
                    "bars_with_volume_0_share": round(float((perp.volume <= 0).mean()), 4)},
           "validity_3_the_cut": {"bars_at_or_after_2026-09-15": int((perp.open_time >= END).sum()), "funding_rows_at_or_after": fund_past,
                                  "book_lines_at_or_after": int(sum(r["past_end"] for r in scans)), "book_files_of_a_day_at_or_after": int((pd.to_datetime(bd.day) >= END.tz_localize(None)).sum())},
           "book_files": {"name_days": len(scans), "missing": sorted(f"{r['symbol']} {r['day']}" for r in scans if r.get("missing")), "broken": sorted(f"{r['symbol']} {r['day']}: {r['broken']}" for r in scans if r["broken"]),
                          "lines": int(sum(r["lines"] for r in scans)), "snapshots_a_file [min, median, max]": [int(np.min([r["snapshots"] for r in scans])), float(np.median([r["snapshots"] for r in scans])), int(np.max([r["snapshots"] for r in scans]))],
                          "crossed_or_empty_snapshots": int(sum(r["crossed_snapshots"] for r in scans))},
           "volume_line": vol, "entering": cnt, "plan_rows_that_do_not_enter_after_the_volume_line": int(vol["plan_rows"] - vol["dropped"] - cnt["cells"]),
           "positions_whose_entry_bar_traded_less_than_10000_usdt": {"count": int((entry_usd < tf.NOTIONAL).sum()), "share": round(float((entry_usd < tf.NOTIONAL).mean()), 4) if len(pos) else None,
                                                                     "entry_bar_usdt [median, 10 %]": [round(float(np.median(entry_usd)), 0), round(float(np.quantile(entry_usd, 0.1)), 0)] if len(pos) else None},
           "states_a_leg": {"legs": int(len(legs)), "with_10": int((legs.n_states == STATES).sum()), "with_5_to_9": int(((legs.n_states >= MIN_STATES) & (legs.n_states < STATES)).sum()),
                            "with_fewer_than_5": int((legs.n_states < MIN_STATES).sum()), "cells_without_a_cost_row": int(c.norow.sum()),
                            "POSITIONS_without_a_cost_row": sorted(f"{r.symbol} {r.saturday}" for r in pos[pos.norow].itertuples())},
           "one_sided_name_days (a side's dollars within 1 % under a tenth of the other's at more than half the day's snapshots)": one,
           "funding": {"rows": int(len(fund)), "names": int(fund.symbol.nunique()), "first": str(fund.ts.min()), "last": str(fund.ts.max()), "spacings_h": fstep,
                       "cells_with_a_hole": int(c.fund_hole.sum()), "POSITIONS_with_a_hole": sorted(f"{r.symbol} {r.saturday}" for r in pos[pos.fund_hole].itertuples()),
                       "settlements_inside_a_positions_hold": {str(k): int(v) for k, v in pd.Series([int(((fund.ts[fund.symbol == r.symbol] > r.t1 + BAR) & (fund.ts[fund.symbol == r.symbol] <= r.ta + BAR)).sum()) for r in pos.itertuples()]).value_counts().items()}},
           "walked_cost_bps": cost_tables(c, legs), "validity_6_weekends_with_a_book": cnt["weekends_with_a_book"]}
    rep["pass"] = bool(fetch_rep is not None and st["pass"] and not rep["fetch"]["bars_with_an_error"] and not fetch_rep["funding"]["err"] and not fetch_rep["books"]["err"]
                       and not any(rep["validity_3_the_cut"].values()) and not rep["states_a_leg"]["POSITIONS_without_a_cost_row"] and not rep["funding"]["POSITIONS_with_a_hole"]
                       and cnt["weekends_with_a_book"] >= MIN_WEEKENDS)
    OUT.mkdir(parents=True, exist_ok=True)
    legs.to_parquet(OUT / "legs.parquet", index=False)
    rep["legs_md5"] = hashlib.md5((OUT / "legs.parquet").read_bytes()).hexdigest()
    (OUT / "check.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    print(f"\n{REG} check (no return read): {'PASS' if rep['pass'] else 'NOT PASSED — the read would void or not be read; nothing is spent'}", flush=True)


def described(c: pd.DataFrame, c109: pd.DataFrame, nm: pd.DataFrame, perp: pd.DataFrame, order: list) -> dict:
    """No gate, none a candidate. Each row is tried on its own: one that fails says so and the rest stand."""
    from scipy.stats import spearmanr
    d = {}

    def put(key, fn):
        try:
            d[key] = fn()
        except Exception as e:                                     # noqa: BLE001
            d[key] = f"FAILED: {e!r}"[:300]

    sub = lambda m: c[m].reset_index(drop=True)                    # noqa: E731
    base = c.symbol.map(nm.set_index("symbol").base)
    for n in SIZES[1:]:
        put(f"at_{n}", lambda n=n: _row(c, n))
    put("at_10000_again (the gate's own positions)", lambda: _row(c))
    hol = c.holiday.to_numpy()
    put("holiday_joined_weekends", lambda: _row(sub(hol)))
    put("plain_weekends", lambda: _row(sub(~hol)))
    put("labor_day_weekend_2026-09-05", lambda: _row(sub((c.saturday == date(2026, 9, 5)).to_numpy())))
    first = set(order[: (len(order) + 1) // 2])
    h = c.saturday.isin(first).to_numpy()
    put("first_half_of_the_weekends", lambda: _row(sub(h)))
    put("second_half", lambda: _row(sub(~h)))
    thin = base.isin(THIN).to_numpy()
    put("positions_on_the_six_thin_names", lambda: _row(sub(thin)))
    put("positions_on_the_other_names", lambda: _row(sub(~thin)))
    late = (c.saturday >= PAGE_REWRITTEN).to_numpy()
    put("weekends_before_the_page_was_rewritten_2026-08-31", lambda: _row(sub(~late)))
    put("weekends_after", lambda: _row(sub(late)))

    def beside():
        b = c.assign(binance=c.symbol.map(nm.set_index("symbol").binance))
        j = b.merge(c109[["symbol", "saturday", "x", "hA", "side", "pe", "pa"]].rename(columns={"symbol": "binance", "x": "x_b", "hA": "hA_b", "side": "side_b", "pe": "pe_b", "pa": "pa_b"}), on=["binance", "saturday"], how="inner")
        on = j.side != 0
        same = on & (j.side == j.side_b)
        k109 = tf.book(c109, "A", c109.side.to_numpy())
        out = {"cells_in_both_frames": int(len(j)), "okx_positions_in_both": int(on.sum()), "of_them_the_same_side_on_this_exchange": int(same.sum()),
               "of_them_the_opposite_side": int((on & (j.side == -j.side_b)).sum()), "this_exchange_positions_in_both": int((j.side_b != 0).sum()),
               "rank_corr_x_pooled": round(float(spearmanr(j.x, j.x_b).statistic), 4),
               "rank_corr_x_by_weekend_mean": round(float(np.mean([spearmanr(g.x, g.x_b).statistic for _, g in j.groupby("saturday") if len(g) >= tf.MIN_N])), 4),
               "okx_positions_gross_on_okx_bps": round(float((j.side[on] * j.hA[on]).mean()), 1), "the_same_positions_gross_on_this_exchange_bps": round(float((j.side[on] * j.hA_b[on]).mean()), 1),
               "R109s_own_positions_on_this_exchange": {"positions": int(k109["on"].sum()), "M_gross": round(float(k109["gross"].mean()), 1), "M_net": round(float(k109["net"].mean()), 1)},
               "okx_close_less_this_exchanges_at_the_entry_bar_bps [median, median |.|, 90 % |.|]": None, "at_the_exit_bar_bps [median, median |.|, 90 % |.|]": None}
        for key, a, b_ in (("okx_close_less_this_exchanges_at_the_entry_bar_bps [median, median |.|, 90 % |.|]", "pe", "pe_b"), ("at_the_exit_bar_bps [median, median |.|, 90 % |.|]", "pa", "pa_b")):
            g = np.log(j[a] / j[b_]).to_numpy() * 1e4
            out[key] = [round(float(np.median(g)), 1), round(float(np.median(np.abs(g))), 1), round(float(np.quantile(np.abs(g), 0.9)), 1)]
        return out

    put("beside_this_exchange (R109's saved sample; a gap between venues is a row, not a trade)", beside)

    def early():
        e, vol = cells_of(early_plan(nm), perp)
        if e.empty:
            return {"cells": 0}
        s = tf.sides(e.x.to_numpy(), e.saturday.to_numpy())
        on = s != 0
        if not on.any():
            return {"cells": int(len(e)), "positions": 0, "weekends_with_cells": int(e.saturday.nunique())}
        g = s[on] * e.hA.to_numpy()[on]
        m, se, nw = tf._tw(g, e.saturday.to_numpy()[on])
        return {"cells": int(len(e)), "positions": int(on.sum()), "weekends": nw, "M_gross": round(float(g.mean()), 1), "M_fee_only": round(float(g.mean() - 2 * tf.FEE_BPS), 1),
                "t_w_gross": None if not (se and se > 0) else round(m / se, 2), "volume_line": vol, "note": "no book file was fetched for these closures: gross and fee only"}

    put("the_closures_before_2026-05-16 (this exchange's index was fixed over them)", early)
    return d


def read() -> None:
    """R126, ONCE: validity (0)–(6), the MDE, book (A) against the bar, then the described rows → output/okxwk/. No ledger row."""
    commit = _reg()
    chk = json.loads((OUT / "check.json").read_text()) if (OUT / "check.json").exists() else None
    if chk is None or not chk.get("pass"):
        raise SystemExit(f"{REG}: the label-free check ({OUT / 'check.json'}) is missing or did not pass — validity (4) comes BEFORE the read")
    nm = names()
    plan = plan_of(nm)
    order = sorted(plan.saturday.unique())
    print(f"{REG}: commit {commit}; {len(nm)} names, {len(plan)} plan rows on {len(order)} weekends; the check of {chk['checked_at']} at {chk['commit']} passed; "
          f"validity (2) at the fetch: {chk['fetch']['validity_2']}", flush=True)
    r1, c109 = v1()
    perp, fund, fund_past = _frames(nm)
    scans = scan_all(plan)
    legs = leg_table(plan, scans)
    past = {"bars": int((perp.open_time >= END).sum()), "funding_rows": fund_past, "book_lines": int(sum(r["past_end"] for r in scans))}
    print(f"validity (3): at or after 2026-09-15 — {past}; the last bar read {perp.open_time.max()}", flush=True)
    if any(past.values()):
        raise SystemExit(f"{REG} VOID (validity (3)): {past} — no return was read")
    c, vol = priced(plan, perp, fund, legs)
    cnt = _counts(c)
    pos = c[c.side != 0]
    print(f"  the volume line dropped {vol['dropped']} of {vol['plan_rows']} plan rows; ENTER {cnt['cells']} cells ({cnt['names']} names) on {cnt['weekends_with_cells']} weekends; "
          f"positions {cnt['positions']} on {cnt['weekends_with_a_book']} weekends", flush=True)
    holes = {"positions_without_a_cost_row": sorted(f"{r.symbol} {r.saturday}" for r in pos[pos.norow].itertuples()), "positions_with_a_funding_hole": sorted(f"{r.symbol} {r.saturday}" for r in pos[pos.fund_hole].itertuples())}
    print(f"validity (5): positions without a cost row {len(holes['positions_without_a_cost_row'])}, with a funding hole {len(holes['positions_with_a_funding_hole'])}", flush=True)
    if any(holes.values()):
        raise SystemExit(f"{REG} VOID (validity (5)): {holes} — a hole is never read as zero; no return was read")
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"registration": REG, "read_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "names_md5": NAMES_MD5, "plan": PLAN126, "fee_bps_a_side": tf.FEE_BPS,
           "validity_1": r1, "validity_2_at_the_fetch": chk["fetch"]["validity_2"], "validity_3": past, "validity_5": holes, "volume_line": vol, "entering": cnt, "weekends": [str(w) for w in order],
           "check": {"at": chk["checked_at"], "commit": chk["commit"], "legs_md5": chk.get("legs_md5")}}
    if cnt["weekends_with_a_book"] < MIN_WEEKENDS:
        rec["verdict"] = "NOT READ"
        (OUT / "read.json").write_text(json.dumps(rec, indent=1, default=str))
        print(f"\n{REG} — **NOT READ** (validity (6)): {cnt['weekends_with_a_book']} weekends with a book, {MIN_WEEKENDS} needed; no return was read")
        return
    c.to_parquet(OUT / "cells.parquet", index=False)
    print("the MDE, before M:", flush=True)
    s = stats126(c, order)
    line = s["verdict"]
    print(f"  book (A) — **{line}**: net of all {s['M_net']:+.1f} bps a position (fee only {s['M_fee']:+.1f}, gross {s['M_gross']:+.1f}) on {s['positions_with_a_market']} positions with a market of {s['positions']} "
          f"({s['no_market']} without, {s['no_market_share']:.1%}), {s['weekends']} weekends; t_w {s['t_w']:+.2f} (se {s['se_w']:.1f}), the gross's t_w {s['t_w_gross']:+.2f}; "
          f"shuffle: net u {s['u_net']:+.2f} p {s['p_net']:.4f}, gross u {s['u_gross']:+.2f} p {s['p_gross']:.4f}; halves gross {s['half1_gross']:+.1f} / {s['half2_gross']:+.1f}", flush=True)
    rec.update({"verdict": line, "book_A": s, "beta": {"median": float(c.beta.median()), "p05": float(c.beta.quantile(0.05)), "p95": float(c.beta.quantile(0.95))},
                "walked_cost_bps": cost_tables(c, legs)})
    (OUT / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\n{REG} READ — the line: **{line}**", flush=True)
    rec["described"] = described(c, c109, nm, perp, order)
    (OUT / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print("described (no gate):", json.dumps(rec["described"], indent=1, default=str), flush=True)


ACTIONS = {"probe": probe, "fetch": fetch, "check": check, "read": read}


def main(action: str) -> None:
    ACTIONS[action]()
