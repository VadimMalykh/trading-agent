"""Binance public archive (data.binance.vision) — list and fetch daily/monthly files.

Coverage measured 2026-09-15 for our pairs (USDⓈ-M futures, `data/futures/um/`):
  daily/bookDepth   cumulative depth (qty, notional) within ±1..±5 % of mid, every 30 s
                    (NOT best bid/ask — no spread in it)      2023-01-01 → today   ~0.5 MB/day/pair
  daily/metrics     5m open interest, long/short, taker ratios  2021-12-01 → today   ~10 KB/day/pair
                    (BTCUSDT alone from 2020-09-01; listed 2026-09-29 on 46 names — the "2020-09" first written here was BTC's)
  daily/aggTrades   the full tape                               2019-12 → today      ~5 MB/day (BTC)
  monthly/fundingRate                                           2020-01 → today      tiny
  daily/bookTicker  best bid/ask — DISCONTINUED (2023-05 → 2024); the historical spread must
                    come from aggTrades (buy/sell price bounce) or the collector's snapshots
  daily/klines/<sym>/1m                                         2019-12 → today (we hold 2022-08 → from the collector)
  monthly/premiumIndexKlines/<sym>/5m   the perpetual's price over the spot index, minus one (R20; listed 2026-09-28: 947 symbols)

Files land under data/raw/external/binance/<type>/<symbol>/<file>.zip, unchanged, with their
CHECKSUM verified (sha256). Fetching is resumable: existing verified files are skipped. Every
network call is retried with backoff (the 2026-09-15 first run died on a single connection
reset after 3 pairs), and a file that still fails after the retries is counted as 'err' and
the run continues — re-running the same command picks the stragglers up.
"""
from __future__ import annotations

import hashlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from pathlib import Path

LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DL = "https://data.binance.vision/"
ROOT = Path("data/raw/external/binance")
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


WORKERS = 24         # concurrent fetches; the files are small and the bottleneck is latency, not bandwidth
RETRIES = 6          # 6 tries with 2, 4, 8, 16, 32 s between them: ~1 min of outage is absorbed


def _get(url: str, timeout: int = 120) -> bytes:
    """GET with retries and exponential backoff; raises the last error after RETRIES tries."""
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 — URLError, ConnectionResetError, timeout, HTTPError 5xx
            if attempt == RETRIES - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def list_keys(prefix: str) -> list[str]:
    """Every key under prefix (paginated; the listing returns at most 1000 keys per page)."""
    keys, marker = [], ""
    while True:
        url = f"{LIST}?delimiter=/&prefix={prefix}&marker={marker}"
        root = ET.fromstring(_get(url, timeout=60))
        page = [c.find(NS + "Key").text for c in root.findall(NS + "Contents")]
        keys += page
        if root.find(NS + "IsTruncated").text != "true" or not page:
            return keys
        marker = page[-1]


def list_prefixes(prefix: str) -> list[str]:
    """Every 'directory' directly under prefix (the listing's CommonPrefixes), paginated; e.g. the symbols
    under data/futures/um/monthly/klines/. Returned as the last path component."""
    out, marker = [], ""
    while True:
        url = f"{LIST}?delimiter=/&prefix={prefix}&marker={marker}"
        root = ET.fromstring(_get(url, timeout=60))
        page = [c.find(NS + "Prefix").text for c in root.findall(NS + "CommonPrefixes")]
        out += [p.rstrip("/").rsplit("/", 1)[1] for p in page]
        nm = root.find(NS + "NextMarker")
        if root.find(NS + "IsTruncated").text != "true" or not page:
            return out
        marker = nm.text if nm is not None and nm.text else page[-1]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(key: str, dest: Path) -> str:
    """Download one archive file and its CHECKSUM; return 'ok' | 'skip' | 'bad' | 'err'."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.with_suffix(".zip.ok").exists():
        return "skip"
    try:
        body = _get(DL + key)
        want = _get(DL + key + ".CHECKSUM", timeout=60).decode().split()[0]
    except Exception as e:  # noqa: BLE001
        print(f"  err {key}: {e!r}", file=sys.stderr, flush=True)
        return "err"
    tmp = dest.with_suffix(".zip.part")
    tmp.write_bytes(body)
    if _sha256(tmp) != want:
        tmp.unlink(missing_ok=True)
        return "bad"
    tmp.replace(dest)
    dest.with_suffix(".zip.ok").touch()
    return "ok"


def fetch_daily(kind: str, symbol: str, start: date, end: date, sub: str = "", market: str = "futures/um", root: Path | None = None) -> dict:
    """Daily files of `kind` (bookDepth, metrics, aggTrades, klines/<interval>) for [start, end]. `market` and `root` as in
    `fetch_monthly` (the spot market's files go to their own root)."""
    root = ROOT if root is None else root
    prefix = f"data/{market}/daily/{kind}/{symbol}/{sub + '/' if sub else ''}"
    have = {k.rsplit("/", 1)[1]: k for k in list_keys(prefix) if k.endswith(".zip")}
    counts = {"ok": 0, "skip": 0, "bad": 0, "err": 0, "missing": 0}
    jobs = []
    d = start
    while d <= end:
        name = f"{symbol}-{sub or kind}-{d:%Y-%m-%d}.zip"
        key = have.get(name)
        if key is None:
            counts["missing"] += 1
        else:
            jobs.append((key, root / kind / symbol / name))
        d += timedelta(days=1)
    # The archive serves small files with high latency (~1.7 s per file round trip from Doha, measured
    # 2026-09-15); parallel fetches keep the link busy. Each fetch is independent and idempotent
    # (checksum + .ok marker), so a restart never re-downloads a verified file.
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for status in ex.map(lambda j: _fetch(*j), jobs):
            counts[status] += 1
    return counts


def fetch_monthly(kind: str, symbol: str, sub: str = "", months: list[str] | None = None, market: str = "futures/um", root: Path | None = None) -> dict:
    """Monthly files of `kind` (fundingRate, klines/<interval> via `sub`); `months` = ['2022-04', …] or all.
    A monthly kline file lands next to the daily ones under ROOT/klines/<symbol>/ (same name pattern,
    `<symbol>-<interval>-YYYY-MM.zip`; ingest_klines reads both and drops duplicate bars). `market` is the archive's
    market path (`futures/um` the perpetuals; `spot` the spot market, decision BH1) and `root` where the files land
    (ROOT when None — the spot files go to their own root so that no perpetual reader ever picks one up)."""
    root = ROOT if root is None else root
    prefix = f"data/{market}/monthly/{kind}/{symbol}/{sub + '/' if sub else ''}"
    counts = {"ok": 0, "skip": 0, "bad": 0, "err": 0, "missing": 0}
    keys = [k for k in list_keys(prefix) if k.endswith(".zip") and f"{symbol}-{sub or kind}-" in k]
    if months is not None:
        want = {f"{symbol}-{sub or kind}-{m}.zip" for m in months}
        keys = [k for k in keys if k.rsplit("/", 1)[1] in want]
        counts["missing"] = len(want) - len(keys)
    jobs = [(k, root / kind / symbol / k.rsplit("/", 1)[1]) for k in keys]
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for status in ex.map(lambda j: _fetch(*j), jobs):
            counts[status] += 1
    return counts


def months_between(s: date, e: date) -> list[str]:
    out, y, m = [], s.year, s.month
    while (y, m) <= (e.year, e.month):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def main(kinds: list[str], symbols: list[str], start: str, end: str | None, monthly: bool = False) -> None:
    s = date.fromisoformat(start)
    e = date.fromisoformat(end) if end else date.today() - timedelta(days=2)
    total_err = 0
    for kind in kinds:
        for sym in symbols:
            if kind == "fundingRate":                         # with --monthly only the months of [start, end] (R25: nothing of an unread fold is fetched)
                c = fetch_monthly(kind, sym, months=months_between(s, e) if monthly else None)
            elif "lines/" in kind and monthly:                # klines/<interval>, premiumIndexKlines/<interval>, …
                c = fetch_monthly(kind.split("/", 1)[0], sym, sub=kind.split("/", 1)[1], months=months_between(s, e))
            elif "lines/" in kind:
                c = fetch_daily(kind.split("/", 1)[0], sym, s, e, sub=kind.split("/", 1)[1])
            else:
                c = fetch_daily(kind, sym, s, e)
            total_err += c.get("err", 0) + c.get("bad", 0)
            print(f"{kind:<12} {sym:<13} {c}", flush=True)
    if total_err:
        print(f"archive fetch done with {total_err} errors — re-run the same command to pick them up",
              file=sys.stderr)
        sys.exit(1)
    print("archive fetch done", file=sys.stderr)
