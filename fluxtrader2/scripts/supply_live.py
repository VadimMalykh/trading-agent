#!/usr/bin/env python3
"""The daily supply recorder (PLAN P8 decision DF1) — runs ON the serve host from the systemd timer ft2-supply at 23:40:10 UTC.

No free source serves a coin's circulating supply or market cap before the last 365 days (DE1's audit, 2026-11-28), so the history is
recorded from now: point-in-time by construction — a file holds what the source said at its fetch minute, never a later revision.
Two independent sources a day, each saved AS ANSWERED, gzipped, one line a page, under data/raw/external/supply_live/:
  coinpaprika_<YYYYMMDD>T<HHMM>Z.jsonl.gz   GET /v1/tickers — one request, the 2,000 largest coins: rank, total_supply, max_supply, and
                                            quotes.USD price / market_cap (the circulating supply is market_cap / price)
  coingecko_<YYYYMMDD>T<HHMM>Z.jsonl.gz     GET /coins/markets pages 1…8 — the 2,000 largest: circulating_supply, total_supply, max_supply,
                                            market_cap, fully_diluted_valuation
The name carries the minute the run STARTED; a file is never overwritten. One row a source in output/supply_live/fetch_log.csv:
started_utc, done_utc, source, file, raw_bytes, raw_md5, coins, status. A source that fails leaves no file, a log row `error: …` and exit 1;
nothing is back-filled — a missed day is gone. Standard library only; nothing is joined to a price or a return here.
A value is known at its file's minute: a study that decides at 00:00 UTC of day d may use the file started on d-1."""
import datetime as dt
import gzip
import hashlib
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(os.environ.get("FT2_ROOT", pathlib.Path(__file__).resolve().parent.parent))
RAW = ROOT / "data" / "raw" / "external" / "supply_live"
LOG = ROOT / "output" / "supply_live" / "fetch_log.csv"
UA = {"User-Agent": "ft2-supply/1", "Accept": "application/json"}
CG = "https://api.coingecko.com/api/v3/coins/markets?vs_currency=usd&order=market_cap_desc&per_page=250&page={p}"
SOURCES = {   # name → (urls, seconds between requests, the fewest rows a page may hold)
    "coinpaprika": (["https://api.coinpaprika.com/v1/tickers"], 0.0, 1000),
    "coingecko": ([CG.format(p=p) for p in range(1, 9)], float(os.environ.get("FT2_SUPPLY_PAUSE", 15)), 100),
}
WAIT_429 = float(os.environ.get("FT2_SUPPLY_WAIT", 60))


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def get(url: str) -> bytes:
    """One page; a throttle (429) waits and tries again, four times; any other failure is tried three times."""
    err = None
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            err = e
            if e.code != 429 and i >= 2:
                break
            time.sleep(WAIT_429 * (i + 1) if e.code == 429 else 20)
        except Exception as e:                                   # noqa: BLE001
            err = e
            if i >= 2:
                break
            time.sleep(20)
    raise RuntimeError(f"{url}: {err!r}")


def record(name: str, t0: dt.datetime, fetch=get) -> tuple[str, int, str, int]:
    """Every page of one source, checked (a JSON list of enough rows), then written at once: (file, raw bytes, md5, coins)."""
    urls, pause, least = SOURCES[name]
    dest = RAW / f"{name}_{t0:%Y%m%dT%H%M}Z.jsonl.gz"
    if dest.exists():
        raise FileExistsError(f"{dest.name} exists — kept")
    pages, h, n, coins = [], hashlib.md5(), 0, 0
    for k, u in enumerate(urls):
        if k:
            time.sleep(pause)
        body = fetch(u)
        rows = json.loads(body)
        if not isinstance(rows, list) or len(rows) < least:
            raise RuntimeError(f"page {k + 1}: {len(rows) if isinstance(rows, list) else type(rows).__name__} rows, fewer than {least}")
        h.update(body); n += len(body); coins += len(rows)
        pages.append(body.strip() if b"\n" not in body.strip() else json.dumps(rows, separators=(",", ":")).encode())
    part = dest.with_suffix(".part")
    with gzip.open(part, "wb", compresslevel=6) as g:
        g.write(b"\n".join(pages) + b"\n")
    part.replace(dest)
    return dest.name, n, h.hexdigest(), coins


def main(fetch=get) -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if not LOG.exists():
        LOG.write_text("started_utc,done_utc,source,file,raw_bytes,raw_md5,coins,status\n")
    t0, bad = now(), 0
    for name in SOURCES:
        try:
            f, n, md5, coins = record(name, t0, fetch)
            row = f"{f},{n},{md5},{coins},ok"
            print(f"saved {f}: {coins} coins, {n} bytes")
        except Exception as e:                                   # noqa: BLE001
            bad += 1
            row = f",0,,0,error: {repr(e)[:160].replace(',', ';')}"
            print(f"FAILED {name}: {e!r}", file=sys.stderr)
        with LOG.open("a") as g:
            g.write(f"{t0:%Y-%m-%d %H:%M:%S},{now():%Y-%m-%d %H:%M:%S},{name},{row}\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
