#!/usr/bin/env python3
"""X27 (NEXT_TRAINING_PLAN §2) — Bybit's 5-minute open-interest history, fetched on the
collector VM with the standard library only (no install, no container, no database).

  python3 bybit_oi_fetch.py fetch --out ~/bybit_oi [--start 2022-08-01 --end 2026-09-13]
      one CSV per pair, `<out>/<SYMBOL>.csv` with rows `ts_ms,open_interest`, ascending,
      de-duplicated; `<out>/<SYMBOL>.done` marks a finished pair so a re-run resumes.
  python3 bybit_oi_fetch.py units
      the registration's live unit check, per pair (prerequisite 3).
  python3 bybit_oi_fetch.py stamp
      the newest history rows beside the wall clock and the ticker — recorded, decides nothing.

Endpoint: /v5/market/open-interest, category=linear, intervalTime=5min, at most 200 rows a
call, so the range is walked in 12-hour windows (144 stamps). Rows before a pair's listing
are skipped a week at a time and the skipped week is then walked window by window, so the
first row found is the first row there is. The parquet, the gap scan and the inclusion
table are built from these CSVs by `m3 bybitoi build | check` on the laptop.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

API = "https://api.bybit.com"
PAIRS = ["1000PEPEUSDT", "ADAUSDT", "AVAXUSDT", "BTCUSDT", "DOGEUSDT", "ETHUSDT",
         "HYPEUSDT", "LINKUSDT", "SOLUSDT", "WLDUSDT", "XRPUSDT", "ZECUSDT"]
WINDOW_MS = 12 * 3600 * 1000
WEEK_MS = 7 * 24 * 3600 * 1000
STEP_MS = 5 * 60 * 1000


def _get(path, params, tries=8):
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    wait = 1.0
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=20) as r:
                body = json.loads(r.read().decode())
            if body.get("retCode") == 0:
                return body["result"]
            err = f"retCode {body.get('retCode')} {body.get('retMsg')}"
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as e:
            err = repr(e)
        if k == tries - 1:
            raise RuntimeError(f"{url}: {err}")
        time.sleep(wait)
        wait = min(wait * 2, 30.0)


def _window(sym, lo_ms):
    """Rows stamped in [lo_ms, lo_ms + 12 h), ascending: [(ts_ms, open_interest_str)]."""
    res = _get("/v5/market/open-interest",
               {"category": "linear", "symbol": sym, "intervalTime": "5min",
                "startTime": lo_ms, "endTime": lo_ms + WINDOW_MS - 1, "limit": 200})
    rows = [(int(x["timestamp"]), x["openInterest"]) for x in res.get("list", [])]
    if res.get("nextPageCursor") and len(rows) >= 200:
        raise RuntimeError(f"{sym} {lo_ms}: a 12-hour window returned a full page")
    return sorted(r for r in rows if lo_ms <= r[0] < lo_ms + WINDOW_MS)


def _ms(day):
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def fetch_pair(sym, start_ms, end_ms, out):
    path, done = os.path.join(out, f"{sym}.csv"), os.path.join(out, f"{sym}.done")
    if os.path.exists(done):
        return sym, "already done", 0
    seen, calls, n = False, 0, 0
    with open(path, "w") as f:
        f.write("ts_ms,open_interest\n")
        lo = start_ms
        while lo < end_ms:
            rows = _window(sym, lo)
            calls += 1
            if not rows and not seen:
                # Not listed yet: look a week ahead; once a row shows, walk the skipped week.
                ahead = min(lo + WEEK_MS, end_ms - WINDOW_MS)
                if ahead > lo and not _window(sym, ahead):
                    calls += 1
                    lo = ahead + WINDOW_MS
                    continue
                calls += 1
            if rows:
                seen = True
                for ts, oi in rows:
                    f.write(f"{ts},{oi}\n")
                n += len(rows)
            lo += WINDOW_MS
            time.sleep(0.05)
    open(done, "w").write(f"{n} rows, {calls} calls\n")
    return sym, f"{n} rows, {calls} calls", n


def cmd_fetch(a):
    os.makedirs(a.out, exist_ok=True)
    start_ms, end_ms = _ms(a.start), _ms(a.end) + 24 * 3600 * 1000     # the end day inclusive
    pairs = a.pairs.split(",")
    with ThreadPoolExecutor(max_workers=a.threads) as ex:
        for sym, msg, _ in ex.map(lambda s: fetch_pair(s, start_ms, end_ms, a.out), pairs):
            print(f"{sym}: {msg}", flush=True)
    print("FETCH DONE", flush=True)
    return 0


def cmd_units(a):
    """Prerequisite 3: openInterestValue / openInterest within 1 % of the mark price, and the
    history's newest row within 2 % of the ticker's openInterest — per pair."""
    bad = 0
    print(f"unit check at {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC")
    for sym in a.pairs.split(","):
        t = _get("/v5/market/tickers", {"category": "linear", "symbol": sym})["list"][0]
        h = _get("/v5/market/open-interest",
                 {"category": "linear", "symbol": sym, "intervalTime": "5min", "limit": 1})["list"][0]
        oi, val, mark = float(t["openInterest"]), float(t["openInterestValue"]), float(t["markPrice"])
        hist = float(h["openInterest"])
        d_unit, d_hist = abs(val / oi / mark - 1.0), abs(hist / oi - 1.0)
        ok = d_unit < 0.01 and d_hist < 0.02
        bad += not ok
        print(f"  {sym:13s} ticker OI {oi:>16,.1f}  value/OI {val / oi:>12.6g} vs mark {mark:>12.6g} "
              f"({d_unit:.3%})  history newest {hist:>16,.1f} ({d_hist:.3%})  {'PASS' if ok else 'FAIL'}")
    print("UNIT CHECK", "PASS on every pair" if not bad else f"FAIL on {bad} pair(s)")
    return 2 if bad else 0


def cmd_stamp(a):
    for sym in a.pairs.split(",")[:3]:
        now = datetime.now(timezone.utc)
        t = _get("/v5/market/tickers", {"category": "linear", "symbol": sym})["list"][0]
        rows = _get("/v5/market/open-interest",
                    {"category": "linear", "symbol": sym, "intervalTime": "5min", "limit": 3})["list"]
        print(f"{sym}: wall clock {now:%H:%M:%S} UTC, ticker OI {t['openInterest']}")
        for x in rows:
            ts = datetime.fromtimestamp(int(x["timestamp"]) / 1000, timezone.utc)
            print(f"    row stamped {ts:%H:%M:%S}  openInterest {x['openInterest']}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--out", required=True)
    f.add_argument("--start", default="2022-08-01")
    f.add_argument("--end", default="2026-09-13", help="the pinned snapshot's date, inclusive")
    f.add_argument("--threads", type=int, default=6)
    f.set_defaults(fn=cmd_fetch)
    u = sub.add_parser("units")
    u.set_defaults(fn=cmd_units)
    s = sub.add_parser("stamp")
    s.set_defaults(fn=cmd_stamp)
    for p in (f, u, s):
        p.add_argument("--pairs", default=",".join(PAIRS))
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
