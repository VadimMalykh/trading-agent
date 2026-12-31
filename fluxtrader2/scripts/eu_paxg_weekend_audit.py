"""Decision EU (PLAN P8 (cccxiv); Vadim's "gold", 2026-12-31): GOLD'S WEEKEND through the gold token PAXG — a LABEL-FREE AUDIT with
a kill rule. No registration, no gate on a return, no fold spent, no ledger row. Nothing after a weekend's entry minute is read.

The question: the gold market shuts Friday 17:00 New York and reopens Sunday 18:00 New York; the gold token PAXGUSDT trades through
the closure on this exchange, priced by the weekend crowd alone (R109's sentence with one asset). Before any rule is drafted: how BIG is
the token's move inside the closure, and how many dollars trade there? If the moves are small or the market is empty there is nothing
to fade and the line closes here.

What it reads: the archive's monthly 1h klines of SPOT PAXGUSDT (listed from 2020-08), months to 2026-08, into a root of its own
(`data/raw/external/eu_paxg/`). Of every file only the rows inside a weekend's window are parsed (below); every other row - each bar
from the entry minute to the next Friday 16:00 New York - is skipped unparsed. Described beside it, no rule on it: the same windows of the
PERPETUAL PAXGUSDT (USDⓈ-M, from 2025-03), the form with a short side.

Seen before this text: the archive's listing of the files' NAMES (2026-12-31, from the serve host); R109's described commodity row
(-8.7 / -23.8 bps on 95 cells of this exchange's commodity perpetuals, 2026). NOT seen: any PAXG, XAUT or XAU price, in any number.

Fixed here BEFORE it runs (committed first):
  weekend     every Friday from 2020-08-01 whose Sunday falls in a month to 2026-08. T0 = Friday 17:00 New York. T1 = the reopening
              (Sunday 18:00 New York) - 2 h (R109's lead) = Sunday 16:00 New York - the entry minute of a later rule. Clocks by the
              tz database (daylight saving in it). Holidays are NOT treated: a Friday or Monday holiday makes the true closure longer
              than the window, never shorter.
  window      the 1h bars that OPEN in [T0 - 1 h, T1): the last bar is the one that closes at T1. Nothing that opens at or after T1.
  move        m = 10,000 x ln(close of the bar closing at T1 / close of the bar closing at T0), bps.
  dollars     closure = the quote volume of the bars opening in [T0, T1); last hour = that of the bar closing at T1 (the hour BEFORE
              the entry - the entry bar itself is after the minute and is not read, its volume included).
  enters      a weekend with both end bars present and traded (volume > 0) and at most 4 of the window's bars missing.
  rows        by calendar year and by half (A: T0 in 2020-08 ... 2023-08; B: 2023-09 ... 2026-08): weekends, entered, the move's mean,
              standard deviation, median |m|, 90th percentile |m|, the shares at |m| >= 25 / 50 / 100 bps, the closure's and the last
              hour's dollars (median, 10th percentile). The perpetual: the same rows, and against spot on the common weekends the
              correlation of the two moves and the median |difference|.
  the word    DEAD if half A has fewer than 40 entered weekends with |m| >= 50 bps, OR half A's median last hour is under 100,000
              USDT. Otherwise NOT DEAD: a registration ("R132") may be DRAFTED for Vadim's word - half A first, half B only on a
              clear. (50 bps: about four times a taker's round trip on the perpetual, 12 ... 14 bps; 40: a quarter of the half's
              ~ 160 weekends, the least a per-weekend t could stand on; 100,000: ten of R109's 10,000 USDT positions in the hour.)
              Marks of mine: 50 bps, 40, 100,000, the split. None is moved after the run.

  python3 scripts/eu_paxg_weekend_audit.py <root> <out dir>     (a host that reaches data.binance.vision - not the laptop; stdlib only)
  python3 scripts/eu_paxg_weekend_audit.py --selftest
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import statistics as st
import sys
import time
import urllib.request
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BASE = "https://data.binance.vision/"
SPOT = "data/spot/monthly/klines/PAXGUSDT/1h/"
PERP = "data/futures/um/monthly/klines/PAXGUSDT/1h/"
NY = ZoneInfo("America/New_York")
FIRST_DAY = date(2020, 8, 1)
LAST_MONTH = "2026-08"
HALF_A_LAST = "2023-08"
LEAD_H = 2
MAX_MISSING = 4
MOVE_BPS, MIN_BIG, MIN_HOUR_USD = 50.0, 40, 100_000.0
HOUR_MS = 3_600_000


def _get(url: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=60) as r:
                return r.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))
    raise RuntimeError(url)


def _keys(prefix: str) -> list[str]:
    out, marker = [], ""
    while True:
        x = _get(f"{S3}?delimiter=/&prefix={prefix}" + (f"&marker={marker}" if marker else "")).decode()
        got = re.findall(r"<Key>([^<]+)</Key>", x)
        out += got
        if "<IsTruncated>true</IsTruncated>" not in x:
            return out
        nm = re.search(r"<NextMarker>([^<]+)</NextMarker>", x)
        marker = nm.group(1) if nm else got[-1]


def _hour(t: datetime) -> int:
    s = int(t.timestamp())
    assert s % 3600 == 0, t
    return s // 3600


def _utc(h: int) -> datetime:
    return datetime.fromtimestamp(h * 3600, timezone.utc)


def weekends(first: date = FIRST_DAY, last_month: str = LAST_MONTH) -> list[tuple[int, int]]:
    """(T0, T1) as UTC epoch hours: Friday 17:00 New York, Sunday 18:00 New York - LEAD_H."""
    d = first
    while d.weekday() != 4:
        d += timedelta(days=1)
    out = []
    while True:
        s = d + timedelta(days=2)
        t0 = _hour(datetime(d.year, d.month, d.day, 17, tzinfo=NY))
        t1 = _hour(datetime(s.year, s.month, s.day, 18 - LEAD_H, tzinfo=NY))
        if _utc(t1).strftime("%Y-%m") > last_month:
            return out
        out.append((t0, t1))
        d += timedelta(days=7)


def keep_hours(wk: list[tuple[int, int]]) -> set[int]:
    return {h for t0, t1 in wk for h in range(t0 - 1, t1)}


def read_zip(raw: bytes, keep: set[int]) -> dict[int, tuple[float, float]]:
    """{open hour: (close, quote volume)} of the rows whose open hour is in `keep`. No other row's price is parsed."""
    z = zipfile.ZipFile(io.BytesIO(raw))
    out = {}
    for row in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), "utf-8")):
        if not row or not row[0].strip().isdigit():
            continue                                   # a header line
        ts = int(row[0])
        if ts >= 10 ** 15:
            ts //= 1000                                # spot files are in microseconds from 2025-01
        if ts % HOUR_MS or ts // HOUR_MS not in keep:
            continue                                   # outside every window: skipped unparsed
        out[ts // HOUR_MS] = (float(row[4]), float(row[7]))
    return out


def fetch(prefix: str, root: Path, keep: set[int]) -> tuple[dict[int, tuple[float, float]], dict]:
    keys = sorted(k for k in _keys(prefix) if k.endswith(".zip") and k[-11:-4] <= LAST_MONTH)
    bars: dict[int, tuple[float, float]] = {}
    sub = root / ("perp" if "futures" in prefix else "spot")
    sub.mkdir(parents=True, exist_ok=True)
    nbytes = 0
    for k in keys:
        f = sub / Path(k).name
        if not f.exists():
            raw = _get(BASE + k)
            want = _get(BASE + k + ".CHECKSUM").decode().split()[0]
            assert hashlib.sha256(raw).hexdigest() == want, k
            f.write_bytes(raw)
        raw = f.read_bytes()
        nbytes += len(raw)
        bars.update(read_zip(raw, keep))
    assert all(h in keep for h in bars)
    return bars, {"files": len(keys), "first": keys[0][-11:-4] if keys else None, "last": keys[-1][-11:-4] if keys else None,
                  "bytes": nbytes, "bars_kept": len(bars)}


def cells(wk: list[tuple[int, int]], bars: dict[int, tuple[float, float]]) -> list[dict]:
    out = []
    for t0, t1 in wk:
        need = range(t0 - 1, t1)
        have = sum(h in bars for h in need)
        a, b = bars.get(t0 - 1), bars.get(t1 - 1)
        ok = bool(a and b and a[1] > 0 and b[1] > 0 and len(need) - have <= MAX_MISSING)
        c = {"t0": _utc(t0).strftime("%Y-%m-%d %H:%M"), "t1": _utc(t1).strftime("%Y-%m-%d %H:%M"), "bars": have, "of": len(need),
             "enters": ok, "p0": None, "p1": None, "move_bps": None, "closure_usd": None, "last_hour_usd": None}
        if ok:
            c.update(p0=a[0], p1=b[0], move_bps=1e4 * math.log(b[0] / a[0]),
                     closure_usd=sum(bars[h][1] for h in range(t0, t1) if h in bars), last_hour_usd=b[1])
        out.append(c)
    return out


def _q(v: list[float], q: float) -> float:
    s = sorted(v)
    i = q * (len(s) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def stats(cs: list[dict]) -> dict:
    e = [c for c in cs if c["enters"]]
    out = {"weekends": len(cs), "entered": len(e)}
    if len(e) < 2:
        return out
    m = [c["move_bps"] for c in e]
    am = [abs(x) for x in m]
    out.update(mean_bps=round(st.fmean(m), 1), sd_bps=round(st.stdev(m), 1), median_abs_bps=round(st.median(am), 1),
               p90_abs_bps=round(_q(am, 0.9), 1),
               share_ge_25=round(sum(x >= 25 for x in am) / len(e), 2), share_ge_50=round(sum(x >= 50 for x in am) / len(e), 2),
               share_ge_100=round(sum(x >= 100 for x in am) / len(e), 2), n_ge_50=sum(x >= MOVE_BPS for x in am),
               closure_usd_median=round(st.median(c["closure_usd"] for c in e)), closure_usd_p10=round(_q([c["closure_usd"] for c in e], 0.1)),
               last_hour_usd_median=round(st.median(c["last_hour_usd"] for c in e)),
               last_hour_usd_p10=round(_q([c["last_hour_usd"] for c in e], 0.1)))
    return out


def table(cs: list[dict]) -> dict:
    out = {"all": stats(cs), "half_A": stats([c for c in cs if c["t0"][:7] <= HALF_A_LAST]),
           "half_B": stats([c for c in cs if c["t0"][:7] > HALF_A_LAST])}
    for y in sorted({c["t0"][:4] for c in cs}):
        out[y] = stats([c for c in cs if c["t0"][:4] == y])
    return out


def word(half_a: dict) -> str:
    dead = half_a.get("n_ge_50", 0) < MIN_BIG or half_a.get("last_hour_usd_median", 0) < MIN_HOUR_USD
    return "DEAD" if dead else "NOT DEAD"


def against(spot: list[dict], perp: list[dict]) -> dict:
    p = {c["t0"]: c for c in perp if c["enters"]}
    xy = [(c["move_bps"], p[c["t0"]]["move_bps"]) for c in spot if c["enters"] and c["t0"] in p]
    if len(xy) < 3:
        return {"common": len(xy)}
    mx, my = st.fmean(x for x, _ in xy), st.fmean(y for _, y in xy)
    sxy = sum((x - mx) * (y - my) for x, y in xy)
    sx, sy = sum((x - mx) ** 2 for x, _ in xy) ** 0.5, sum((y - my) ** 2 for _, y in xy) ** 0.5
    return {"common": len(xy), "corr": round(sxy / (sx * sy), 3) if sx > 0 and sy > 0 else None,
            "median_abs_diff_bps": round(st.median(abs(x - y) for x, y in xy), 1)}


def _zip(rows: list[list]) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("x.csv", "\n".join(",".join(str(v) for v in r) for r in rows))
    return b.getvalue()


def selftest() -> None:
    wk = weekends()
    assert len(wk) == 317 and _utc(wk[0][0]).strftime("%Y-%m-%d %H") == "2020-08-07 21" and _utc(wk[-1][1]).strftime("%Y-%m-%d %H") == "2026-08-30 20", (len(wk), wk[0], wk[-1])
    by = {_utc(t0).strftime("%Y-%m-%d"): (t0, t1) for t0, t1 in wk}
    t0, t1 = by["2021-03-12"]                              # clocks go forward on the Sunday: Friday 22:00 UTC -> Sunday 20:00 UTC
    assert _utc(t0).hour == 22 and _utc(t1).hour == 20 and t1 - t0 == 46
    t0, t1 = by["2021-11-05"]                              # clocks go back: 21:00 UTC -> 21:00 UTC
    assert _utc(t0).hour == 21 and _utc(t1).hour == 21 and t1 - t0 == 48
    t0, t1 = by["2021-06-04"]
    assert t1 - t0 == 47 and len(range(t0 - 1, t1)) == 48
    keep = keep_hours([(t0, t1)])
    assert t1 not in keep and t0 - 1 in keep and t1 - 1 in keep and t0 - 2 not in keep
    up = 100.0 * math.exp(0.006)
    rows = [["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume"]]
    for h in range(t0 - 3, t1 + 3):
        px = 100.0 if h < t0 else up if h < t1 else 1000.0  # a wild price from the entry minute on: must never be parsed
        ts = h * HOUR_MS * (1000 if h % 2 else 1)          # half the rows in microseconds
        rows.append([ts, px, px, px, px, 2, ts + HOUR_MS - 1, 200_000.0 if h == t1 - 1 else 1_000.0])
    bars = read_zip(_zip(rows), keep)
    assert set(bars) == keep and max(v[0] for v in bars.values()) < 101, len(bars)
    c = cells([(t0, t1)], bars)[0]
    assert c["enters"] and c["bars"] == 48 and abs(c["move_bps"] - 60.0) < 1e-9 and c["last_hour_usd"] == 200_000.0 and c["closure_usd"] == 46 * 1_000.0 + 200_000.0, c
    for h in list(range(t0 + 5, t0 + 10)):
        bars.pop(h)
    assert not cells([(t0, t1)], bars)[0]["enters"]         # five bars missing: over the four allowed
    mk = lambda n_big, n_small, usd: [{"t0": "2021-01-01 22:00", "enters": True, "move_bps": (60.0 if i < n_big else 10.0) * (-1) ** i,
                                       "closure_usd": 1e6, "last_hour_usd": usd} for i in range(n_big + n_small)]
    assert word(stats(mk(40, 60, 200_000.0))) == "NOT DEAD"
    assert word(stats(mk(39, 61, 200_000.0))) == "DEAD"
    assert word(stats(mk(60, 40, 99_999.0))) == "DEAD"
    assert word(stats([])) == "DEAD"
    s = stats(mk(40, 60, 200_000.0))
    assert s["n_ge_50"] == 40 and s["share_ge_25"] == 0.4 and s["median_abs_bps"] == 10.0, s
    sp = [{"t0": f"w{i}", "enters": i != 9, "move_bps": float(i * i)} for i in range(10)]
    pp = [{"t0": f"w{i}", "enters": True, "move_bps": float(i * i) + 2.0} for i in range(3, 12)]
    a = against(sp, pp)                                    # the join is by weekend: w3 ... w8 entered on both
    assert a == {"common": 6, "corr": 1.0, "median_abs_diff_bps": 2.0}, a
    print("selftest PASS")


def main(root: Path, out: Path) -> None:
    wk = weekends()
    keep = keep_hours(wk)
    last_t1 = max(t1 for _, t1 in wk)
    assert max(keep) < last_t1 and _utc(last_t1).strftime("%Y-%m") <= LAST_MONTH
    print(f"EU gold weekend audit: {len(wk)} weekends, {_utc(wk[0][0]):%Y-%m-%d %H:%M} ... {_utc(last_t1):%Y-%m-%d %H:%M} UTC; "
          f"{len(keep)} window hours", flush=True)
    sb, sf = fetch(SPOT, root, keep)
    pb, pf = fetch(PERP, root, keep)
    print(f"  spot files {sf}\n  perp files {pf}", flush=True)
    sc, pc = cells(wk, sb), cells(wk, pb)
    for c in sc + pc:
        assert c["t1"][:7] <= LAST_MONTH
    stab, ptab = table(sc), table([c for c in pc if c["bars"] > 0])
    w = word(stab["half_A"])
    res = {"rule": {"move_bps": MOVE_BPS, "min_big": MIN_BIG, "min_last_hour_usd": MIN_HOUR_USD, "half_A_last": HALF_A_LAST,
                    "lead_h": LEAD_H, "max_missing": MAX_MISSING, "last_month": LAST_MONTH},
           "files": {"spot": sf, "perp": pf}, "spot": stab, "perp": ptab, "perp_against_spot": against(sc, pc), "word": w}
    out.mkdir(parents=True, exist_ok=True)
    (out / "eu_paxg_weekend_audit.json").write_text(json.dumps(res, indent=1))
    with open(out / "eu_paxg_weekends.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["market"] + list(sc[0]))
        wr.writeheader()
        for name, cs in (("spot", sc), ("perp", pc)):
            for c in cs:
                if name == "spot" or c["bars"] > 0:
                    wr.writerow({"market": name, **c})
    for name, tab in (("spot", stab), ("perp", ptab)):
        print(f"\n{name}:")
        for k, v in tab.items():
            print(f"  {k:<7} {v}")
    print(f"\nperp against spot: {res['perp_against_spot']}")
    a = stab["half_A"]
    print(f"\nhalf A: {a.get('n_ge_50')} weekends at |m| >= {MOVE_BPS:g} bps (needs {MIN_BIG}); median last hour "
          f"{a.get('last_hour_usd_median')} USDT (needs {MIN_HOUR_USD:,.0f})\nWORD: {w}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
