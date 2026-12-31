"""Decision EU (PLAN P8; Vadim's "brainstorm", 2026-12-30): the FUNDING GAP between a coin's USDT-margined and USDC-margined perpetual
on this exchange — a DESCRIBED count in AA5's kind. No registration, no gate on a return, no fold spent, no ledger row.

The question: both contracts follow the same coin and sit in one futures wallet, so a position long one and short the other carries no
price risk and little margin; what it earns is the difference of the two funding rates. AA5 / AG1 closed the SPOT-hedged carry (3-4 % a
year on full capital, "not a product"); this pair was never counted ("USDC twins" is one recorded line, DW (ccx) (d): a fee lever).

What it reads: the archive's monthly `fundingRate` files (calc_time, funding_interval_hours, last_funding_rate) of every USDC-margined
perpetual and its USDT twin, months to 2026-08 (nothing of 2026-09 on: F6's days are not asked for). No price, bar, premium or volume.

Fixed here BEFORE it runs (committed first):
  pair        a symbol ending USDC under the archive's fundingRate listing whose name with USDT in its place is listed too.
  day         a UTC day's funding = the sum of that day's settlements (the twins may settle at different intervals); a day counts for a
              pair when both have at least one settlement on it.
  gap         g = funding(USDT twin) - funding(USDC twin), a day; +g is what a SHORT of the USDT contract hedged by a LONG of the USDC
              contract receives. Annualised x 365, in % of one leg's notional.
  rows        per pair: days, each leg's mean, the gap's mean, its t by month, the share of months above zero, by calendar year.
  the trade   "follow": each month the side is the sign of the PREVIOUS month's mean gap (known when the month begins), held the month;
              its gap that month, pooled over pair-months, gross - for all pairs, for a previous |gap| of at least 2 and of at least 5 %
              a year, and for the months before / from 2025-07-01.
  the word    NOT DEAD only if the "follow" row at |previous gap| >= 2 % a year earns at least 4 % a year gross, on at least 60
              pair-months, and is positive in both halves; otherwise DEAD, recorded and closed. (4 %: under it a five-fold margin still
              gives AA5's kind of number; fees - four taker legs, about 18 bps a turn - are not in the row and are said beside it.)
              Marks of mine: 2 %, 4 %, 60, the split date.

  python3 scripts/eu_usdc_funding_spread.py <work dir>      (a host that reaches data.binance.vision - not the laptop; stdlib only)
  python3 scripts/eu_usdc_funding_spread.py --selftest
"""
from __future__ import annotations

import csv
import io
import json
import re
import statistics as st
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BASE = "https://data.binance.vision/"
PREFIX = "data/futures/um/monthly/fundingRate/"
LAST_MONTH = "2026-08"
SPLIT = "2025-07"
MIN_PREV = (0.0, 2.0, 5.0)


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


def _list(prefix: str, what: str) -> list[str]:
    """`what` = 'Prefix' (sub-folders) or 'Key' (files) under `prefix`, every page."""
    out, marker = [], ""
    while True:
        x = _get(f"{S3}?delimiter=/&prefix={prefix}" + (f"&marker={marker}" if marker else "")).decode()
        tag = "CommonPrefixes><Prefix" if what == "Prefix" else "Key"
        got = re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", x) if what == "Prefix" else re.findall(r"<Key>([^<]+)</Key>", x)
        out += got
        if "<IsTruncated>true</IsTruncated>" not in x:
            return out
        nm = re.search(r"<NextMarker>([^<]+)</NextMarker>", x)
        marker = nm.group(1) if nm else got[-1]


def daily(rows: list[tuple[int, float]]) -> dict[str, float]:
    d: dict[str, float] = defaultdict(float)
    for ms, rate in rows:
        d[datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d")] += rate
    return dict(d)


def read_zip(raw: bytes) -> list[tuple[int, float]]:
    z = zipfile.ZipFile(io.BytesIO(raw))
    out = []
    for row in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), "utf-8")):
        if not row or not row[0].strip().isdigit():
            continue                                   # the header line
        out.append((int(row[0]), float(row[-1])))
    return out


def fetch_symbol(sym: str, work: Path) -> dict[str, float]:
    keys = [k for k in _list(f"{PREFIX}{sym}/", "Key") if k.endswith(".zip")]
    rows: list[tuple[int, float]] = []
    for k in sorted(keys):
        month = k[-11:-4]
        if month > LAST_MONTH:
            continue                                   # nothing of 2026-09 on is asked for
        f = work / "raw" / Path(k).name
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(_get(BASE + k))
        rows += read_zip(f.read_bytes())
    assert all(datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m") <= LAST_MONTH for ms, _ in rows[-3:]), sym
    return daily(rows)


def ann(x: float) -> float:
    return 100.0 * 365.0 * x


def pair_rows(a: dict[str, float], b: dict[str, float]) -> dict:
    """a = the USDT twin's daily funding, b = the USDC twin's; the gap by month and by year."""
    days = sorted(set(a) & set(b))
    g = {d: a[d] - b[d] for d in days}
    bym: dict[str, list[float]] = defaultdict(list)
    for d in days:
        bym[d[:7]].append(g[d])
    mm = {m: st.fmean(v) for m, v in bym.items() if len(v) >= 20}          # a month needs twenty days
    months = sorted(mm)
    t = (st.fmean(mm.values()) / (st.stdev(mm.values()) / len(mm) ** 0.5)) if len(mm) >= 6 and st.stdev(mm.values()) > 0 else None
    by_year = {y: round(ann(st.fmean([g[d] for d in days if d[:4] == y])), 2) for y in sorted({d[:4] for d in days})}
    return {"days": len(days), "first": days[0] if days else None, "last": days[-1] if days else None,
            "usdt_pct_yr": round(ann(st.fmean(a[d] for d in days)), 2) if days else None,
            "usdc_pct_yr": round(ann(st.fmean(b[d] for d in days)), 2) if days else None,
            "gap_pct_yr": round(ann(st.fmean(g.values())), 2) if days else None,
            "months": len(mm), "t_by_month": None if t is None else round(t, 2),
            "share_months_pos": round(sum(v > 0 for v in mm.values()) / len(mm), 2) if mm else None,
            "by_year": by_year, "month_gap": {m: mm[m] for m in months}}


def follow(pairs: dict[str, dict]) -> dict:
    """Each month the side = the sign of the previous month's mean gap; that month's gap on that side, pooled over pair-months."""
    cells = []
    for sym, r in pairs.items():
        mg = r["month_gap"]
        ms = sorted(mg)
        for p, m in zip(ms, ms[1:]):
            y, mo = int(p[:4]), int(p[5:])
            nxt = f"{y + (mo == 12)}-{(mo % 12) + 1:02d}"
            if m != nxt or mg[p] == 0:
                continue                                # only consecutive months
            cells.append((sym, m, ann(abs(mg[p])), ann(mg[m]) * (1 if mg[p] > 0 else -1)))
    out = {}
    for lo in MIN_PREV:
        for name, sel in (("all", lambda m: True), (f"before_{SPLIT}", lambda m: m < SPLIT), (f"from_{SPLIT}", lambda m: m >= SPLIT)):
            v = [c[3] for c in cells if c[2] >= lo and sel(c[1])]
            bm: dict[str, list[float]] = defaultdict(list)
            for c in cells:
                if c[2] >= lo and sel(c[1]):
                    bm[c[1]].append(c[3])
            mv = [st.fmean(x) for x in bm.values()]
            out[f"prev>={lo:g}|{name}"] = {"pair_months": len(v), "pairs": len({c[0] for c in cells if c[2] >= lo and sel(c[1])}),
                                          "mean_pct_yr": round(st.fmean(v), 2) if v else None,
                                          "median_pct_yr": round(st.median(v), 2) if v else None,
                                          "share_pos": round(sum(x > 0 for x in v) / len(v), 2) if v else None,
                                          "t_by_month": round(st.fmean(mv) / (st.stdev(mv) / len(mv) ** 0.5), 2) if len(mv) >= 6 and st.stdev(mv) > 0 else None}
    return out


def word(f: dict) -> str:
    a, h1, h2 = f["prev>=2|all"], f[f"prev>=2|before_{SPLIT}"], f[f"prev>=2|from_{SPLIT}"]
    ok = (a["pair_months"] >= 60 and (a["mean_pct_yr"] or 0) >= 4.0 and (h1["mean_pct_yr"] or 0) > 0 and (h2["mean_pct_yr"] or 0) > 0)
    return "NOT DEAD" if ok else "DEAD"


def selftest() -> None:
    days = [f"2025-{m:02d}-{d:02d}" for m in range(1, 13) for d in range(1, 29)]
    a = {d: 0.0003 for d in days}
    b = {d: 0.0001 for d in days}
    r = pair_rows(a, b)
    assert r["days"] == len(days) and abs(r["gap_pct_yr"] - 7.3) < 1e-9 and r["months"] == 12 and r["share_months_pos"] == 1.0, r
    f = follow({"X": r, "Y": pair_rows(b, a)})
    assert f["prev>=2|all"]["pair_months"] == 22 and abs(f["prev>=2|all"]["mean_pct_yr"] - 7.3) < 1e-9, f
    assert word(f) == "DEAD"                               # 22 pair-months: under the sixty
    assert daily([(1735689600000, 0.0001), (1735718400000, 0.0002), (1735776000000, 0.0001)]) == {"2025-01-01": 0.00030000000000000003, "2025-01-02": 0.0001}
    print("selftest PASS")


def main(work: Path) -> None:
    syms = sorted(p.rstrip("/").split("/")[-1] for p in _list(PREFIX, "Prefix"))
    usdc = [s for s in syms if s.endswith("USDC") and s[:-4] + "USDT" in syms]
    print(f"EU funding gap: {len(syms)} symbols listed, {sum(s.endswith('USDC') for s in syms)} end USDC, {len(usdc)} with a USDT twin", flush=True)
    pairs = {}
    for s in usdc:
        a, b = fetch_symbol(s[:-4] + "USDT", work), fetch_symbol(s, work)
        r = pair_rows(a, b)
        if r["days"] >= 60:
            pairs[s] = r
        print(f"  {s:<16} days {r['days']:>4}  USDT {r['usdt_pct_yr']}  USDC {r['usdc_pct_yr']}  gap {r['gap_pct_yr']}  t {r['t_by_month']}  "
              f"months>0 {r['share_months_pos']}  {r['by_year']}", flush=True)
    f = follow(pairs)
    gaps = [r["gap_pct_yr"] for r in pairs.values()]
    summary = {"pairs": len(pairs), "last_month": LAST_MONTH, "gap_pct_yr_median_pair": round(st.median(gaps), 2),
               "gap_pct_yr_min_max": [min(gaps), max(gaps)], "pairs_abs_gap_ge_2": sum(abs(x) >= 2 for x in gaps),
               "pairs_abs_gap_ge_5": sum(abs(x) >= 5 for x in gaps), "follow": f, "word": word(f)}
    for r in pairs.values():
        r["month_gap"] = {m: round(ann(v), 2) for m, v in r["month_gap"].items()}
    (work / "eu_usdc_funding_spread.json").write_text(json.dumps({"summary": summary, "pairs": pairs}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    else:
        main(Path(sys.argv[1]))
