"""X27 (NEXT_TRAINING_PLAN §2): Bybit's 5-minute open-interest history, as one parquet.

Two jobs, both CPU, both in the `ml_analysis` image (scripts/m3.sh), no torch, no DB:

  build  — the per-pair CSVs `scripts/bybit_oi_fetch.py fetch` wrote on the collector VM
           (`ts_ms,open_interest`) into ONE parquet (symbol, ts, open_interest), ts = the
           row's own stamp (UTC), de-duplicated on (symbol, ts), renamed to carry the first
           8 hex of its sha256 — the file's identity, every run's `meta["bybit_oi"]`.

  check  — prerequisite 2: per pair, the gap scan and the registration's all-or-nothing
           inclusion rule (`data.db.bybit_inclusion`, the SAME function the loader runs)
           against Binance's archive series (shifted +5 min, as the recipe reads it), and
           beside it, described only: the median Bybit ÷ Binance ratio by year and the share
           of 5-minute steps on which the two venues' changes disagree in sign.

The loader decides inclusion on the series it actually returns (archive + collector, from
the pair's first candle); this check uses the archive alone, whose range contains it. A
pair on the edge of either tolerance is flagged BORDERLINE so the table and the run cannot
disagree unnoticed (a disagreement voids the run — acceptance, prerequisite 4).
"""
from __future__ import annotations

import glob
import hashlib
import os

import numpy as np
import pandas as pd

from data import db

SHIFT = pd.Timedelta(minutes=5)
MIN_INCLUDED = 9


def build(csv_dir: str, out: str) -> str:
    frames = []
    for path in sorted(glob.glob(os.path.join(csv_dir, "*.csv"))):
        sym = os.path.splitext(os.path.basename(path))[0]
        if not os.path.exists(os.path.join(csv_dir, f"{sym}.done")):
            raise SystemExit(f"{sym}: no .done marker — the fetch did not finish this pair")
        d = pd.read_csv(path)
        d = d.drop_duplicates("ts_ms").sort_values("ts_ms")
        frames.append(pd.DataFrame({"symbol": sym,
                                    "ts": pd.to_datetime(d["ts_ms"], unit="ms", utc=True),
                                    "open_interest": d["open_interest"].astype(np.float64)}))
        f = frames[-1]
        print(f"  {sym:13s} {len(f):>8,} rows  " + ("—" if f.empty else
              f"{f['ts'].iloc[0]:%Y-%m-%d %H:%M} -> {f['ts'].iloc[-1]:%Y-%m-%d %H:%M}"))
    if not frames:
        raise SystemExit(f"no CSVs under {csv_dir}")
    df = pd.concat(frames, ignore_index=True).sort_values(["symbol", "ts"]).reset_index(drop=True)
    # A zero is a true value only while the contract has not traded yet (1000PEPE's listing
    # row, 2023-05-03 11:25): such leading zeros are kept as fetched and printed. A zero or
    # a negative after the pair's first positive row, or a missing value anywhere, is a
    # broken fetch — refused, with the pair and the stamp.
    oi = df["open_interest"]
    if oi.isna().any() or (oi < 0).any():
        bad = df[oi.isna() | (oi < 0)].iloc[0]
        raise SystemExit(f"negative or missing open interest in the fetch: {bad['symbol']} at {bad['ts']}")
    started = (oi > 0).groupby(df["symbol"]).cummax()
    if ((oi == 0) & started).any():
        bad = df[(oi == 0) & started].iloc[0]
        raise SystemExit(f"zero open interest after the pair's first positive row: {bad['symbol']} at {bad['ts']}")
    for sym, n in df[oi == 0].groupby("symbol").size().items():
        first = df[(df["symbol"] == sym) & (oi > 0)]["ts"].iloc[0]
        print(f"  {sym}: {n} leading zero row(s) kept as fetched (the contract's listing); first positive row {first:%Y-%m-%d %H:%M}")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    df.to_parquet(out, index=False)
    sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
    final = f"{os.path.splitext(out)[0]}_{sha[:8]}.parquet"
    os.replace(out, final)
    print(f"Bybit OI: {len(df):,} rows, {df['symbol'].nunique()} pairs -> {final}\n  sha256 {sha}")
    return final


def check(parquet: str, archive: str) -> int:
    by = pd.read_parquet(parquet)
    by["ts"] = pd.to_datetime(by["ts"], utc=True) + SHIFT            # the moment a row is known
    ar = pd.read_parquet(archive, columns=["symbol", "ts", "open_interest"])
    ar["ts"] = pd.to_datetime(ar["ts"], utc=True) + SHIFT            # ARCHIVE_OI_SHIFT_MIN=5
    print(f"X27 prerequisite 2 — gap scan and inclusion, {os.path.basename(parquet)} against "
          f"{os.path.basename(archive)} (both known 5 minutes after their stamp)")
    print(f"  rule: first Bybit row at or before Binance's first; missing <= {db.BYBIT_MAX_MISSING:.1%}; "
          f"longest gap <= {db.BYBIT_MAX_GAP_H:g} h; fewer than {MIN_INCLUDED} included -> no launch\n")
    included, rows = 0, []
    for sym in sorted(ar["symbol"].unique()):
        a = ar[ar["symbol"] == sym].sort_values("ts")
        b = by[by["symbol"] == sym].sort_values("ts")
        known, t = db._ns(b["ts"]), db._ns(a["ts"])
        ok, reason, st = db.bybit_inclusion(known, int(t[0]), int(t[-1]))
        included += ok
        edge = ok and (st["missing"] > 0.5 * db.BYBIT_MAX_MISSING or st["longest_gap_h"] > 0.5 * db.BYBIT_MAX_GAP_H)
        lead_d = (t[0] - known[0]) / 8.64e13 if len(known) else float("nan")
        print(f"  {sym:13s} Binance from {a['ts'].iloc[0]:%Y-%m-%d %H:%M}  Bybit from "
              f"{'—' if b.empty else format(b['ts'].iloc[0], '%Y-%m-%d %H:%M')} (lead {lead_d:+8.1f} d)  "
              f"missing {st['missing']:.3%}  longest gap {st['longest_gap_h']:6.1f} h  "
              f"{'INCLUDED' if ok else 'EXCLUDED — ' + reason}{'  BORDERLINE' if edge else ''}")
        # Described only: the two venues side by side on Binance's own stamps.
        if len(known):
            idx = np.searchsorted(known, t, side="right") - 1
            m = idx >= 0
            ratio = b["open_interest"].to_numpy()[idx[m]] / a["open_interest"].to_numpy()[m]
            yr = a["ts"].dt.year.to_numpy()[m]
            da = np.diff(a["open_interest"].to_numpy()[m])
            dbv = np.diff(b["open_interest"].to_numpy()[idx[m]])
            both = (da != 0) & (dbv != 0)
            rows.append((sym, {int(y): float(np.median(ratio[yr == y])) for y in np.unique(yr)},
                         float((np.sign(da[both]) != np.sign(dbv[both])).mean()) if both.any() else float("nan")))
    print("\n  described, no verdict — median Bybit ÷ Binance by year, and the share of 5-minute steps "
          "on which the two venues' changes disagree in sign:")
    for sym, med, dis in rows:
        print(f"  {sym:13s} " + "  ".join(f"{y}: {v:5.2f}" for y, v in med.items()) + f"   sign disagreement {dis:.1%}")
    verdict = "LAUNCHABLE" if included >= MIN_INCLUDED else "NO LAUNCH — the list goes to Vadim"
    print(f"\n  included {included} of {ar['symbol'].nunique()} -> {verdict}")
    return 0 if included >= MIN_INCLUDED else 2


def add_parser(sub) -> None:
    ap = sub.add_parser("bybitoi", help="X27: Bybit's open-interest parquet — build | check")
    s = ap.add_subparsers(dest="bybitoi_cmd", required=True)
    b = s.add_parser("build", help="per-pair CSVs from scripts/bybit_oi_fetch.py -> one sha-named parquet")
    b.add_argument("--csv-dir", default="output/bybit/csv")
    b.add_argument("--out", default="output/archive/bybit_oi_5m.parquet")
    c = s.add_parser("check", help="the gap scan and the inclusion table (prerequisite 2)")
    c.add_argument("--parquet", required=True)
    c.add_argument("--archive", default="output/archive/metrics_um_5m_83c85bd7.parquet")
    ap.set_defaults(fn=_main)


def _main(args) -> int:
    if args.bybitoi_cmd == "build":
        build(args.csv_dir, args.out)
        return 0
    return check(args.parquet, args.archive)
