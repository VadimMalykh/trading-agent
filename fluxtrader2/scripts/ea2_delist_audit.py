"""Decision EA2's audit, step (b) (2026-12-22): a perpetual about to be delisted — how far from its index does it trade in its last day?

The exchange's rule (read first, `scripts/ea2_delist_rules.py` and the FAQ "Delisting of Futures Contracts", md5 58ff48f7…): positions
are settled at the delisting time T at the average of the price index over the last 30 minutes; new positions are refused from
T − 30 min (T − 60 min in one notice). So a perpetual bought under its index before the refusal is paid the gap by rule, plus the
index's own move — the gap at the entry is the whole of the expected gain.

LABEL-FREE: per contract and horizon h, ONE number — the perpetual's 5m close over the index's 5m close, minus one, at the bar that
ends at T − h — and volumes. No bar that ends after T − h enters the number of horizon h; no return is computed; the index's path to
the settlement is not read. T itself is the notice's stated time, checked against the STAMP of the last 5m bar that traded (volume
only). Rows whose notice was released after T − h − 5 min are out of horizon h (the gap was not tradable on the notice).
Nothing at or after 2026-09-15 is read (asserted).

The rule written in decision EA, unchanged: a median absolute gap under 30 bps at one hour before T → DEAD.

    cd ~/fluxtrader2 && source ~/ft2-venv/bin/activate && PYTHONPATH=. python scripts/ea2_delist_audit.py
→ data/raw/external/binance_delist/indexPriceKlines/<sym>/ (fetched), output/delist/audit_rows.csv, output/delist/audit.json
"""
import io
import json
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from ft2 import archive

RAW = Path("data/raw/external/binance_delist")
OUT = Path("output/delist")
END = pd.Timestamp("2026-09-15", tz="UTC")
BAR = pd.Timedelta(minutes=5)
HORIZONS = {"24h": pd.Timedelta(hours=24), "4h": pd.Timedelta(hours=4), "2h": pd.Timedelta(hours=2), "1h": pd.Timedelta(hours=1),
            "35m": pd.Timedelta(minutes=35), "10m": pd.Timedelta(minutes=10)}
KILL_H, KILL_BPS = "1h", 30.0


def zip_frame(p: Path) -> pd.DataFrame:
    with zipfile.ZipFile(p) as z:
        raw = z.read(z.namelist()[0])
    d = pd.read_csv(io.BytesIO(raw), header=0 if raw[:1].decode("ascii", "replace").isalpha() else None, usecols=[0, 4])
    d.columns = ["open_time", "index"]
    d["open_time"] = pd.to_datetime(d.open_time, unit="ms", utc=True)
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(OUT / "rules.csv")
    r["release"] = pd.to_datetime(r.release, utc=True, format="mixed")
    syms = list(r.symbol)
    c = ds.dataset("data/candles_5m_archive.parquet").to_table(
        columns=["symbol", "open_time", "close", "volume", "quote_volume"],
        filter=ds.field("symbol").isin(syms) & (ds.field("open_time") < END.to_pydatetime())).to_pandas()
    c["symbol"] = c.symbol.astype(str)
    assert c.open_time.max() < END
    C = {s: g.drop_duplicates("open_time").set_index("open_time").sort_index() for s, g in c.groupby("symbol")}
    rows, tot = [], {}
    for x in r.itertuples():
        p = C[x.symbol]
        w = p[(p.index >= x.release - pd.Timedelta(days=1)) & (p.index < x.release + pd.Timedelta(days=16))]
        traded = w[w.volume > 0]
        last_traded_end = traded.index.max() + BAR if len(traded) else pd.NaT
        cands = sorted({pd.Timestamp(t, tz="UTC") for t in str(x.all_times).split(";") if t and t != "nan"})
        stated = pd.Timestamp(x.settle_utc, tz="UTC") if isinstance(x.settle_utc, str) and x.settle_utc else pd.NaT
        # T: the stated time if the notice gave one beside the name; else the notice's time nearest to the last traded bar's end
        near = min(cands, key=lambda t: abs(t - last_traded_end)) if cands and pd.notna(last_traded_end) else pd.NaT
        T = stated if pd.notna(stated) else near
        row = {"symbol": x.symbol, "release": x.release, "T": T, "T_stated": stated, "last_traded_end": last_traded_end,
               "T_minus_last_traded_min": (T - last_traded_end).total_seconds() / 60 if pd.notna(T) and pd.notna(last_traded_end) else np.nan}
        if pd.isna(T) or T >= END:
            rows.append(row)
            continue
        months = sorted({f"{(T - pd.Timedelta(days=1)):%Y-%m}", f"{T:%Y-%m}"})
        a = archive.fetch_monthly("indexPriceKlines", x.symbol, sub="5m", months=months, root=RAW)
        for k in a:
            tot[k] = tot.get(k, 0) + a[k]
        fs = sorted((RAW / "indexPriceKlines" / x.symbol).glob(f"{x.symbol}-5m-*.zip"))
        if not fs:
            row["index_files"] = 0
            rows.append(row)
            continue
        ix = pd.concat([zip_frame(f) for f in fs]).drop_duplicates("open_time").set_index("open_time").sort_index()
        ix = ix[ix.index < END]
        row["index_files"] = len(fs)
        day = p[(p.index >= T - pd.Timedelta(hours=24)) & (p.index < T)]
        row["bars_traded_last_24h"] = int((day.volume > 0).sum())
        row["dollars_last_24h"] = float(day.quote_volume.sum())
        for h, dt in HORIZONS.items():
            t = T - dt                                                # the bar that ENDS at t opens at t − 5 min
            b = t - BAR
            if x.release > t - BAR:                                   # the notice was not out a bar before: not tradable on it
                continue
            pc = p.close.get(b, np.nan)
            ic = ix["index"].get(b, np.nan)
            vol = p.volume.get(b, np.nan)
            hour = p[(p.index >= t - pd.Timedelta(hours=1)) & (p.index < t)]      # the hour that ends at t: nothing after t
            row[f"gap_{h}"] = (pc / ic - 1) * 1e4 if np.isfinite(pc) and np.isfinite(ic) and ic > 0 else np.nan
            row[f"traded_{h}"] = bool(vol > 0) if np.isfinite(vol) else False
            row[f"dollars_hour_to_{h}"] = float(hour.quote_volume.sum())
        rows.append(row)
        print(f"{x.symbol:14s} T {T:%Y-%m-%d %H:%M} last traded bar ends {last_traded_end} | index files {len(fs)} | "
              + " ".join(f"{h} {row.get(f'gap_{h}', float('nan')):+.0f}" for h in HORIZONS), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "audit_rows.csv", index=False)
    print("\nfetch totals:", tot)
    ok = d[d["T"].notna()]
    print(f"rows {len(d)}; with T {len(ok)}; T stated beside the name {int(d.T_stated.notna().sum())}; "
          f"T − last traded bar's end (min): {ok.T_minus_last_traded_min.describe()[['min', '25%', '50%', '75%', 'max']].round(0).to_dict()}")
    rec = {"audit": "EA2", "at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "rows": int(len(d)), "horizons": {}}
    print(f"\n{'h':>4} {'n':>3} {'traded':>6} | |gap| q25 / q50 / q75 / q90 | signed q50, mean | under index | |gap|≥30 ≥50 ≥100 ≥200 | $ in the hour before, q50")
    for h in HORIZONS:
        if f"gap_{h}" not in d:
            continue
        g = d[d[f"gap_{h}"].notna() & d[f"traded_{h}"].fillna(False).astype(bool)]
        v = g[f"gap_{h}"]
        a = v.abs()
        s = {"n": int(len(v)), "n_with_gap_any": int(d[f"gap_{h}"].notna().sum()), "abs_q25": float(a.quantile(.25)), "abs_q50": float(a.median()), "abs_q75": float(a.quantile(.75)),
             "abs_q90": float(a.quantile(.9)), "signed_q50": float(v.median()), "signed_mean": float(v.mean()), "share_under_index": float((v < 0).mean()),
             **{f"share_abs_ge_{k}": float((a >= k).mean()) for k in (30, 50, 100, 200)}, "dollars_hour_q50": float(g[f"dollars_hour_to_{h}"].median())}
        rec["horizons"][h] = s
        print(f"{h:>4} {s['n']:>3} {s['n_with_gap_any']:>6} | {s['abs_q25']:6.0f} / {s['abs_q50']:5.0f} / {s['abs_q75']:5.0f} / {s['abs_q90']:5.0f} | {s['signed_q50']:+6.0f}, {s['signed_mean']:+6.0f} | "
              f"{s['share_under_index']:.2f} | {s['share_abs_ge_30']:.2f} {s['share_abs_ge_50']:.2f} {s['share_abs_ge_100']:.2f} {s['share_abs_ge_200']:.2f} | {s['dollars_hour_q50']:,.0f}")
    k = rec["horizons"].get(KILL_H, {})
    rec["kill_rule"] = {"h": KILL_H, "bps": KILL_BPS, "abs_q50": k.get("abs_q50"), "dead": bool(k and k["abs_q50"] < KILL_BPS)}
    print(f"\nthe rule: the median absolute gap at {KILL_H} = {k.get('abs_q50', float('nan')):.1f} bps against {KILL_BPS:.0f} → {'DEAD' if rec['kill_rule']['dead'] else 'NOT dead by this line'}")
    (OUT / "audit.json").write_text(json.dumps(rec, indent=1, default=str))


if __name__ == "__main__":
    main()
