"""The calibration PLAN (cclxiv) owes, on the paper book's first recorded weekend (decision EI1's recorder): does the band estimate that
priced the two size tables ((cclix) R109's weekends, (cclxvii) R124's) hold for a STOCK perpetual's book?

Label-free: it reads the recorder's own ladder (`data/raw/external/binance_depth_live/depth_<saturday>.csv.gz`) and the two audits'
saved legs (`output/ekdepth/<reg>/legs.parquet` — counts of resting dollars, already pinned). No bar, no close, no return, no position
of the paper book; no archive file of an F6 day is asked for; nothing of R109's / R124's cells is re-priced as a RULE — the two
tables are restated with a second calibration column, their words re-derived by the audit's own thresholds, no verdict touched.

Fixed in this file BEFORE it runs on the depth file (committed first):
  a row       one (sweep, name, book side). mid and half-spread from the touch; U02, U1 = the USDT of the KEPT levels within 0.2 % and
              1 % of the mid on that side (the recorder keeps a side to 250,000 USDT and at least 20 levels). A band is WHOLE when
              the kept levels reach past it (or the exchange answered no more levels); otherwise it is a lower bound.
  truth       `wkpaper.walk` on that side for N, against the mid, minus the half-spread — bps beyond the half-spread, the estimator's
              own definition. Self-check first: the bar medians of walk + half must equal `costs.csv` (the paper job's own table).
  estimate    `cxcost.est_impact(N, U02, U1, h = 0)` — exactly what the audits used; beside it h = the sweep's own half-spread.
  usable      truth and estimate finite, U02 WHOLE, and U1 WHOLE when N > U02. The rest is counted, not used.
  k           by fill fraction N / U02 in CX1's bins: est_p50 / truth_p50 (`k`, the audits' column) and est_mean / truth_mean.
              Two scopes: `window` = every sweep of the recorded window; `bars` = the sweeps of the entry and the exit 5m bar.
              The restatement uses the WINDOW's k; a bin with fewer than 200 usable rows keeps the coins' k (said in the output).
  sizes       10,000 / 25,000 / 50,000 / 100,000 / 250,000 (the audits').
  restated    per audit: a position's round trip = its two legs' raw_N / k(f_N) summed (leg medians — the audit divided sweep by
              sweep; the same approximation with the COINS' k is printed against the audit's pinned `cal` so its error is seen).
              The word by the audit's thresholds on the higher of raw and the stock-calibrated column.
  the index   (cclxxii)'s fact, from the same sweeps, unsigned and across names only: per 5 minutes (and per minute around 01:00 and
              02:00 UTC = Sunday 20:00 and 21:00 New York) the median half-spread, the median dollars within 0.2 % (both sides) and
              the median absolute half-minute step of the mid. A reading, not a measurement of the index: the recorder has no index.

  python scripts/wk_ladder_calibration.py [saturday, default 2026-12-26]   →  output/wkpaper/calib_<saturday>/
"""
from __future__ import annotations

import gzip
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ft2 import cxcost, wkpaper as W  # noqa: E402

SIZES = [10_000, 25_000, 50_000, 100_000, 250_000]
MIN_ROWS = 200
WORDS = (("CHEAP", 5.0, 15.0, 0.05), ("AT A PRICE", 15.0, np.inf, 0.10))     # scripts/ek_depth_audit.py's, unchanged
BAR = pd.Timedelta(minutes=5)


def rows_of(path: Path) -> pd.DataFrame:
    out = []
    try:
        with gzip.open(path, "rt") as f:
            for ln in f:
                x = ln.rstrip("\n").split(",")
                if len(x) != 11 or not x[0].isdigit():
                    continue
                try:
                    lv = [[(float(p), float(q)) for p, q in (e.split(":") for e in x[k].split("|") if e)] for k in (9, 10)]
                    answered = (int(x[5]), int(x[6]))
                except ValueError:
                    continue
                bids, asks = lv
                if not bids or not asks or bids[0][0] <= 0 or asks[0][0] < bids[0][0]:
                    continue
                mid = (bids[0][0] + asks[0][0]) / 2
                half = (asks[0][0] - bids[0][0]) / 2 / mid * 1e4
                for side, levels, na in (("sell", bids, answered[0]), ("buy", asks, answered[1])):
                    d = np.array([abs(p - mid) / mid for p, _ in levels])
                    usd = np.array([p * q for p, q in levels])
                    whole = len(levels) == na and na < W.LEVELS
                    r = {"poll": int(x[0]), "symbol": x[1], "side": side, "mid": mid, "half": half,
                         "u02": float(usd[d <= 0.002].sum()), "u1": float(usd[d <= 0.01].sum()),
                         "full02": bool(d[-1] > 0.002 or whole), "full1": bool(d[-1] > 0.01 or whole), "kept_usd": float(usd.sum())}
                    for n in SIZES:
                        px = W.walk(levels, n)
                        r[f"truth_{n}"] = abs(px - mid) / mid * 1e4 - half if px is not None else np.nan
                    out.append(r)
    except (EOFError, OSError, zlib.error):
        pass
    d = pd.DataFrame(out)
    d["poll"] = pd.to_datetime(d.poll, unit="ms", utc=True)
    return d


def long_frame(d: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for n in SIZES:
        e0 = cxcost.est_impact(n, d.u02, d.u1, 0.0)
        eh = cxcost.est_impact(n, d.u02, d.u1, d.half)
        with np.errstate(divide="ignore"):
            f = np.where(d.u02 > 0, n / d.u02, np.inf)
        t = d[f"truth_{n}"].to_numpy()
        usable = np.isfinite(t) & np.isfinite(e0) & d.full02.to_numpy() & ((n <= d.u02.to_numpy()) | d.full1.to_numpy())
        parts.append(pd.DataFrame({"poll": d.poll, "symbol": d.symbol, "side": d.side, "in_bar": d.in_bar, "n": n, "f": f, "truth": t, "est0": e0,
                                   "esth": eh, "usable": usable, "has_truth": np.isfinite(t)}))
    x = pd.concat(parts, ignore_index=True)
    x["f_bin"] = pd.cut(x.f, cxcost.F_EDGES, labels=cxcost.F_LABELS, right=False)
    return x


def k_table(x: pd.DataFrame, by: str) -> pd.DataFrame:
    g = x[x.usable].groupby(by, observed=False)
    t = pd.DataFrame({"rows": g.size(), "names": g.symbol.nunique(), "truth_p50": g.truth.median(), "est_p50": g.est0.median(),
                      "truth_mean": g.truth.mean(), "est_mean": g.est0.mean(), "esth_p50": g.esth.median(), "esth_mean": g.esth.mean()})
    with np.errstate(divide="ignore", invalid="ignore"):
        t["k"], t["k_mean"] = t.est_p50 / t.truth_p50, t.est_mean / t.truth_mean
        t["k_h"], t["k_h_mean"] = t.esth_p50 / t.truth_p50, t.esth_mean / t.truth_mean
    return t


def _q(v) -> dict:
    v = np.asarray(v, dtype="float64")
    v = v[np.isfinite(v)]
    return {"n": int(len(v)), "p50": round(float(np.median(v)), 2), "p90": round(float(np.quantile(v, 0.9)), 2), "mean": round(float(v.mean()), 2)} if len(v) else {"n": 0}


def restate(reg: str, k_stock: pd.Series, k_coins: pd.Series) -> dict:
    L = pd.read_parquet(Path("output/ekdepth") / reg / "legs.parquet")
    P0 = pd.read_parquet(Path("output/ekdepth") / reg / "positions.parquet")
    p = L[L.position_leg].copy()
    out = {}
    for n in SIZES:
        f = p[f"f_{n}"].to_numpy(dtype="float64")
        p[f"s_{n}"] = p[f"raw_{n}"] / cxcost._k_of(f, k_stock)
        p[f"c_{n}"] = p[f"raw_{n}"] / cxcost._k_of(f, k_coins)
    g = p.groupby(["symbol", "saturday"])
    for n in SIZES:
        s, c = g[f"s_{n}"].sum(min_count=2), g[f"c_{n}"].sum(min_count=2)
        raw, cal, st, ap = _q(P0[f"raw_{n}"]), _q(P0[f"cal_{n}"]), _q(s), _q(c)
        bad = float(P0[f"raw_{n}"].isna().mean())
        hi50, hi90 = max(raw.get("p50", np.inf), st.get("p50", np.inf)), max(raw.get("p90", np.inf), st.get("p90", np.inf))
        word = next((w for w, m50, m90, mb in WORDS if hi50 <= m50 and hi90 <= m90 and bad <= mb), "NOT TAKEN")
        out[str(n)] = {"positions": int(len(P0)), "no_value_share": round(bad, 4), "raw": raw, "cal_coins_pinned": cal, "cal_coins_leg_approx": ap,
                       "cal_stock": st, "word_stock": word}
    return out


def main() -> None:
    sat = sys.argv[1] if len(sys.argv) > 1 else "2026-12-26"
    tag = sat.replace("-", "")
    out = W.OUT / f"calib_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    costs = pd.read_csv(W.OUT / tag / "costs.csv", parse_dates=["t"])
    bars_t = {b: g.t.iloc[0] for b, g in costs.groupby("bar")}
    d = rows_of(W.DEPTH / f"depth_{tag}.csv.gz")
    d["in_bar"] = False
    for t in bars_t.values():
        d.loc[(d.poll >= t) & (d.poll < t + BAR), "in_bar"] = True
    sweeps = d.poll.dt.floor("30s").drop_duplicates().sort_values()
    gaps = sweeps[sweeps.diff() > pd.Timedelta(seconds=45)]
    print(f"calibration [{sat}]: {len(d)} sweep-sides of {d.symbol.nunique()} names, {d.poll.min():%m-%d %H:%M:%S} … {d.poll.max():%m-%d %H:%M:%S} UTC; "
          f"bars {', '.join(f'{b} {t:%H:%M}' for b, t in bars_t.items())}; in the two bars {int(d.in_bar.sum())}; "
          f"half-minutes with no sweep before them: {[f'{t:%H:%M:%S}' for t in gaps]}")

    # the self-check: this file's walk against the paper job's own cost table
    worst = 0.0
    for r in costs.itertuples():
        w = d[(d.symbol == r.symbol) & (d.poll >= r.t) & (d.poll < r.t + BAR)]
        for side in ("buy", "sell"):
            for n in W.SIZES:
                mine = float((w[w.side == side][f"truth_{n}"] + w[w.side == side].half).median())
                worst = max(worst, abs(mine - getattr(r, f"{side}_{n}_med")))
    assert worst < 1e-4, f"the walk does not reproduce costs.csv: worst difference {worst}"
    print(f"self-check: the bar medians reproduce costs.csv (worst difference {worst:.2e} bps)")

    x = long_frame(d)
    res: dict = {"saturday": sat, "run_utc": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}", "rows": int(len(d)), "min_rows": MIN_ROWS}
    k_coins = pd.read_csv(cxcost.OUT / "validity.csv", index_col=0)["k"]
    for scope, xs in (("window", x), ("bars", x[x.in_bar])):
        cnt = xs.groupby("n").agg(rows=("usable", "size"), has_truth=("has_truth", "sum"), usable=("usable", "sum"))
        kb, kn = k_table(xs, "f_bin"), k_table(xs, "n")
        kb.to_csv(out / f"k_by_fill_{scope}.csv")
        kn.to_csv(out / f"k_by_size_{scope}.csv")
        res[scope] = {"counts": cnt.to_dict("index"), "k_by_fill": json.loads(kb.round(4).to_json(orient="index")), "k_by_size": json.loads(kn.round(4).to_json(orient="index"))}
        print(f"\n[{scope}] rows / with a walked truth / usable, by size:\n{cnt.to_string()}")
        print(f"[{scope}] by fill fraction N / U02 — bps beyond the half-spread (k = est / truth; the coins' k beside):")
        print(kb.assign(k_coins=k_coins.reindex(kb.index).where(lambda v: v < 1e6)).round(3).to_string())
        print(f"[{scope}] by size:\n{kn.round(3).to_string()}")
    kw = k_table(x, "f_bin")
    k_stock = kw.k.where((kw.rows >= MIN_ROWS) & np.isfinite(kw.k) & (kw.k > 0), k_coins.reindex(kw.index))
    took = [b for b in kw.index if not ((kw.rows[b] >= MIN_ROWS) and np.isfinite(kw.k[b]) and kw.k[b] > 0)]
    res["k_stock_used"] = {b: (float(v) if v < 1e6 else "coins' (≫ 1)") for b, v in k_stock.items()}
    res["bins_on_the_coins_k"] = took
    print(f"\nthe k used for the restatement (window): {res['k_stock_used']}; bins left on the coins' k: {took}")

    for reg in ("r109", "r124"):
        res[reg] = restate(reg, k_stock, k_coins)
        print(f"\n[{reg}] a position's round trip, bps beyond the half-spreads — median / 90th / mean:")
        for n in SIZES:
            v = res[reg][str(n)]
            fm = lambda q: f"{q.get('p50', float('nan')):>5} / {q.get('p90', float('nan')):>5} / {q.get('mean', float('nan')):>5}"
            print(f"  {n:>7,}  raw {fm(v['raw'])}   coins' k (pinned) {fm(v['cal_coins_pinned'])}   coins' k (leg approx) {fm(v['cal_coins_leg_approx'])}   "
                  f"STOCK k {fm(v['cal_stock'])}   no value {v['no_value_share']:.1%}   {v['word_stock']}")

    # (cclxxii): the book around the two candidate minutes — unsigned, across names
    m = d[d.side == "buy"][["poll", "symbol", "mid", "half"]].merge(
        d.pivot_table(index=["poll", "symbol"], values="u02", aggfunc="sum").reset_index(), on=["poll", "symbol"]).sort_values(["symbol", "poll"])
    m["step"] = (m.groupby("symbol").mid.diff() / m.mid).abs() * 1e4
    def table(freq, a=None, z=None):
        q = m if a is None else m[(m.poll >= a) & (m.poll < z)]
        g = q.groupby(q.poll.dt.floor(freq))
        return pd.DataFrame({"names": g.symbol.nunique(), "half_p50": g.half.median(), "u02_both_p50": g.u02.median(), "abs_step_p50": g.step.median(),
                             "abs_step_p90": g.step.quantile(0.9)})
    t5 = table("5min")
    t5.to_csv(out / "book_by_5min.csv")
    print("\nthe book by 5 minutes (UTC; 01:00 = Sunday 20:00 New York, 02:00 = 21:00) — half-spread bps, USDT within 0.2 % both sides, |half-minute step of the mid| bps:")
    print(t5.round(2).to_string())
    day = d.poll.max().normalize()
    for h in (1, 2):
        a = day + pd.Timedelta(hours=h) - pd.Timedelta(minutes=8)
        t1 = table("1min", a, a + pd.Timedelta(minutes=18))
        t1.to_csv(out / f"book_by_minute_{h:02d}00.csv")
        print(f"\nby minute around {h:02d}:00 UTC:\n{t1.round(2).to_string()}")
    (out / "calibration.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"\nwritten: {out}/")


if __name__ == "__main__":
    main()
