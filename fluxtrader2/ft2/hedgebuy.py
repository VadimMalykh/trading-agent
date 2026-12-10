"""DH4 (docs/PLAN.md P8, "DH4 — the hedge a book can buy: the measurement's SPEC", written 2026-12-09 before this file): every money row of
the one-day book subtracts the equal-weight basket of the sample's other coins and charges 4 bps for it. Per UTC day of the four samples of
the book's history (PRE, F1+F2, F3+F4, F5) — MARKET SERIES ONLY, no forecast, no position, no saved fill — how far does a hedge a book can
buy (BTC; BTC + ETH; the twelve; the day's own sixty) drift from that basket, what does a long of it pay in funding, and what does a
taker's round trip of it cost against the 4 bps charged?

    python -m ft2 hedgebuy run        # → output/hedgebuy/dh4/ (read.md, by_sample.csv, by_year.csv, days.parquet, validity.json)

No gate, no word, no ledger row: it decides nothing. ONE run — a second is refused while the output stands. Validity first, or nothing is
printed: the four lists' md5 as registered; BTC and ETH with a close on every measured day; ≥ 95 % of each span's days measured; no stamp,
funding row or cost day at or after the span's end.

The day: the 5m close stamped d 00:05 (the bar that opens at 00:00 — the book's entry) and the one stamped (d+1) 00:05 (its exit).
B, the statistic's basket: the mean over ALL the list's names with a close at both stamps of exit / entry − 1 — `backtest.basket` without
the one coin a position leaves out. D = r_H − B, bps a day: what a book short a coin and long H earns over the statistic a position-day."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import allbook as ab, ceiling, data, folds, histbook as hb, trainspan as ts
from .cost import DAILY, DAILY_PRE, DAILY_WIDE, TAPE_START

OUT = Path("output/hedgebuy/dh4")
SAMPLES = ("pre", "f12", "f34", "f5")
LABEL = {"pre": "PRE", "f12": "F1+F2", "f34": "F3+F4", "f5": "F5"}
LISTS = {**hb.LISTS, "f12": ts.LISTS["f12"]}
TWELVE = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "DOGEUSDT", "ZECUSDT", "1000PEPEUSDT", "WLDUSDT", "HYPEUSDT"]
HEDGES = ("BTC", "BTC+ETH", "T12", "B60")
FEE_RT = 2 * ab.TAKER_BPS                 # a taker's round trip, the project's fee
CHARGED = ab.HEDGE_BPS                    # what every gate charges for the hedge's legs
NOTIONAL = 10_000                         # BTC's impact column printed beside its spread
MIN_NAMES = 5                             # a basket needs this many names with both prices
BETA_WIN, BETA_MIN = 90, 30               # the known-at ratio: the days before d inside the span
LAGS = 7
COVER_MIN = 0.95
STAMP = pd.Timedelta(minutes=5)
DAY = pd.Timedelta(days=1)
END_ALL = folds.bounds("F5")[1]           # 2026-09-15 00:00 UTC: nothing at or after it; nothing of F6


def spans() -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Per sample: the first decision instant and the instant after its last day — R101's spans and R115's."""
    S = {k: v[:2] for k, v in hb.spans().items()}
    S["f12"] = ts.span()[:2]
    return {s: S[s] for s in SAMPLES}


def read_list(seg: str) -> pd.DataFrame:
    path, md5 = LISTS[seg]
    got = hashlib.md5(Path(path).read_bytes()).hexdigest()
    if got != md5:
        raise ValueError(f"{seg}: the list's md5 is {got}, registered {md5}")
    L = pd.read_csv(path, usecols=["block", "symbol"])
    L["block"], L["symbol"] = pd.to_datetime(L["block"], utc=True), L["symbol"].astype(str)
    return L


def day_returns(close: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Day × name: exit / entry − 1 between the closes stamped d 00:05 and (d+1) 00:05; NaN where either is absent (the span's last day:
    its exit stamp lies after `end`)."""
    days = pd.date_range(start.floor("D"), end - pd.Timedelta(1, "ns"), freq="D")
    days = days[days >= start.floor("D")]
    e, x = close.reindex(days + STAMP).to_numpy(dtype=float), close.reindex(days + DAY + STAMP).to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = x / e - 1.0
    r[~np.isfinite(r)] = np.nan
    return pd.DataFrame(r, index=days, columns=[str(c) for c in close.columns])


def _mean(R: pd.DataFrame, min_names: int = MIN_NAMES) -> pd.Series:
    n = R.notna().sum(axis=1)
    return R.mean(axis=1).where(n >= min_names)


def block_mask(L: pd.DataFrame, days: pd.DatetimeIndex, names: list[str]) -> pd.DataFrame:
    """Day × name: True where the name is in the day's own block of the list (the latest block that starts at or before the day)."""
    blocks = np.sort(L["block"].unique())
    pos = np.searchsorted(pd.DatetimeIndex(blocks).as_unit("ns").asi8, days.as_unit("ns").asi8, "right") - 1
    m = np.zeros((len(days), len(names)), dtype=bool)
    col = {s: j for j, s in enumerate(names)}
    members = {b: [col[s] for s in g if s in col] for b, g in L.groupby("block")["symbol"]}
    for i, p in enumerate(pos):
        if p >= 0:
            m[i, members[pd.Timestamp(blocks[p])]] = True
    return pd.DataFrame(m, index=days, columns=names)


def hedge_returns(R12: pd.DataFrame) -> pd.DataFrame:
    """BTC; BTC + ETH, half each (both needed); T12 — the equal-weight of the twelve with both prices."""
    return pd.DataFrame({"BTC": R12["BTCUSDT"], "BTC+ETH": R12[["BTCUSDT", "ETHUSDT"]].mean(axis=1, skipna=False), "T12": _mean(R12)})


def funding_days(fund: pd.DataFrame, days: pd.DatetimeIndex, names: list[str]) -> pd.DataFrame:
    """Day × name, bps: the sum of the rates settled in (d 00:05, (d+1) 00:05] — what a long of one unit pays over the book's day.
    NaN where the name has no settlement in the window (a hole would read as zero)."""
    f = fund[fund["symbol"].astype(str).isin(set(names))]
    ts_ = pd.DatetimeIndex(pd.to_datetime(f["ts"], utc=True))
    d = (ts_ - STAMP - pd.Timedelta(1, "ns")).floor("D")
    g = pd.DataFrame({"day": d, "symbol": f["symbol"].astype(str).to_numpy(), "bps": f["rate"].to_numpy(dtype=float) * 1e4})
    g = g.groupby(["day", "symbol"], as_index=False, observed=True)["bps"].sum()
    return g.pivot(index="day", columns="symbol", values="bps").reindex(index=days, columns=names)


def cost_rows(names: list[str], end: pd.Timestamp) -> pd.DataFrame:
    """The cost days exactly as `backtest.load_costs` merges the three files, cut before `end`: symbol, day, spread_cal_bps, imp_<NOTIONAL>."""
    d = pd.read_parquet(DAILY)
    d["symbol"] = d["symbol"].astype(str)
    if DAILY_PRE.exists():
        pre = pd.read_parquet(DAILY_PRE)
        d = pd.concat([pre[pre["day"] < TAPE_START].assign(symbol=lambda x: x["symbol"].astype(str)), d[d["day"] >= TAPE_START]], ignore_index=True)
    if DAILY_WIDE.exists():
        w = pd.read_parquet(DAILY_WIDE)
        w["symbol"] = w["symbol"].astype(str)
        d = pd.concat([d, w[~w["symbol"].isin(set(d["symbol"]))]], ignore_index=True)
    d = d[(d["day"] < end) & d["symbol"].isin(set(names))]
    return d[["symbol", "day", "spread_cal_bps", f"imp_{NOTIONAL}"]].reset_index(drop=True)


def cost_days(c: pd.DataFrame, days: pd.DatetimeIndex, names: list[str], col: str = "spread_cal_bps") -> pd.DataFrame:
    c = c.assign(day=pd.DatetimeIndex(pd.to_datetime(c["day"], utc=True)).floor("D"))
    return c.drop_duplicates(["symbol", "day"]).pivot(index="day", columns="symbol", values=col).reindex(index=days, columns=names)


def known_beta(b: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Per day the OLS slope (through the means) of B on H over the up-to-BETA_WIN measured days BEFORE it; 1 until BETA_MIN exist."""
    out = np.ones(len(b))
    ok = np.isfinite(b) & np.isfinite(h)
    idx = np.flatnonzero(ok)
    for i in range(len(b)):
        w = idx[idx < i][-BETA_WIN:]
        if len(w) >= BETA_MIN:
            hv = h[w] - h[w].mean()
            den = hv @ hv
            if den > 0:
                out[i] = float(hv @ (b[w] - b[w].mean()) / den)
    return out


def measure(B: pd.Series, H: pd.Series, beta_k: pd.Series | None = None) -> dict:
    """One hedge against the basket over the days where both exist — everything in bps a day."""
    ok = B.notna() & H.notna()
    b, h = B[ok].to_numpy() * 1e4, H[ok].to_numpy() * 1e4
    n = len(b)
    if n < 20:
        return {"days": n}
    d = h - b
    drift, se, _ = ceiling.hac(d, LAGS)
    hv = h - h.mean()
    beta = float(hv @ (b - b.mean()) / (hv @ hv)) if hv @ hv > 0 else np.nan
    row = {"days": n, "mean_B": float(b.mean()), "mean_H": float(h.mean()), "drift": drift, "drift_se": se, "track_sd": float(d.std(ddof=1)),
           "corr": float(np.corrcoef(b, h)[0, 1]), "beta_ols": beta, "track_sd_ols": float((beta * h - b).std(ddof=1)), "drift_ols": float((beta * h - b).mean())}
    if beta_k is not None:
        dk = beta_k[ok].to_numpy() * h - b
        row.update({"beta_known_mean": float(beta_k[ok].mean()), "track_sd_known": float(dk.std(ddof=1)), "drift_known": float(dk.mean())})
    return row


def sample_days(seg: str, L: pd.DataFrame, close: pd.DataFrame, close12: pd.DataFrame, fund: pd.DataFrame, cost: pd.DataFrame,
                start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """One row a measured day of the sample: the basket, the hedges, their funding and round-trip costs; and the sample's validity."""
    names = [str(c) for c in close.columns]
    R, R12 = day_returns(close, start, end), day_returns(close12.reindex(columns=TWELVE), start, end)
    days = R.index
    inb = block_mask(L, days, names)
    H = hedge_returns(R12)
    D = pd.DataFrame({"sample": LABEL[seg], "B": _mean(R), "names": R.notna().sum(axis=1), "B60": _mean(R.where(inb)), "names60": R.where(inb).notna().sum(axis=1)}, index=days).join(H)
    F, F12 = funding_days(fund, days, names), funding_days(fund, days, TWELVE)
    D["fund_B"], D["fund_cover_B"] = F.where(R.notna()).mean(axis=1), F.where(R.notna()).notna().sum(axis=1) / R.notna().sum(axis=1).replace(0, np.nan)
    D["fund_B60"] = F.where(R.notna() & inb).mean(axis=1)
    D["fund_BTC"], D["fund_BTC+ETH"], D["fund_T12"] = F12["BTCUSDT"], F12[["BTCUSDT", "ETHUSDT"]].mean(axis=1, skipna=False), F12.where(R12.notna()).mean(axis=1)
    S, S12 = cost_days(cost, days, names), cost_days(cost, days, TWELVE)
    D["cost_B"], D["cost_cover_B"] = FEE_RT + S.where(R.notna()).mean(axis=1), S.where(R.notna()).notna().sum(axis=1) / R.notna().sum(axis=1).replace(0, np.nan)
    D["cost_B60"] = FEE_RT + S.where(R.notna() & inb).mean(axis=1)
    D["cost_BTC"], D["cost_BTC+ETH"], D["cost_T12"] = FEE_RT + S12["BTCUSDT"], FEE_RT + S12[["BTCUSDT", "ETHUSDT"]].mean(axis=1, skipna=False), FEE_RT + S12.where(R12.notna()).mean(axis=1)
    D["cost_BTC_10k"] = D["cost_BTC"] + 2 * cost_days(cost, days, TWELVE, f"imp_{NOTIONAL}")["BTCUSDT"]
    for k in HEDGES:
        D[f"beta_{k}"] = known_beta(D["B"].to_numpy(), D[k].to_numpy())
    D = D[D["B"].notna()]
    span_days = len(days)
    last_stamp = close.index.max() if len(close) else pd.NaT
    v = {"sample": LABEL[seg], "span": [str(start), str(end)], "names": len(names), "span_days": span_days, "measured_days": int(len(D)),
         "measured_share": float(len(D) / max(span_days, 1)), "btc_eth_on_every_measured_day": bool(D[["BTC", "BTC+ETH"]].notna().all().all()),
         "last_stamp": str(last_stamp), "no_stamp_after_end": bool(pd.isna(last_stamp) or (last_stamp <= end and close12.index.max() <= end)),
         "no_funding_at_or_after_end": bool(not len(fund) or pd.to_datetime(fund["ts"], utc=True).max() < end),
         "no_cost_day_at_or_after_end": bool(not len(cost) or pd.to_datetime(cost["day"], utc=True).max() < end),
         "names_median": float(D["names"].median()) if len(D) else np.nan, "names60_median": float(D["names60"].median()) if len(D) else np.nan,
         "fund_cover_B_mean": float(D["fund_cover_B"].mean()) if len(D) else np.nan, "cost_cover_B_mean": float(D["cost_cover_B"].mean()) if len(D) else np.nan}
    v["ok"] = bool(v["measured_share"] >= COVER_MIN and v["btc_eth_on_every_measured_day"] and v["no_stamp_after_end"] and v["no_funding_at_or_after_end"]
                   and v["no_cost_day_at_or_after_end"] and end <= END_ALL)
    return D, v


def table(D: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for key, g in ([("all days", D)] if by == "all" else D.groupby(by, sort=False)):
        for k in HEDGES:
            m = measure(g["B"], g[k], g[f"beta_{k}"])
            ok = g["B"].notna() & g[k].notna()
            rows.append({by if by != "all" else "sample": key, "hedge": k, **m, "fund_H": float(g.loc[ok, f"fund_{k}"].mean()), "fund_H_days": int(g.loc[ok, f"fund_{k}"].notna().sum()),
                         "fund_B": float(g.loc[ok, "fund_B"].mean()), "cost_H_rt": float(g.loc[ok, f"cost_{k}"].mean()), "cost_B_rt": float(g.loc[ok, "cost_B"].mean())})
    return pd.DataFrame(rows)


def _md(t: pd.DataFrame, first: str) -> str:
    cols = [(first, first, "{}"), ("hedge", "hedge", "{}"), ("days", "days", "{:,.0f}"), ("mean_B", "basket, bps a day", "{:+.1f}"), ("mean_H", "hedge", "{:+.1f}"),
            ("drift", "DRIFT (hedge − basket)", "{:+.1f}"), ("drift_se", "se", "{:.1f}"), ("track_sd", "TRACKING sd", "{:.0f}"), ("corr", "corr", "{:.2f}"),
            ("beta_ols", "beta (hindsight)", "{:.2f}"), ("track_sd_ols", "sd at it", "{:.0f}"), ("track_sd_known", "sd at the 90-day beta", "{:.0f}"), ("drift_known", "drift at it", "{:+.1f}"),
            ("fund_H", "funding a long pays", "{:+.2f}"), ("fund_B", "the basket's", "{:+.2f}"), ("cost_H_rt", "round trip", "{:.1f}"), ("cost_B_rt", "the basket's", "{:.1f}")]
    out = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        out.append("| " + " | ".join(("—" if (k not in r or (isinstance(r[k], float) and not np.isfinite(r[k]))) else f.format(r[k])) for k, _, f in cols) + " |")
    return "\n".join(out)


def run() -> str:
    """ONE run: validity first (a failure writes validity.json alone and prints no number), then the tables."""
    if (OUT / "read.md").exists():
        raise SystemExit(f"DH4 was measured once ({OUT}/read.md stands) — a second run is refused")
    OUT.mkdir(parents=True, exist_ok=True)
    S, parts, V = spans(), [], []
    for seg in SAMPLES:
        start, end = S[seg]
        try:
            L = read_list(seg)
        except ValueError as e:
            V.append({"sample": LABEL[seg], "ok": False, "why": str(e)})
            continue
        names = sorted(L["symbol"].unique())
        close, close12 = ceiling.panel(names, end, start)["close"], ceiling.panel(TWELVE, end, start)["close"]
        fund = data.load("funding_archive", columns=["symbol", "ts", "rate"], symbols=[*names, *TWELVE])
        fund = fund[pd.to_datetime(fund["ts"], utc=True) < end]
        D, v = sample_days(seg, L, close, close12, fund, cost_rows([*names, *TWELVE], end), start, end)
        parts.append(D)
        V.append(v)
        print(f"{LABEL[seg]}: {v['measured_days']} of {v['span_days']} days measured on {v['names']} names — {'ok' if v['ok'] else 'FAIL'}", flush=True)
    ok = all(v["ok"] for v in V)
    (OUT / "validity.json").write_text(json.dumps({"status": "PASS" if ok else "FAIL", "samples": V}, indent=1, default=str))
    if not ok:
        print(f"validity FAIL — nothing is printed; wrote {OUT}/validity.json", flush=True)
        raise SystemExit(2)
    D = pd.concat(parts).rename_axis("day").reset_index()
    D["year"] = pd.DatetimeIndex(D["day"]).year
    D.to_parquet(OUT / "days.parquet", index=False)
    bs, by, al = table(D, "sample"), table(D, "year"), table(D, "all")
    bs.to_csv(OUT / "by_sample.csv", index=False)
    by.to_csv(OUT / "by_year.csv", index=False)
    al.to_csv(OUT / "all_days.csv", index=False)
    cover = pd.DataFrame(V)[["sample", "span_days", "measured_days", "names", "names_median", "names60_median", "fund_cover_B_mean", "cost_cover_B_mean"]]
    btc10k = D.groupby("sample", sort=False)["cost_BTC_10k"].mean()
    b60 = D.groupby("sample", sort=False)[["cost_B60", "fund_B60"]].mean()
    md = "\n\n".join([
        "# DH4 — the hedge a book can buy (PLAN P8; market series only; no gate, deciding nothing)",
        f"Validity PASS. The day: the close stamped d 00:05 to the one stamped (d+1) 00:05. Everything in bps a day; the round trip is a taker's ({FEE_RT:.0f} bps of fee + the calibrated spread) "
        f"against the {CHARGED:.0f} bps every gate charges for the hedge. DRIFT = hedge − basket: what a book short a coin and long the hedge earns over the statistic a position-day.",
        "## By sample", _md(bs, "sample"), "## By calendar year", _md(by, "year"), "## All days", _md(al, "sample"),
        "## Cover", cover.to_markdown(index=False, floatfmt=".3f"),
        "## BTC's round trip with its impact at 10,000 twice, and the day's sixty (round trip; funding a long pays)",
        pd.concat([btc10k, b60], axis=1).to_markdown(floatfmt=".2f")])
    (OUT / "read.md").write_text(md + "\n")
    print(md, flush=True)
    return md


def main(action: str) -> None:
    if action != "run":
        raise SystemExit(f"hedgebuy: unknown action {action}")
    run()
