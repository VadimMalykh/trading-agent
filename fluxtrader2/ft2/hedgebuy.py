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




# ====================================================================================================================================
# DU1 (docs/PLAN.md P8, "DU1 — SPEC", written 2026-12-10 before this code; Vadim's "DU1" carries the amendment it names):
#   (i)  the SPLIT of the basket's names outside the day's block by the sample's own list — NOT YET a member / PAST (RETURNS, GONE) —
#        each group's contribution to DH4's basket − sixty; market series only;
#   (ii) the ONE re-pricing of the hedge leg of the SAVED positions (R101's three samples, R115's F1+F2) with the other coins of the
#        decision day's own block where the list-wide basket was — the saved basket and the saved rows reproduced first, or nothing.
#     python -m ft2 hedgebuy du1        # → output/hedgebuy/du1/   ONE run; no gate, no word, no ledger row; `dh4/` is not written
# ====================================================================================================================================
OUT_DU1 = Path("output/hedgebuy/du1")
DH4_DAYS_MD5 = "b27eca62cf19cbd315282c2eef622a3c"
GROUPS = ("NOT YET", "PAST", "RETURNS", "GONE")              # PAST = RETURNS + GONE; NOT YET + PAST = every name outside the day's block
FILLS = {"pre": (ab.OUT / "r101_pre" / "fills.parquet", "be9a0d51298696ff8bb4d8f0528d4a0b"), "f12": (ab.OUT / ts.NAME / "fills.parquet", "5a06bddbaa8266420854309086e9ad50"),
         "f34": (ab.OUT / "r101_f34" / "fills.parquet", "3b7ce7449bdf61ba325199105adca4dc"), "f5": (ab.OUT / "r101_f5" / "fills.parquet", "790ec0a935c021c9e8a4a51bb091d4e5")}
FORECASTS = {"pre": hb.FORECAST["pre"][0], "f12": ts.OUT / "forecast.parquet", "f34": hb.FORECAST["f34"][0], "f5": hb.FORECAST["f5"][0]}
POOL_ORDER = ("pre", "f34", "f5", "f12")                     # R115's pooled row: R101's three, then F1+F2
TOL_BPS = 1e-6                                               # the saved basket, gross and gate rows reproduced to this
TOL_RET = 1e-9                                               # DH4's daily basket and sixty reproduced to this
SHARE_MIN = 0.99


def mids() -> dict[str, pd.Timestamp]:
    """Where each sample's two described parts split, as R101 and R115 read them."""
    return {**{k: v[2] for k, v in hb.spans().items()}, "f12": ts.span()[2]}


def group_masks(L: pd.DataFrame, days: pd.DatetimeIndex, names: list[str]) -> dict[str, pd.DataFrame]:
    """Day × name masks by the sample's own list: IN (a member of the day's block), NOT YET (its first block starts after the day's),
    RETURNS / GONE (a member of an earlier block, not of the day's; of a later one too / of none later). Before the first block: nobody."""
    blocks = np.sort(L["block"].unique())
    col = {s: j for j, s in enumerate(names)}
    mem = np.zeros((len(blocks), len(names)), dtype=bool)
    bpos = {pd.Timestamp(b): i for i, b in enumerate(blocks)}
    for b, g in L.groupby("block")["symbol"]:
        mem[bpos[pd.Timestamp(b)], [col[s] for s in g if s in col]] = True
    ever = mem.any(axis=0)
    first = np.where(ever, mem.argmax(axis=0), len(blocks))
    last = np.where(ever, len(blocks) - 1 - mem[::-1].argmax(axis=0), -1)
    pos = np.searchsorted(pd.DatetimeIndex(blocks).as_unit("ns").asi8, days.as_unit("ns").asi8, "right") - 1
    ok = (pos >= 0)[:, None]
    p = np.maximum(pos, 0)[:, None]
    inb = mem[np.maximum(pos, 0)] & ok
    notyet = (first[None, :] > p) & ever[None, :] & ok
    past = (first[None, :] < p) & ~inb & ok
    ret = past & (last[None, :] > p)
    f = lambda m: pd.DataFrame(m, index=days, columns=names)                                     # noqa: E731
    return {"IN": f(inb), "NOT YET": f(notyet), "PAST": f(past), "RETURNS": f(ret), "GONE": f(past & ~ret)}


def split_days(seg: str, L: pd.DataFrame, close: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """One row a measured day: the basket B, the sixty B60, and per group its count, its mean minus the sixty's (≥ MIN_NAMES names) and
    its contribution to B − B60 = Σ over its names of (r − B60) ÷ the basket's count; KNOWN = IN and PAST together, minus the sixty."""
    names = [str(c) for c in close.columns]
    R = day_returns(close, start, end)
    G = group_masks(L, R.index, names)
    have = R.notna()
    n = have.sum(axis=1)
    B, B60 = _mean(R), _mean(R.where(G["IN"]))
    D = pd.DataFrame({"sample": LABEL.get(seg, seg), "B": B, "B60": B60, "names": n, "n_IN": (have & G["IN"]).sum(axis=1)}, index=R.index)      # a label outside the four samples is its own name (R118: F6)
    for g in GROUPS:
        Rg = R.where(G[g])
        ng = Rg.notna().sum(axis=1)
        D[f"n_{g}"] = ng
        D[f"d_{g}"] = (Rg.mean(axis=1) - B60).where(ng >= MIN_NAMES)
        D[f"c_{g}"] = (Rg.sub(B60, axis=0).sum(axis=1) / n.replace(0, np.nan)).where(B60.notna())
    K = R.where(G["IN"] | G["PAST"])
    D["n_KNOWN"], D["d_KNOWN"] = K.notna().sum(axis=1), _mean(K) - B60
    return D[D["B"].notna()]


def split_table(D: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for key, g in ([("all days", D)] if by == "all" else D.groupby(by, sort=False)):
        gap, gap_se, _ = ceiling.hac((g["B"] - g["B60"]).to_numpy() * 1e4, LAGS)
        for k in (*GROUPS, "KNOWN"):
            d, d_se, d_n = ceiling.hac(g[f"d_{k}"].to_numpy(dtype=float) * 1e4, LAGS)
            row = {by if by != "all" else "sample": key, "group": k, "days": len(g), "names_median": float(g[f"n_{k}"].median()), "days_5_names": int(d_n), "minus_sixty": d, "minus_sixty_se": d_se}
            if k in GROUPS:
                c, c_se, _ = ceiling.hac(g[f"c_{k}"].to_numpy(dtype=float) * 1e4, LAGS)
                row.update({"contribution": c, "contribution_se": c_se})
            rows.append({**row, "gap": gap, "gap_se": gap_se})
    return pd.DataFrame(rows)


def baskets(f: pd.DataFrame, close: pd.DataFrame, L: pd.DataFrame, fc_names: list[str]) -> pd.DataFrame:
    """Per saved position, between its own entry and exit stamps, the own coin left out, bought once and held (bps): A over the forecast
    file's names (`backtest.basket`), S over the block of the list in force on its decision day; the own coin's move; the counts."""
    names = [str(c) for c in close.columns]
    col = {s: j for j, s in enumerate(names)}
    px = close.to_numpy(dtype=float)
    e, x = close.index.get_indexer(pd.DatetimeIndex(f["entry_t"])), close.index.get_indexer(pd.DatetimeIndex(f["exit_t"]))
    j = np.array([col.get(str(s), -1) for s in f["symbol"]])
    inA = np.isin(names, fc_names)
    blk = block_mask(L, pd.DatetimeIndex(pd.DatetimeIndex(f["t"]).floor("D")), names).to_numpy()
    out = np.full((len(f), 6), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for i in range(len(f)):
            if e[i] < 0 or x[i] < 0 or j[i] < 0:
                continue
            r = px[x[i]] / px[e[i]]
            fin = np.isfinite(r)
            own = r[j[i]]
            res = [own - 1.0 if np.isfinite(own) else np.nan]
            for m in (inA, blk[i]):
                k = m & fin
                cnt = int(k.sum()) - int(k[j[i]])
                res += [(r[k].sum() - (own if k[j[i]] else 0.0)) / cnt - 1.0 if cnt > 0 else np.nan, cnt]
            out[i] = [res[0] * 1e4, res[1] * 1e4, res[2], res[3] * 1e4, res[4], float(blk[i, j[i]])]
    return pd.DataFrame(out, index=f.index, columns=["own_bps", "A_bps", "n_A", "S_bps", "n_S", "own_in_block"])


def _fc_names(seg: str, start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    """The names the saved basket was built on: the forecast file's symbols inside the span (`allbook.forward`). No forecast value is read."""
    fc = pd.read_parquet(FORECASTS[seg], columns=["t", "symbol"])
    t = pd.to_datetime(fc["t"], utc=True)
    return sorted(fc.loc[(t >= start) & (t < end), "symbol"].astype(str).unique())


def reprice_sample(seg: str, f: pd.DataFrame, close: pd.DataFrame, L: pd.DataFrame, fc_names: list[str], start: pd.Timestamp, end: pd.Timestamp, mid: pd.Timestamp,
                   saved: dict | None) -> tuple[dict, pd.DataFrame, dict]:
    """(the rows, the positions' two baskets, the sample's validity). `saved`: the gate file's row (mean, se) the saved statistic must reproduce."""
    f = f.dropna(subset=["net_bps"]).reset_index(drop=True)
    b = baskets(f, close, L, fc_names)
    side = f["side"].to_numpy(dtype=float)
    days = hb._days(start, end)
    old = ab.hedged_stats(f, days, mid)
    has = b["S_bps"].notna() & (b["n_S"] >= MIN_NAMES)
    g = f[has.to_numpy()].assign(hedged_net_bps=lambda q: q["net_bps"] - q["side"] * b.loc[has, "S_bps"].to_numpy())
    new = ab.hedged_stats(g, days, mid)
    dx = (-side * (b["S_bps"] - b["A_bps"]).to_numpy())[has.to_numpy()]
    from . import backtest as bt
    d = bt.trade_stats(dx, g["size"].to_numpy(), pd.DatetimeIndex(g["t"]).floor("D"), days, ceiling.day_lags(ab.CAP_BARS))
    err_A = float(np.nanmax(np.abs(b["A_bps"].to_numpy() - f["mkt_bps"].to_numpy()))) if len(f) else np.nan
    err_own = float(np.nanmax(np.abs(side * b["own_bps"].to_numpy() - f["gross_bps"].to_numpy()))) if len(f) else np.nan
    v = {"sample": LABEL[seg], "positions": int(len(f)), "with_S": int(has.sum()), "share_with_S": float(has.mean()) if len(f) else 0.0,
         "own_in_block_share": float(np.nanmean(b["own_in_block"])) if len(f) else 0.0, "unmatched_stamps": int(b["own_bps"].isna().sum()),
         "max_err_saved_basket_bps": err_A, "max_err_saved_gross_bps": err_own,
         "saved_row_err": None if saved is None else float(max(abs(old["mean"] - saved["mean"]), abs(old["se"] - saved["se"]))),
         "last_exit": str(f["exit_t"].max()) if len(f) else None, "no_stamp_after_end": bool(not len(f) or pd.to_datetime(f["exit_t"], utc=True).max() < end + STAMP),
         "names_A_median": float(b["n_A"].median()), "names_S_median": float(b["n_S"].median())}
    v["ok"] = bool(len(f) and v["unmatched_stamps"] == 0 and err_A <= TOL_BPS and err_own <= TOL_BPS and (saved is None or v["saved_row_err"] <= TOL_BPS)
                   and v["share_with_S"] >= SHARE_MIN and v["own_in_block_share"] >= SHARE_MIN and v["no_stamp_after_end"] and end <= END_ALL)
    rows = {"sample": LABEL[seg], "old": old, "new": new, "diff": {"trades": int(d["n"]), "mean": d["mean"], "se": d["se"]},
            "hold_days": float(f["hold"].mean() / ab.HOLD), "A_mean": float(b["A_bps"].mean()), "S_mean": float(b.loc[has, "S_bps"].mean())}
    return rows, pd.concat([f[["id", "t", "symbol", "side", "entry_t", "exit_t", "net_bps", "mkt_bps"]], b], axis=1).assign(sample=LABEL[seg]), v


def _saved_row(seg: str) -> dict:
    """The sample's gate row as R101 / R115 wrote it beside the fills (`allbook.forward`'s gate.json)."""
    j = json.loads((FILLS[seg][0].parent / "gate.json").read_text())
    return {"mean": float(j["mean"]), "se": float(j["se"]), "trades": int(j["trades"])}


def _split_md(t: pd.DataFrame, first: str) -> str:
    cols = [(first, first, "{}"), ("group", "group", "{}"), ("days", "days", "{:,.0f}"), ("names_median", "names (median)", "{:.0f}"), ("minus_sixty", "group − the sixty, bps a day", "{:+.1f}"),
            ("minus_sixty_se", "se", "{:.1f}"), ("days_5_names", "on days", "{:,.0f}"), ("contribution", "CONTRIBUTION to basket − sixty", "{:+.1f}"), ("contribution_se", "se", "{:.1f}"), ("gap", "basket − sixty", "{:+.1f}")]
    out = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        out.append("| " + " | ".join(("—" if (k not in r or (isinstance(r[k], float) and not np.isfinite(r[k]))) else f.format(r[k])) for k, _, f in cols) + " |")
    return "\n".join(out)


def _reprice_md(R: list[dict], P: dict) -> str:
    h = ["sample", "positions", "hold, days", "AS REGISTERED (list-wide basket)", "se", "t", "AGAINST THE DAY'S SIXTY", "se", "t", "parts", "difference", "se", "basket a position: list-wide", "the sixty"]
    out = ["| " + " | ".join(h) + " |", "|" + "---|" * len(h)]
    for r in R:
        o, n, d = r["old"], r["new"], r["diff"]
        out.append(f"| {r['sample']} | {n['trades']:,} | {r['hold_days']:.2f} | {o['mean']:+.1f} | {o['se']:.1f} | {o['t']:+.2f} | **{n['mean']:+.1f}** | {n['se']:.1f} | {n['t']:+.2f} | "
                   f"{n['first_half']:+.1f} / {n['last_half']:+.1f} | {d['mean']:+.1f} | {d['se']:.1f} | {r['A_mean']:+.1f} | {r['S_mean']:+.1f} |")
    o, n, d = P["old"], P["new"], P["diff"]
    out.append(f"| POOLED, the four | {n['trades']:,} | | {o['mean']:+.1f} | {o['se']:.1f} | {o['t']:+.2f} | **{n['mean']:+.1f}** | {n['se']:.1f} | {n['t']:+.2f} | | {d['mean']:+.1f} | {d['se']:.1f} | | |")
    return "\n".join(out)


def du1() -> str:
    """ONE run of both parts: every sample's validity first (a failure writes validity.json alone and prints no number), then the tables."""
    if (OUT_DU1 / "read.md").exists():
        raise SystemExit(f"DU1 was run once ({OUT_DU1}/read.md stands) — a second run is refused")
    OUT_DU1.mkdir(parents=True, exist_ok=True)
    S, M = spans(), mids()
    V: dict = {"dh4_days_md5": None, "samples": []}
    p4 = OUT / "days.parquet"
    V["dh4_days_md5"] = hashlib.md5(p4.read_bytes()).hexdigest() if p4.exists() else None
    ok = V["dh4_days_md5"] == DH4_DAYS_MD5
    D4 = pd.read_parquet(p4) if ok else None
    splits, rows, pos = [], {}, []
    for seg in SAMPLES:
        start, end = S[seg]
        v: dict = {"sample": LABEL[seg], "ok": False}
        V["samples"].append(v)
        try:
            L = read_list(seg)
        except ValueError as e:
            v["why"] = str(e)
            continue
        got = hashlib.md5(Path(FILLS[seg][0]).read_bytes()).hexdigest() if Path(FILLS[seg][0]).exists() else None
        v["fills_md5"] = got
        if got != FILLS[seg][1]:
            v["why"] = f"the saved fills' md5 is {got}, pinned {FILLS[seg][1]}"
            continue
        lnames, fnames = sorted(L["symbol"].unique()), _fc_names(seg, start, end)
        close = ceiling.panel(sorted(set(lnames) | set(fnames)), end, start)["close"]
        close.columns = [str(c) for c in close.columns]
        Dd = split_days(seg, L, close.reindex(columns=lnames), start, end)
        ref = D4[D4["sample"] == LABEL[seg]].set_index("day") if D4 is not None else None
        same_days = ref is not None and len(ref) == len(Dd) and bool((pd.DatetimeIndex(ref.index) == Dd.index).all())
        v["split"] = {"days": int(len(Dd)), "dh4_days": None if ref is None else int(len(ref)),
                      "max_err_B": float(np.abs(Dd["B"].to_numpy() - ref["B"].to_numpy()).max()) if same_days else None,
                      "max_err_B60": float(np.abs(Dd["B60"].to_numpy() - ref["B60"].to_numpy()).max()) if same_days else None,
                      "max_err_contributions": float(np.abs((Dd["c_NOT YET"] + Dd["c_PAST"]) - (Dd["B"] - Dd["B60"])).max()),
                      "max_err_past_parts": float(np.abs(Dd["c_RETURNS"] + Dd["c_GONE"] - Dd["c_PAST"]).max()),
                      "no_stamp_after_end": bool(close.index.max() <= end)}
        s_ok = bool(same_days and v["split"]["max_err_B"] <= TOL_RET and v["split"]["max_err_B60"] <= TOL_RET and v["split"]["max_err_contributions"] <= TOL_RET
                    and v["split"]["max_err_past_parts"] <= TOL_RET and v["split"]["no_stamp_after_end"])
        r, b, rv = reprice_sample(seg, pd.read_parquet(FILLS[seg][0]), close, L, fnames, start, end, M[seg], _saved_row(seg))
        v["reprice"] = rv
        v["names_list"], v["names_forecast"], v["forecast_names_outside_the_list"] = len(lnames), len(fnames), len(set(fnames) - set(lnames))
        v["ok"] = bool(s_ok and rv["ok"])
        splits.append(Dd)
        rows[seg] = r
        pos.append(b)
        print(f"{LABEL[seg]}: split {'ok' if s_ok else 'FAIL'}, re-pricing {'ok' if rv['ok'] else 'FAIL'} ({rv['positions']} positions)", flush=True)
    ok = bool(ok and all(v["ok"] for v in V["samples"]))
    (OUT_DU1 / "validity.json").write_text(json.dumps({"status": "PASS" if ok else "FAIL", **V}, indent=1, default=str))
    if not ok:
        print(f"validity FAIL — nothing is printed; wrote {OUT_DU1}/validity.json", flush=True)
        raise SystemExit(2)
    D = pd.concat(splits).rename_axis("day").reset_index()
    D["year"] = pd.DatetimeIndex(D["day"]).year
    D.to_parquet(OUT_DU1 / "split_days.parquet", index=False)
    sb, sy, sa = split_table(D, "sample"), split_table(D, "year"), split_table(D, "all")
    sb.to_csv(OUT_DU1 / "split_by_sample.csv", index=False)
    sy.to_csv(OUT_DU1 / "split_by_year.csv", index=False)
    sa.to_csv(OUT_DU1 / "split_all.csv", index=False)
    pd.concat(pos, ignore_index=True).to_parquet(OUT_DU1 / "reprice_positions.parquet", index=False)
    R = [rows[s] for s in POOL_ORDER]
    P = {k: hb.pooled([r[k] for r in R]) for k in ("old", "new")}
    P["diff"] = hb.pooled([r["diff"] for r in R])
    flat = [{"sample": r["sample"], "hold_days": r["hold_days"], "A_mean": r["A_mean"], "S_mean": r["S_mean"], **{f"{k}_{c}": r[k].get(c) for k in ("old", "new", "diff") for c in ("trades", "mean", "se", "t", "first_half", "last_half")}} for r in R]
    flat.append({"sample": "POOLED, the four", **{f"{k}_{c}": P[k].get(c) for k in ("old", "new", "diff") for c in ("trades", "mean", "se", "t")}})
    pd.DataFrame(flat).to_csv(OUT_DU1 / "reprice.csv", index=False)
    md = "\n\n".join([
        "# DU1 — the basket's outside names split, and the hedge leg of the saved positions re-priced once (PLAN P8; no gate, no word, deciding nothing)",
        "Validity PASS: DH4's daily basket and sixty reproduced; the saved basket, the saved gross and the gates' rows reproduced on every position.",
        "## (ii) The saved positions: R101's statistic (hedged net − 4 bps a position) with the other coins of the decision day's own block where the list-wide basket was",
        _reprice_md(R, P),
        "The difference = what the list-wide basket credited a short above the day's sixty, a position (day-clustered se). R101's and R115's words stand as read.",
        "## (i) The split, by sample (bps a day; NOT YET + PAST = basket − sixty; PAST = RETURNS + GONE; KNOWN = the day's sixty and PAST together)", _split_md(sb, "sample"),
        "## By calendar year", _split_md(sy, "year"), "## All days", _split_md(sa, "sample")])
    (OUT_DU1 / "read.md").write_text(md + "\n")
    print(md, flush=True)
    return md


def main(action: str) -> None:
    if action not in ("run", "du1"):
        raise SystemExit(f"hedgebuy: unknown action {action}")
    (run if action == "run" else du1)()
