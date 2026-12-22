"""R122 (PLAN §8, registered 2026-12-22): a perpetual one hour from its settlement trades away from the index it will be settled at —
is the gap paid? `ft2 delist check` (the validity lines, label-free: no return, no index bar after the feature bar is turned into a
number) and `ft2 delist read` (ONCE → output/delist/r122/).

The exchange's rule (FAQ "Delisting of Futures Contracts", md5 58ff48f7…): positions are settled at T at the average of the price index
over the last 30 minutes; new positions are refused from T − 30 min. Per frozen `perp_delist` row:
  - T = the notice's stated time nearest to the END of the contract's last traded 5m bar, within 10 minutes of it — else out.
  - the feature: gap = the perpetual's 5m close over the index's 5m close, minus one, at the bar that ENDS at T − 60 min (bps).
  - the rule: |gap| ≥ 50 → SELL if gap > 0, BUY if gap < 0; in at the close of the next bar (it ends at T − 55 min); held to T.
  - the settlement price S = the mean of (open + high + low + close) / 4 of the index's six 5m bars of [T − 30 min, T).
  - return = side × (S / entry − 1); costs: a taker in (5), the settlement's fee (5), ONE leg of the candle proxy, funding when a cost.
A bar is named by its open time everywhere below: "the bar that ends at T − 60 min" opens at T − 65 min.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REG = "R122"
OUT = Path("output/delist")
R122 = OUT / "r122"
RAW = Path("data/raw/external/binance_delist")
CANDLES, FUNDING = Path("data/candles_5m_archive.parquet"), Path("data/funding_archive.parquet")
LISTS = (Path("ft2/notices_f14.csv"), Path("ft2/notices_f5.csv"))
PLAN_MD = Path("docs/PLAN.md")
RULES_MD5, AUDIT_MD5 = "a3565489e2444520ee778aaf8d0d17f9", "ff51d529ed4b5ab5df28aa69a6902e35"
END = pd.Timestamp("2026-09-15", tz="UTC")
BAR = pd.Timedelta(minutes=5)
T_TOL = pd.Timedelta(minutes=10)
FEATURE_END, ENTRY_END = pd.Timedelta(minutes=60), pd.Timedelta(minutes=55)      # the feature bar ends at T − 60, the entry bar at T − 55
REFUSAL = pd.Timedelta(minutes=30)
THRESH, FEE_IN, FEE_SETTLE, NOTIONAL = 50.0, 5.0, 5.0, 10_000
DRAWS, SEED, T_BAR, P_BAR = 2000, 122, 2.0, 0.05


def zip_frame(p: Path) -> pd.DataFrame:
    with zipfile.ZipFile(p) as z:
        raw = z.read(z.namelist()[0])
    d = pd.read_csv(io.BytesIO(raw), header=0 if raw[:1].decode("ascii", "replace").isalpha() else None, usecols=[0, 1, 2, 3, 4])
    d.columns = ["open_time", "open", "high", "low", "close"]
    d["open_time"] = pd.to_datetime(d.open_time, unit="ms", utc=True)
    return d


def settle_time(cands: list[pd.Timestamp], last_traded_end: pd.Timestamp) -> pd.Timestamp:
    """The notice's stated time nearest to the end of the last traded bar, if within T_TOL of it; else NaT."""
    if not cands or pd.isna(last_traded_end):
        return pd.NaT
    t = min(cands, key=lambda c: abs(c - last_traded_end))
    return t if abs(t - last_traded_end) <= T_TOL else pd.NaT


def refusal_time(cands: list[pd.Timestamp], T: pd.Timestamp) -> pd.Timestamp:
    """From when new positions are refused: the LATEST stated time in [T − 60 min, T); the FAQ's T − 30 min when the notice states none.
    The latest, not the earliest: a notice that settles two groups half an hour apart (2025-12-01: 09:00 and 09:30) states the earlier
    group's times inside the later group's hour — the later group's own refusal is the last time before its T (the notice's text,
    read 2026-12-22 on the label-free check, before any return)."""
    inside = [c for c in cands if T - pd.Timedelta(minutes=60) <= c < T]
    return max(inside) if inside else T - REFUSAL


def last_traded_end(p: pd.DataFrame, release: pd.Timestamp) -> pd.Timestamp:
    w = p[(p.index >= release - pd.Timedelta(days=1)) & (p.index < release + pd.Timedelta(days=16)) & (p.volume > 0)]
    return w.index.max() + BAR if len(w) else pd.NaT


def cells(rows: pd.DataFrame, C: dict, IX: dict, feature_end: pd.Timedelta = FEATURE_END, entry_end: pd.Timedelta = ENTRY_END, labels: bool = True) -> pd.DataFrame:
    """Per row: T, the reason it is out (or ""), the gap at the feature bar and — only with `labels` — the entry price, S and the bars
    between. `rows`: symbol, release, all_times (';'-joined UTC stamps). C / IX: per symbol the perpetual's / the index's 5m frame
    indexed by open time. With labels=False no bar after the feature bar is turned into a number (its presence alone is checked)."""
    out = []
    for x in rows.itertuples():
        cands = sorted({pd.Timestamp(t, tz="UTC") for t in str(x.all_times).split(";") if t and t != "nan"})
        p, ix = C.get(x.symbol), IX.get(x.symbol)
        row = {"symbol": x.symbol, "release": x.release, "T": pd.NaT, "why_out": ""}
        if p is None:
            row["why_out"] = "no bars"
            out.append(row)
            continue
        lte = last_traded_end(p, x.release)
        T = settle_time(cands, lte)
        row.update({"last_traded_end": lte, "T": T})
        if pd.isna(T):
            row["why_out"] = "no stated time within 10 min of the last traded bar"
        elif T >= END:
            row["why_out"] = "from 2026-09-15"
        elif not x.release < T - feature_end - BAR:
            row["why_out"] = "the notice was not out before the feature bar"
        elif refusal_time(cands, T) < T - REFUSAL:
            row["why_out"] = "new positions refused before T − 30 min"
        if row["why_out"]:
            out.append(row)
            continue
        fb, eb = T - feature_end - BAR, T - entry_end - BAR                    # open times of the feature bar and the entry bar
        sb = [T - REFUSAL + i * BAR for i in range(6)]
        row.update({"date": T.date(), "refusal": refusal_time(cands, T), "feature_bar": fb, "entry_bar": eb})
        if not (fb in p.index and eb in p.index and p.volume.get(fb, 0) > 0 and p.volume.get(eb, 0) > 0):
            row["why_out"] = "the feature or the entry bar did not trade"
        elif ix is None or not (fb in ix.index and eb in ix.index and all(b in ix.index for b in sb)):
            row["why_out"] = "an index bar is missing"
        if row["why_out"]:
            out.append(row)
            continue
        row["gap"] = (p.close[fb] / ix.close[fb] - 1) * 1e4
        hour = p[(p.index >= fb + BAR - pd.Timedelta(hours=1)) & (p.index <= fb)]
        row["dollars_hour"] = float(hour.quote_volume.sum()) if "quote_volume" in hour else np.nan
        if labels:
            S = float(ix.loc[sb, ["open", "high", "low", "close"]].to_numpy().mean())
            hold = p[(p.index > eb) & (p.index < T)]
            row.update({"entry": float(p.close[eb]), "index_entry": float(ix.close[eb]), "S": S,
                        "hold_high": float(hold.high.max()) if len(hold) else np.nan, "hold_low": float(hold.low.min()) if len(hold) else np.nan})
        out.append(row)
    return pd.DataFrame(out)


def sides(gap: np.ndarray, thresh: float = THRESH) -> np.ndarray:
    """−1 (SELL) where the perpetual is thresh or more above its index, +1 (BUY) where it is as far below, else 0."""
    g = np.nan_to_num(np.asarray(gap, dtype="float64"), nan=0.0)
    return np.where(np.abs(g) >= thresh, -np.sign(g), 0.0)


def price(c: pd.DataFrame, legs: pd.DataFrame, funding: pd.DataFrame, entry_end: pd.Timedelta = ENTRY_END) -> pd.DataFrame:
    """Per entering cell: `leg` (the proxy's half-spread + impact of the entry's UTC day; NaN without a row), `fund` (the funding stamped in
    (entry, T], bps of a LONG's cost), `nset`, whether the file holds the name before the entry and at or after T, and `fund_ok` —
    Amendment 1's line: the last stamp before the entry is within one funding interval of it (the interval = the last step between the
    name's stamps), and no stamp due STRICTLY inside the hold by that interval is missing. `fund_due_at_T`: one is due at T itself."""
    L = legs.set_index(["symbol", "day"]).leg if len(legs) else pd.Series(dtype="float64")
    F = {k: g.set_index("ts").rate.sort_index() for k, g in funding.groupby("symbol")}
    c = c.copy()
    leg, fund, nset, before, after, ok, at_T = [], [], [], [], [], [], []
    for s, T in zip(c.symbol, c["T"]):
        if pd.isna(T):
            leg.append(np.nan); fund.append(np.nan); nset.append(0); before.append(False); after.append(False); ok.append(False); at_T.append(False)
            continue
        te = T - entry_end
        leg.append(float(L.get((s, te.normalize()), np.nan)))
        f = F.get(s, pd.Series(dtype="float64"))
        w = f[(f.index > te) & (f.index <= T)]
        fund.append(float(w.sum()) * 1e4)
        nset.append(int(len(w)))
        before.append(bool((f.index <= te).any()))
        after.append(bool((f.index >= T).any()))
        b = f[f.index <= te]
        if len(b) < 2:
            ok.append(False); at_T.append(False)
            continue
        step = b.index[-1] - b.index[-2]
        due = b.index[-1] + step
        inside = f[(f.index > te) & (f.index < T)]
        ok.append(bool(te - b.index[-1] <= step and (due >= T or len(inside) > 0)))
        at_T.append(bool(due == T))
    c["leg"], c["fund"], c["nset"], c["fund_before"], c["fund_after"], c["fund_ok"], c["fund_due_at_T"] = leg, fund, nset, before, after, ok, at_T
    return c


def book(c: pd.DataFrame, s: np.ndarray, all_funding: bool = False) -> dict:
    """The positions' returns in bps: gross = side × (S / entry − 1); fee = gross − the two fees; net = fee − the leg − the funding
    (side × fund is a LONG's or a SHORT's cost; a receipt is not counted unless all_funding)."""
    on = s != 0
    d, sd = c[on], s[on]
    gross = sd * (d.S.to_numpy() / d.entry.to_numpy() - 1) * 1e4
    fc = sd * d.fund.to_numpy()
    fee = gross - FEE_IN - FEE_SETTLE
    net = fee - d.leg.to_numpy() - (fc if all_funding else np.maximum(fc, 0.0))
    return {"on": on, "gross": gross, "fee": fee, "net": net, "date": d.date.to_numpy(), "side": sd}


def _td(v: np.ndarray, dates: np.ndarray) -> tuple[float, float, int]:
    m = pd.Series(v).groupby(dates).mean()
    se = float(m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else np.nan
    return float(m.mean()), se, int(len(m))


def flip_p(date_means: np.ndarray, draws: int = DRAWS, seed: int = SEED) -> float:
    """One-sided: the share of draws in which the mean of the date means, each with a random sign, is at least the observed mean."""
    rng = np.random.default_rng(seed)
    obs = date_means.mean()
    sg = rng.choice([-1.0, 1.0], size=(draws, len(date_means)))
    return float(((sg * date_means).mean(axis=1) >= obs).mean())


def stats(c: pd.DataFrame, thresh: float = THRESH, quiet: bool = False) -> dict:
    """The registered numbers; the MDE is printed before M."""
    k = book(c, sides(c.gap.to_numpy(), thresh))
    if not k["on"].any():
        return {"positions": 0, "verdict": "NOT DETECTABLE"}
    dm, se, nd = _td(k["net"], k["date"])
    out = {"thresh": thresh, "positions": int(k["on"].sum()), "dates": nd, "sells": int((k["side"] < 0).sum()), "buys": int((k["side"] > 0).sum()), "mde": 2.8 * se}
    if not quiet:
        print(f"  the MDE (2.8 × the date standard error of the net mean) = {out['mde']:.1f} bps a position, on {out['positions']} positions and {nd} dates", flush=True)
    gm, gse, _ = _td(k["gross"], k["date"])
    order = sorted(set(k["date"]))
    first = set(order[: (len(order) + 1) // 2])
    h = np.array([d in first for d in k["date"]])
    net_dates = pd.Series(k["net"]).groupby(k["date"]).mean().to_numpy()
    out.update({"M_gross": float(k["gross"].mean()), "M_fee": float(k["fee"].mean()), "M_net": float(k["net"].mean()), "date_mean_net": dm, "se_d": se,
                "t_d": dm / se if se and se > 0 else np.nan, "t_d_gross": gm / gse if gse and gse > 0 else np.nan, "p": flip_p(net_dates),
                "half1_gross": float(k["gross"][h].mean()) if h.any() else np.nan, "half2_gross": float(k["gross"][~h].mean()) if (~h).any() else np.nan})
    out["verdict"] = verdict(out)
    return out


def verdict(s: dict) -> str:
    if s["M_net"] > 0 and s["t_d"] >= T_BAR and s["p"] <= P_BAR and s["half1_gross"] > 0 and s["half2_gross"] > 0:
        return "CLEARS"
    if s["t_d_gross"] >= T_BAR and s["M_net"] <= 0:
        return "UNDER THE BAR"
    return "NOT DETECTABLE"


def _row(c: pd.DataFrame, s: np.ndarray, all_funding: bool = False) -> dict:
    if not (s != 0).any():
        return {"positions": 0}
    k = book(c, s, all_funding)
    dm, se, nd = _td(k["net"], k["date"])
    return {"positions": int(k["on"].sum()), "dates": nd, "M_gross": round(float(k["gross"].mean()), 1), "M_net": round(float(k["net"].mean()), 1),
            "t_d": round(dm / se, 2) if se and se > 0 else None}


def described(c: pd.DataFrame, alt: dict) -> dict:
    """The registration's described rows, no gate. `alt`: {label: the priced cells of another entry bar}."""
    s = sides(c.gap.to_numpy())
    on = s != 0
    d = {"sells": _row(c, np.where(s < 0, s, 0.0)), "buys": _row(c, np.where(s > 0, s, 0.0))}
    cut = pd.Timestamp("2025-09-01", tz="UTC")
    early = (c["T"] < cut).to_numpy()
    d["before_2025_09"], d["from_2025_09"] = _row(c, np.where(early, s, 0.0)), _row(c, np.where(~early, s, 0.0))
    for t in (30.0, 100.0):
        d[f"thresh_{int(t)}"] = _row(c, sides(c.gap.to_numpy(), t))
    for lab, a in alt.items():
        d[lab] = _row(a, sides(a.gap.to_numpy())) if len(a) else {"positions": 0}
    p = c[on]
    sd = s[on]
    ret = sd * (p.S / p.entry - 1) * 1e4
    idx_move = sd * (p.S / p.index_entry - 1) * 1e4                            # negative: the index went to the perpetual
    gap_entry = -sd * (p.entry / p.index_entry - 1) * 1e4                     # the gap at the entry bar, as the position sees it (positive)
    d["gap_kept"] = {"mean_gap_at_feature": round(float(p.gap.abs().mean()), 1), "mean_gap_at_entry": round(float(gap_entry.mean()), 1), "mean_return": round(float(ret.mean()), 1),
                     "share_kept": round(float(ret.mean() / p.gap.abs().mean()), 3), "index_move_for_the_position": round(float(idx_move.mean()), 1),
                     "index_move_sells": round(float(idx_move[sd < 0].mean()), 1) if (sd < 0).any() else None, "index_move_buys": round(float(idx_move[sd > 0].mean()), 1) if (sd > 0).any() else None,
                     "share_index_moved_against": round(float((idx_move < 0).mean()), 3)}
    adverse = np.where(sd < 0, p.hold_high / p.entry - 1, 1 - p.hold_low / p.entry) * 1e4
    adverse = np.nan_to_num(adverse, nan=0.0)
    d["squeeze_last_price"] = {"adverse_q50": round(float(np.quantile(adverse, 0.5))), "adverse_q90": round(float(np.quantile(adverse, 0.9))), "adverse_max": round(float(adverse.max())),
                               "closed_at_2x_if_last_price_liquidated": int((adverse >= 5000).sum()), "closed_at_5x": int((adverse >= 2000).sum())}
    d["all_funding_receipts_included"] = _row(c, s, all_funding=True)
    k = book(c, s)
    w = 0.01 * p.dollars_hour.to_numpy()
    d["one_percent_of_the_hour"] = {"median_position_usdt": round(float(np.median(w))), "weighted_mean_net": round(float((w * k["net"]).sum() / w.sum()), 1), "total_usdt": round(float((w * k["net"] / 1e4).sum()))}
    return d


# ------------------------------------------------------------------------------------------------------------ the loaders (the VM)
def _rows() -> pd.DataFrame:
    md5 = hashlib.md5((OUT / "rules.csv").read_bytes()).hexdigest()
    if md5 != RULES_MD5:
        raise SystemExit(f"{REG} VOID: output/delist/rules.csv is {md5}, the audit's is {RULES_MD5}")
    ev = pd.concat([pd.read_csv(p) for p in LISTS], ignore_index=True)
    ev = ev[ev.kind == "perp_delist"]
    r = pd.read_csv(OUT / "rules.csv")
    assert len(ev) == 72 and set(ev.symbol) == set(r.symbol), "the frozen lists' perp_delist rows are not the audit's"
    r["release"] = pd.to_datetime(r.release, utc=True, format="mixed")
    return r[["symbol", "release", "all_times"]]


def _load(symbols: list[str]) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    import pyarrow.dataset as ds
    c = ds.dataset(CANDLES).to_table(columns=["symbol", "open_time", "open", "high", "low", "close", "volume", "quote_volume"],
                                     filter=ds.field("symbol").isin(symbols) & (ds.field("open_time") < END.to_pydatetime())).to_pandas()
    c["symbol"] = c.symbol.astype(str)
    assert c.open_time.max() < END                                              # validity (2)
    C = {s: g.drop_duplicates("open_time").set_index("open_time").sort_index() for s, g in c.groupby("symbol")}
    IX = {}
    for s in symbols:
        fs = sorted((RAW / "indexPriceKlines" / s).glob(f"{s}-5m-*.zip"))
        if fs:
            ix = pd.concat([zip_frame(f) for f in fs]).drop_duplicates("open_time").set_index("open_time").sort_index()
            IX[s] = ix[ix.index < END]
    f = pd.read_parquet(FUNDING, columns=["symbol", "ts", "rate"])
    f = f[f.symbol.astype(str).isin(symbols) & (f.ts < END)].assign(symbol=lambda d: d.symbol.astype(str))
    return C, IX, c, f


def _legs(c_all: pd.DataFrame, cl: pd.DataFrame) -> pd.DataFrame:
    """`tradfi.cost_rows` on each entering cell's bars of the entry's UTC day, as the table holds them."""
    from . import tradfi
    parts = []
    for s, T in zip(cl.symbol, cl["T"]):
        day = (T - ENTRY_END).normalize()
        parts.append(c_all[(c_all.symbol == s) & (c_all.open_time >= day) & (c_all.open_time < day + pd.Timedelta(days=1))])
    return tradfi.cost_rows(pd.concat(parts, ignore_index=True)) if parts else pd.DataFrame(columns=["symbol", "day", "leg"])


def _prepare(labels: bool):
    rows = _rows()
    C, IX, c_all, fund = _load(list(rows.symbol))
    cl = cells(rows, C, IX, labels=labels)
    ent = cl[cl.why_out == ""].reset_index(drop=True)
    ent = price(ent, _legs(c_all, ent), fund)
    ent["side"] = sides(ent.gap.to_numpy())
    return rows, C, IX, c_all, fund, cl, ent


def _validity(cl: pd.DataFrame, ent: pd.DataFrame) -> list[str]:
    """Printed before M; returns the failures."""
    bad = []
    out = cl[cl.why_out != ""]
    print(f"rows {len(cl)}; OUT {len(out)}:", flush=True)
    for why, g in out.groupby("why_out"):
        print(f"   {why}: {sorted(g.symbol)}", flush=True)
    a = pd.read_csv(OUT / "audit_rows.csv", parse_dates=["T"])
    md5 = hashlib.md5((OUT / "audit_rows.csv").read_bytes()).hexdigest()
    if md5 != AUDIT_MD5:
        bad.append(f"audit_rows.csv is {md5}, registered {AUDIT_MD5}")
    j = ent.merge(a[["symbol", "T", "gap_1h"]].rename(columns={"T": "T_audit"}), on="symbol", how="left")
    same = j[(j.T_audit == j["T"]) & j.gap_1h.notna()]
    worst = float((same.gap - same.gap_1h).abs().max()) if len(same) else np.nan
    other = sorted(j[~((j.T_audit == j["T"]) & j.gap_1h.notna())].symbol)
    print(f"ENTER {len(ent)} on {ent.date.nunique()} dates; validity (1): the gap equals the audit's on {len(same)} rows (max |Δ| {worst:.1e}); T differs from the audit's or no audit gap: {other}; "
          f"(2) PASS (asserted)", flush=True)
    if not (len(same) and worst < 1e-9):
        bad.append(f"the feature differs from the audit's (max {worst})")
    pos = ent[ent.side != 0]
    print(f"positions {len(pos)} on {pos.date.nunique()} dates (sells {int((pos.side < 0).sum())}, buys {int((pos.side > 0).sum())}); without a cost row {int(pos.leg.isna().sum())} {sorted(pos[pos.leg.isna()].symbol)}; "
          f"the funding file holds the name before the entry on {int(pos.fund_before.sum())} and at or after T on {int(pos.fund_after.sum())} "
          f"(not after: {sorted(pos[~pos.fund_after].symbol)}; not before: {sorted(pos[~pos.fund_before].symbol)}); positions with a funding stamp inside the hold {int((pos.nset > 0).sum())}; "
          f"the leg's proxy: median {pos.leg.median():.1f} bps, 90 % {pos.leg.quantile(0.9):.1f}", flush=True)
    if pos.leg.isna().any():
        bad.append("validity (4): a position without a cost row")
    print(f"validity (4) as amended (Amendment 1, 2026-12-22): a stamp within one interval before the entry and none due inside the hold missing — holds on {int(pos.fund_ok.sum())} of {len(pos)} "
          f"(not: {sorted(pos[~pos.fund_ok].symbol)}); a stamp due AT the settlement minute, absent from the file and not charged: {sorted(pos[pos.fund_due_at_T & (pos.nset == 0)].symbol)}", flush=True)
    if not pos.fund_ok.all():
        bad.append("validity (4), Amendment 1: a position's funding stamps before the entry are stale, or a stamp due inside the hold is missing")
    return bad


def _guards() -> str:
    commit = os.environ.get("FT2_COMMIT", "")
    if not commit:
        raise SystemExit(f"{REG}: FT2_COMMIT is not set — launch from a clean tree with the commit's id (validity (0))")
    if f"### {REG} — REGISTERED" not in PLAN_MD.read_text(encoding="utf-8"):
        raise SystemExit(f"{REG}: docs/PLAN.md does not carry '### {REG} — REGISTERED' — a DRAFT is not read")
    if (R122 / "read.json").exists():
        raise SystemExit(f"{REG} is READ — {R122 / 'read.json'} exists; it is read once")
    return commit


def check() -> None:
    """The validity lines alone, label-free: the cells, the rows out, the feature against the audit's, the cost and funding rows."""
    commit = _guards()
    print(f"{REG} check: commit {commit}", flush=True)
    *_, cl, ent = _prepare(labels=False)
    bad = _validity(cl, ent)
    print("check:", "PASS" if not bad else f"WOULD VOID — {bad}")


def read() -> None:
    """R122, ONCE: the guards, validity, the MDE, then M and the described rows → output/delist/r122/."""
    commit = _guards()
    print(f"{REG}: commit {commit}", flush=True)
    rows, C, IX, c_all, fund, cl, ent = _prepare(labels=True)
    bad = _validity(cl, ent)
    if bad:
        raise SystemExit(f"{REG} VOID before M: {bad}")
    R122.mkdir(parents=True, exist_ok=True)
    ent.to_parquet(R122 / "cells.parquet", index=False)
    cl.drop(columns=[k for k in ("entry", "index_entry", "S", "hold_high", "hold_low") if k in cl]).to_csv(R122 / "rows.csv", index=False)
    print("the MDE, before M:", flush=True)
    res = stats(ent)
    print(f"  **{res['verdict']}**: net of all {res['M_net']:+.1f} bps a position (net of fees {res['M_fee']:+.1f}, gross {res['M_gross']:+.1f}) on {res['positions']} positions, {res['dates']} dates; "
          f"t_d {res['t_d']:+.2f} (se {res['se_d']:.1f}; gross t_d {res['t_d_gross']:+.2f}); sign-flip p {res['p']:.4f}; halves gross {res['half1_gross']:+.1f} / {res['half2_gross']:+.1f}", flush=True)
    rec = {"registration": REG, "read_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "commit": commit, "verdict": res["verdict"], "book": res,
           "rows": int(len(cl)), "entered": int(len(ent)), "out": {w: sorted(g.symbol) for w, g in cl[cl.why_out != ""].groupby("why_out")}}
    (R122 / "read.json").write_text(json.dumps(rec, indent=1, default=str))            # the gate's record first
    try:
        alt = {}
        for lab, e in (("entry_ends_T_minus_35", pd.Timedelta(minutes=35)), ("entry_ends_T_minus_120", pd.Timedelta(minutes=120))):
            a = cells(rows, C, IX, feature_end=e + BAR, entry_end=e)
            a = a[a.why_out == ""].reset_index(drop=True)
            alt[lab] = price(a, _legs(c_all, a), fund, entry_end=e)
        rec["described"] = described(ent, alt)
    except Exception as e:                                                             # noqa: BLE001 — the described rows carry no gate
        rec["described_error"] = repr(e)[:400]
    (R122 / "read.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"\n{REG} READ — **{res['verdict']}**")
    print("described (no gate):", json.dumps(rec.get("described", rec.get("described_error")), indent=1, default=str))


ACTIONS = {"check": check, "read": read}


def main(action: str) -> None:
    ACTIONS[action]()
