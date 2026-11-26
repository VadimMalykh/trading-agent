"""Decision DA2 (PLAN P8, 2026-11-26): the book at the minute we trade — the wide names' measured taker leg in the window
00:00–00:10 UTC (R99's entry and exit bar is 00:05) against the SAME name-day's median book, per turnover tier.

No label, no forecast, no fold, nothing fetched: CX1's frozen sample, its depth zips and tape parts as they stand on the work VM,
CY1's arithmetic (`cxcost.est_impact`, the calibration k by fill fraction with the lowest bin from the means, a side larger than
its ±1 % band at the band's end). The method and the rule are PLAN's "DA2 — the method" block, committed before any number here
was computed. No cost row is changed by this module.

  measure   the cells (day, entry window, each UTC hour), validity (a)–(c), the tiers and the verdict, the described rows
            → output/dacost/cells.parquet, tiers.csv, hourly.csv, ladder.csv, da2.json, da2.md
            exit 2 when validity (a) or (b) fails: the read is VOID and no tier is printed."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import archive, cost, cxcost as cx, cycost as cy, data, ladder

OUT = Path("output/dacost")
N = 10_000
BAND = 1.25                                                   # STANDS inside 1/1.25 … 1.25
SHARE = cx.SHARE
ENTRY = (0, 600)                                              # seconds of the UTC day: 00:00:00 … 00:09:59
MIN_SNAPS = {"day": 100, "entry": 10, "hour": 60}
MIN_FLIPS = {"day": 30, "entry": 3, "hour": 10}
MIN_ENTRY_SHARE = 0.90                                        # validity (b)
TOL = 1e-9                                                    # validity (a)
LADDER_N = [10_000, 50_000, 250_000]
LADDER_BAND = (0.9, 1.1)                                      # validity (c)'s consequence
FALL_Q = 0.10
PCT = [-1.0, -0.2, 0.2, 1.0]


# ---- a window's leg: CY1's arithmetic ------------------------------------------------------------
def leg(b: dict, h: float, k: pd.Series, notionals: list[int] = cx.NOTIONALS) -> dict:
    """half-spread + calibrated impact of N a side against the bands `b` (bid_02, ask_02, bid_1, ask_1), the two sides averaged —
    `cxcost.cells(…, bound=True)`'s own lines: a side whose order exceeds its ±1 % band enters at the band's end, flagged."""
    out = {}
    for n in notionals:
        cal, fs, cens = [], [], False
        for u02, u1 in ((b["bid_02"], b["bid_1"]), (b["ask_02"], b["ask_1"])):
            e = float(cx.est_impact(n, u02, u1, h))
            if not np.isfinite(e) and u02 > 0 and u1 >= u02 and n > u1:
                e, cens = float(cx.est_impact(u1, u02, u1, h)), True
            f = n / u02 if u02 > 0 else np.inf
            cal.append(e / float(cx._k_of(np.array([f]), k)[0])); fs.append(f)
        out[f"imp_{n}"], out[f"f_{n}"], out[f"cens_{n}"] = float(np.mean(cal)), float(np.mean(fs)), cens
        out[f"leg_{n}"] = h + out[f"imp_{n}"]
    return out


def _secs(ts) -> np.ndarray:
    t = pd.DatetimeIndex(pd.to_datetime(np.asarray(ts), utc=True))
    return np.asarray((t - t.floor("D")).total_seconds(), dtype="float64")


def _bands(w: pd.DataFrame) -> dict:
    return {"bid_02": float(w[-0.2].median()), "ask_02": float(w[0.2].median()), "bid_1": float(w[-1.0].median()), "ask_1": float(w[1.0].median())}


def _half(e: np.ndarray, min_flips: int) -> float | None:
    """The half-spread of a window: the median bounce over its minutes with a flip ÷ the tape calibration ÷ 2; None when too few."""
    return float(np.median(e)) / cx.TAPE_CAL / 2 if len(e) >= min_flips else None


def windows(w: pd.DataFrame, tp: pd.DataFrame, k: pd.Series) -> dict | None:
    """A name-day's legs: the DAY (every notional), the ENTRY window (every notional), each UTC hour (10,000).
    `w`: the day's depth pivot (index = the snapshot's stamp; columns −1, −0.2, 0.2, 1; no NaN). `tp`: the tape part's minutes
    (ts, eff_spread_bps, n_flips). None when the day itself fails CX1's floors (< 100 snapshots or < 30 flip minutes)."""
    if len(w) < MIN_SNAPS["day"]:
        return None
    sw = _secs(w.index)
    fl = tp[tp["n_flips"] > 0]
    st, e = _secs(fl["ts"]), fl["eff_spread_bps"].to_numpy(dtype="float64")
    hd = _half(e, MIN_FLIPS["day"])
    if hd is None:
        return None
    row = {"snaps": int(len(w)), "tape_minutes": int(len(e)), "day_h": hd}
    row.update({f"day_{a}": v for a, v in leg(_bands(w), hd, k).items()})

    def win(lo: float, hi: float, kind: str, notionals: list[int]) -> dict | None:
        m = (sw >= lo) & (sw < hi)
        if int(m.sum()) < MIN_SNAPS[kind]:
            return None
        h = _half(e[(st >= lo) & (st < hi)], MIN_FLIPS[kind])
        o = leg(_bands(w[m]), hd if h is None else h, k, notionals)
        o["h"], o["own_spread"], o["snaps"] = (hd if h is None else h), h is not None, int(m.sum())
        return o

    en = win(*ENTRY, "entry", cx.NOTIONALS)
    row["has_entry"] = en is not None
    if en is not None:
        row.update({f"entry_{a}": v for a, v in en.items()})
    for hr in range(24):
        o = win(hr * 3600, (hr + 1) * 3600, "hour", [N])
        row[f"hour_{hr:02d}"] = o[f"leg_{N}"] if o is not None else np.nan
    return row


# ---- the files -----------------------------------------------------------------------------------
def _depth(sym: str, day: str) -> pd.DataFrame | None:
    """`cxcost._depth_day`'s own reading of the zip, the pivot kept whole."""
    zp = archive.ROOT / "bookDepth" / sym / f"{sym}-bookDepth-{day}.zip"
    if not (zp.exists() and zp.with_suffix(".zip.ok").exists()):
        return None
    with zipfile.ZipFile(zp) as z:
        d = pd.read_csv(z.open(z.namelist()[0]))
    w = d.pivot_table(index="timestamp", columns="percentage", values="notional", aggfunc="last")
    if any(c not in w.columns for c in PCT):
        return None
    return w[PCT].dropna()


def _tape(sym: str, day: str) -> pd.DataFrame | None:
    p = cx.TAPE_PARTS / sym / f"{day}.parquet"
    return pd.read_parquet(p, columns=["ts", "eff_spread_bps", "n_flips"]) if p.exists() else None


def last_closes(c: pd.DataFrame) -> pd.Series:
    """The last 5m close of each (symbol, UTC day) — index (symbol, day)."""
    c = c.assign(symbol=c["symbol"].astype(str), t=pd.to_datetime(c["open_time"], utc=True)).sort_values(["symbol", "t"], kind="mergesort")
    c["day"] = c["t"].dt.floor("D")
    return c.groupby(["symbol", "day"])["close"].last()


def moves(lc: pd.Series, cells: pd.DataFrame) -> np.ndarray:
    """A cell's move over the 24 hours before its day's 00:00: the last close of D − 1 over the last close of D − 2, minus one; NaN
    when either day has no bar."""
    d = pd.to_datetime(cells["day"], utc=True)
    a = pd.MultiIndex.from_arrays([cells["symbol"].astype(str), d - pd.Timedelta(days=1)])
    b = pd.MultiIndex.from_arrays([cells["symbol"].astype(str), d - pd.Timedelta(days=2)])
    return lc.reindex(a).to_numpy(dtype="float64") / lc.reindex(b).to_numpy(dtype="float64") - 1.0


def _candles(names: list[str]) -> pd.DataFrame:
    parts = []
    for s in ("candles_5m_archive", "candles_5m"):
        p = data.PROC / f"{s}.parquet"
        if not p.exists():
            continue
        try:
            d = pd.read_parquet(p, columns=["symbol", "open_time", "close"], filters=[("symbol", "in", names)])
        except Exception:  # noqa: BLE001 — a writer whose statistics do not serve the filter: read and cut
            d = pd.read_parquet(p, columns=["symbol", "open_time", "close"])
            d = d[d["symbol"].astype(str).isin(names)]
        d["symbol"] = d["symbol"].astype(str)
        parts.append(d[pd.to_datetime(d["open_time"], utc=True) >= pd.Timestamp("2026-01-01", tz="UTC")])
    c = pd.concat(parts, ignore_index=True)
    return c.drop_duplicates(["symbol", "open_time"], keep="last")


# ---- the cells -----------------------------------------------------------------------------------
def ratios(c: pd.DataFrame) -> pd.DataFrame:
    """The within-cell ratios and the tier; `c` holds the windows' columns and the cost row's (dollar_vol, spread_cal_bps, imp_10000)."""
    c = c.copy()
    for col in [f"{w}_leg_{n}" for w in ("day", "entry") for n in cx.NOTIONALS] + ["dollar_vol", "spread_cal_bps", f"imp_{N}"]:
        if col not in c:
            c[col] = np.nan
    for n in cx.NOTIONALS:
        c[f"ratio_{n}"] = c[f"entry_leg_{n}"] / c[f"day_leg_{n}"]
    c["leg_model"] = c["spread_cal_bps"] / 2 + c[f"imp_{N}"]
    c["day_model"], c["entry_model"] = c[f"day_leg_{N}"] / c["leg_model"], c[f"entry_leg_{N}"] / c["leg_model"]
    c["tier"] = pd.cut(c["dollar_vol"], cx.TIER_EDGES, labels=cx.TIER_LABELS, right=False)
    return c


def cells() -> pd.DataFrame:
    s = pd.read_csv(cx.SAMPLE)
    k = cy.k_fixed(pd.read_csv(cx.OUT / "validity.csv", index_col=0))
    rows = []
    for i, r in enumerate(s.itertuples()):
        row = {"list": r.list, "symbol": r.symbol, "day": r.day}
        w, tp = _depth(r.symbol, r.day), _tape(r.symbol, r.day)
        if w is not None and tp is not None:
            row.update(windows(w, tp, k) or {})
        rows.append(row)
        if i % 200 == 0:
            print(f"cells {i} / {len(s)}", flush=True)
    c = pd.DataFrame(rows)
    cr = pd.read_parquet(cost.DAILY_WIDE, columns=["symbol", "day", "dollar_vol", "spread_cal_bps", f"imp_{N}", "spread_src"])
    cr["symbol"], cr["day"] = cr["symbol"].astype(str), cr["day"].dt.strftime("%Y-%m-%d")
    c = ratios(c.merge(cr, on=["symbol", "day"], how="left"))
    c["move"] = moves(last_closes(_candles(sorted(set(s["symbol"])))), c)
    return c


# ---- the tiers and the rule ----------------------------------------------------------------------
def word(r: float) -> str:
    return "STANDS" if 1 / BAND <= r <= BAND else ("THINNER" if r > BAND else "THICKER")


def tiers(c: pd.DataFrame, divide: float = 1.0) -> pd.DataFrame:
    ok = c[np.isfinite(c[f"ratio_{N}"]) & c["tier"].notna()]
    rows = []
    for t in cx.TIER_LABELS:
        x = ok[ok["tier"] == t]
        if x.empty:
            rows.append({"tier": t, "cells": 0}); continue
        lo, hi = cx._boot(x, f"ratio_{N}") if x["symbol"].nunique() >= 5 else (np.nan, np.nan)
        own = x[x["entry_own_spread"].astype(bool)]
        r = float(x[f"ratio_{N}"].median()) / divide
        row = {"tier": t, "cells": len(x), "names": x["symbol"].nunique(), f"ratio_{N}": r, "ratio_lo": lo / divide, "ratio_hi": hi / divide,
               "ratio_own_spread": float(own[f"ratio_{N}"].median()) / divide if len(own) else np.nan, "own_spread_share": len(own) / len(x),
               "entry_at_bound_share": float(x[f"entry_cens_{N}"].astype(bool).mean()), "day_at_bound_share": float(x[f"day_cens_{N}"].astype(bool).mean()),
               "leg_day": x[f"day_leg_{N}"].median(), "leg_entry": x[f"entry_leg_{N}"].median(), "imp_day": x[f"day_imp_{N}"].median(), "imp_entry": x[f"entry_imp_{N}"].median(),
               "h_day": x["day_h"].median(), "h_entry": x["entry_h"].median(), "day_over_rebuilt_row": x["day_model"].median(), "entry_over_rebuilt_row": x["entry_model"].median()}
        for n in cx.NOTIONALS:
            if n != N:
                row[f"ratio_{n}"] = float(x[f"ratio_{n}"].median()) / divide
        row["verdict"] = word(r)
        rows.append(row)
    return pd.DataFrame(rows).set_index("tier")


def verdict(t: pd.DataFrame, sh: pd.DataFrame) -> tuple[str, list[str]]:
    bad = [x for x in cx.RULE_TIERS if x in t.index and t.loc[x].get("verdict") in ("THINNER", "THICKER")]
    hit = [x for x in bad if x in sh.index and (sh.loc[x] >= SHARE).any()]
    return ("DEFECTIVE FOR A 00:05 ENTRY" if hit else "STANDS"), hit


def hourly(c: pd.DataFrame) -> pd.DataFrame:
    """Per UTC hour the tier's median of hour leg / day leg; the last row the mean of the 24."""
    ok = c[np.isfinite(c[f"day_leg_{N}"]) & c["tier"].notna()]
    out = {}
    for t in cx.TIER_LABELS:
        x = ok[ok["tier"] == t]
        out[t] = [float((x[f"hour_{h:02d}"] / x[f"day_leg_{N}"]).median()) if len(x) else np.nan for h in range(24)]
    h = pd.DataFrame(out, index=[f"{h:02d}" for h in range(24)])
    h.loc["mean of the 24"] = h.mean()
    return h


def falling(c: pd.DataFrame) -> pd.DataFrame:
    ok = c[np.isfinite(c[f"ratio_{N}"]) & np.isfinite(c["move"])]
    cut = float(ok["move"].quantile(FALL_Q)) if len(ok) else np.nan
    rows = []
    for name, x in (("falling tenth", ok[ok["move"] <= cut]), ("the other nine", ok[ok["move"] > cut])):
        rows.append({"cells": name, "n": len(x), "names": x["symbol"].nunique(), "move_p50_pct": 100 * x["move"].median(), f"entry_over_day_{N}": x[f"ratio_{N}"].median(),
                     "day_over_rebuilt_row": x["day_model"].median(), "entry_over_rebuilt_row": x["entry_model"].median(), "leg_day": x[f"day_leg_{N}"].median()})
    o = pd.DataFrame(rows).set_index("cells")
    o.attrs["cut_pct"] = 100 * cut
    return o


# ---- validity ------------------------------------------------------------------------------------
def validity_a(c: pd.DataFrame, cyc: pd.DataFrame) -> dict:
    """The DAY window's leg at 10,000 against CY1's own cell, on every cell both hold."""
    m = c[["symbol", "day", f"day_leg_{N}"]].merge(cyc[["symbol", "day", f"leg_meas_{N}"]], on=["symbol", "day"], how="outer")
    a, b = np.isfinite(m[f"day_leg_{N}"].to_numpy(dtype="float64")), np.isfinite(m[f"leg_meas_{N}"].to_numpy(dtype="float64"))
    both = a & b
    dev = float(np.abs(m.loc[both, f"day_leg_{N}"] - m.loc[both, f"leg_meas_{N}"]).max()) if both.any() else np.nan
    return {"both": int(both.sum()), "only_here": int((a & ~b).sum()), "only_cy1": int((~a & b).sum()), "max_dev": dev,
            "ok": bool(both.any() and dev <= TOL and not (a ^ b).any())}


def validity_b(c: pd.DataFrame) -> dict:
    day = np.isfinite(c[f"day_leg_{N}"].to_numpy(dtype="float64"))
    ent = np.isfinite(c[f"entry_leg_{N}"].to_numpy(dtype="float64"))
    share = float((day & ent).sum() / day.sum()) if day.any() else 0.0
    return {"day_cells": int(day.sum()), "entry_cells": int((day & ent).sum()), "share": share, "ok": share >= MIN_ENTRY_SHARE}


def ladder_days(d: pd.DataFrame, k: pd.Series, notionals: list[int] = LADDER_N) -> pd.DataFrame:
    """One pair's ladder rows → per day and notional the TRUE walk's entry / day ratio and the estimator's from the same rows' bands."""
    sec, day = _secs(d["ts"]), pd.to_datetime(d["ts"], utc=True).dt.tz_localize(None).dt.floor("D").to_numpy()
    rows = []
    for dd in pd.unique(day):
        m = day == dd
        x, s = d[m], sec[m]
        e = (s >= ENTRY[0]) & (s < ENTRY[1])
        if len(x) < MIN_SNAPS["day"] or int(e.sum()) < MIN_SNAPS["entry"]:
            continue
        legs = {}
        for name, y in (("day", x), ("entry", x[e])):
            b = {"bid_02": float(y["usd_bid_02"].median()), "ask_02": float(y["usd_ask_02"].median()), "bid_1": float(y["usd_bid_1"].median()), "ask_1": float(y["usd_ask_1"].median())}
            legs[name] = leg(b, float(y["spread_bps"].median()) / 2, k, notionals)
        for n in notionals:
            true = (x[ladder.slip_col("buy", n)] + x[ladder.slip_col("sell", n)]) / 2
            td, te = float(true.median()), float(true[e].median())
            rows.append({"day": dd, "n": n, "f_day": legs["day"][f"f_{n}"], "true_ratio": te / td if td > 0 else np.nan,
                         "est_ratio": legs["entry"][f"leg_{n}"] / legs["day"][f"leg_{n}"]})
    return pd.DataFrame(rows)


def validity_c(k: pd.Series, target_f: float) -> tuple[pd.DataFrame, dict]:
    parts = []
    for p in sorted((data.PROC / "ladder").glob("*.parquet")):
        cols = ["symbol", "ts", "spread_bps", "usd_bid_02", "usd_ask_02", "usd_bid_1", "usd_ask_1"] + [ladder.slip_col(s, n) for s in ("buy", "sell") for n in LADDER_N]
        d = pd.read_parquet(p, columns=cols).iloc[::5]
        x = ladder_days(d, k)
        if len(x):
            parts.append(x.assign(symbol=str(d["symbol"].iloc[0])))
    v = pd.concat(parts, ignore_index=True)
    v = v[np.isfinite(v["true_ratio"]) & np.isfinite(v["est_ratio"])]
    v["est_over_true"] = v["est_ratio"] / v["true_ratio"]
    g = v.groupby("n")
    t = pd.DataFrame({"pair_days": g.size(), "pairs": g["symbol"].nunique(), "f_day_p50": g["f_day"].median(), "true_ratio_p50": g["true_ratio"].median(),
                      "est_ratio_p50": g["est_ratio"].median(), "est_over_true_p50": g["est_over_true"].median()})
    n_star = int((np.log(t["f_day_p50"] / target_f)).abs().idxmin())
    c = float(t.loc[n_star, "est_over_true_p50"])
    return t, {"notional": n_star, "target_f": target_f, "est_over_true": c, "inside": bool(LADDER_BAND[0] <= c <= LADDER_BAND[1])}


# ---- the read ------------------------------------------------------------------------------------
def measure() -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    c = cells()
    c.to_parquet(OUT / "cells.parquet", index=False)
    va, vb = validity_a(c, pd.read_parquet(cy.OUT / "cells.parquet")), validity_b(c)
    head = ["# DA2 — the book at the minute we trade: the measured taker leg at 00:00–00:10 UTC against the name-day's median book (PLAN P8 decision DA2)\n",
            f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · sample md5 {cy._md5(cx.SAMPLE)} · cost rows md5 {cy._md5(cost.DAILY_WIDE)}\n",
            f"\n## Validity\n\n(a) the DAY window's leg against CY1's cell: {va['both']:,} cells both hold, max deviation {va['max_dev']:.3g} bps, "
            f"only here {va['only_here']}, only CY1 {va['only_cy1']} — {'PASS' if va['ok'] else 'FAIL'}\n",
            f"\n(b) cells with an entry window: {vb['entry_cells']:,} of {vb['day_cells']:,} ({vb['share']:.1%}; the floor {MIN_ENTRY_SHARE:.0%}) — {'PASS' if vb['ok'] else 'FAIL'}\n"]
    if not (va["ok"] and vb["ok"]):
        (OUT / "da2.json").write_text(json.dumps({"status": "VOID", "validity_a": va, "validity_b": vb}, indent=1))
        (OUT / "da2.md").write_text("\n".join(head + ["\n**The read is VOID: no tier was computed.**\n"]))
        print("\n".join(head), "validity FAIL — the read is void", flush=True)
        raise SystemExit(2)
    ok = c[np.isfinite(c[f"ratio_{N}"]) & c["tier"].notna()]
    k = cy.k_fixed(pd.read_csv(cx.OUT / "validity.csv", index_col=0))
    lt, lc = validity_c(k, float(ok[f"day_f_{N}"].median()))
    t, sh = tiers(c), cx.shares()
    w, hit = verdict(t, sh)
    t2 = tiers(c, divide=lc["est_over_true"]) if not lc["inside"] else None
    w2, hit2 = verdict(t2, sh) if t2 is not None else (w, hit)
    h, fa = hourly(c), falling(c)
    by_list = ok.groupby(["list", "tier"], observed=True)[f"ratio_{N}"].agg(["size", "median"])
    t.to_csv(OUT / "tiers.csv"); h.to_csv(OUT / "hourly.csv"); lt.to_csv(OUT / "ladder.csv"); fa.to_csv(OUT / "falling.csv")
    j = {"status": "READ", "verdict": w, "tiers_outside_with_a_quarter": hit, "band": [1 / BAND, BAND], "validity_a": va, "validity_b": vb, "validity_c": lc,
         "verdict_corrected": w2, "ratio": t[f"ratio_{N}"].to_dict(), "hourly_mean": h.loc["mean of the 24"].to_dict(), "falling_cut_pct": fa.attrs["cut_pct"]}
    (OUT / "da2.json").write_text(json.dumps(j, indent=1))
    text = "\n".join(head + [
        "\n(c) the estimator's entry / day RATIO against the TRUE walk's on the twelve's ladder (per pair-day; described, one consequence)\n", lt.round(4).to_markdown(), "\n",
        f"\nThe notional nearest the wide cells' median day fill fraction ({lc['target_f']:.3f}): {lc['notional']:,} — estimated / true {lc['est_over_true']:.3f}, "
        f"{'inside' if lc['inside'] else 'OUTSIDE'} {LADDER_BAND[0]} … {LADDER_BAND[1]}\n",
        f"\n## VERDICT: {w}" + (f" — outside 1/{BAND} … {BAND} in {', '.join(hit)} (≥ {SHARE:.0%} of a read's positions)" if hit else "") + "\n",
        (f"\nDivided by the ladder's factor: {w2}" + (f" ({', '.join(hit2)})" if hit2 else "") + (" — THE TWO DIFFER\n" if w2 != w else " — the same\n")) if t2 is not None else "",
        f"\n## The tiers (medians over name-days; ratio = entry-window leg / the same name-day's leg, at {N:,}; bps beyond the fee)\n", t.round(3).T.to_markdown(), "\n",
        ("\n## The tiers divided by the ladder's factor\n" + t2[[f"ratio_{N}", "ratio_lo", "ratio_hi", "verdict"]].round(3).T.to_markdown() + "\n") if t2 is not None else "",
        "\n## The share of each read's positions by the entry day's tier\n", sh.round(3).to_markdown(), "\n",
        "\n## Per UTC hour: the tier's median of hour leg / day leg (described)\n", h.round(3).to_markdown(), "\n",
        f"\n## The FALLING cells: the lowest tenth by the 24 hours before 00:00 (move ≤ {fa.attrs['cut_pct']:.2f} %) (described)\n", fa.round(3).to_markdown(), "\n",
        "\n## By list (described)\n", by_list.round(3).to_markdown(), "\n"])
    (OUT / "da2.md").write_text(text)
    return text


def main(action: str) -> None:
    if action == "measure":
        print(measure())
    else:
        raise SystemExit(f"unknown action {action}")
