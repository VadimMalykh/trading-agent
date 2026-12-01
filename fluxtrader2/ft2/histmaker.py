"""R107 (docs/PLAN.md §8, registered 2026-12-01 on Vadim's "R107 + R108"; P8 decision DH1): the MAKER execution of R99's frozen one-day
short book on R101's saved historical positions, read ONCE as a PAIRED difference — the same 3,400 positions resting their two orders
for fifteen minutes instead of crossing.

Nothing of the book is re-decided and nothing of the method is written here: the positions are R101's fills files by md5; the legs,
the resting price and the four fill rules are `allbook.tape_legs` / `tape_touch` / `tape_day` through `allbook.tapefetch` (R93's Method
(a)–(c)); the re-priced books are `allbook.maker_books` → `allbook.reprice` (R93's (d)–(f)); the statistic is `allbook.hedged_stats` on
d = the maker's hedged net − the taker's, per position; the pooled row is `histbook.pooled` (R101's formula). This module adds the
guard, the validity over the three samples, the sentence's words and the described rows. Written after the registration's commit
(654ad10), tested on planted fills and fates only.

  precheck  before the fetch: the fills' md5, the legs' minute, the name-days, validity (4)'s arithmetic — no trade file is read
  fetch     per sample: the archive's daily aggregate-trade file of every name-day holding a leg (checksum verified), the legs' fates
            → data/r107_tape/<sample>/<SYM>/<day>.parquet (the zip deleted, its sha256 in the rows). Resumable; summarises nothing.
  read      validity (0)–(5) on ALL THREE samples before any d exists; a failure writes the VOID (exit 2) and describes the passing
            samples, which then say nothing; else the sentence, the ledger rows, the described rows
            → output/histmaker/r107/{validity.json, gate.json, positions.parquet, legs.parquet, *.csv, read.md}"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import allbook as ab, backtest as bt, cost, cxcost as cx, histbook as hb

REG = "R107"
OUT = Path("output/histmaker/r107")
TAPE = Path("data/r107_tape")
SAMPLES, LABEL, PARTS = hb.SAMPLES, hb.LABEL, hb.PARTS
FILLS_MD5 = {"pre": "be9a0d51298696ff8bb4d8f0528d4a0b", "f34": "3b7ce7449bdf61ba325199105adca4dc", "f5": "790ec0a935c021c9e8a4a51bb091d4e5"}      # R101's saved fills, the registration's Positions line
RULES = {"vol": "VOLUME-BEYOND", "vola": "VOLUME-AT", "thr": "THROUGH", "at": "AT-TOUCH"}
PAYS = 5.0                                                    # the Sentence line's +5 bps a position on VOLUME-BEYOND
MIN_FILES, MIN_CLOCK, MIN_BOTH, ARITH = 0.99, 0.99, 0.95, 1e-6      # validity (2), (3), (5), (4)
WORDS = ("RESTING PAYS", "RESTING DOES NOT PAY", "THE BRACKET DECIDES NOTHING")


def fills_path(seg: str) -> Path:
    return ab.OUT / hb.name_of(seg) / "fills.parquet"


# ---- validity (0): the guard ---------------------------------------------------------------------------------------------------------
def guard(read: bool = True) -> None:
    """The block exists without DRAFT in its heading; no (R107, ·) ledger row and no gate on disk — once. The fetch needs the same
    (nothing is fetched before the registration, nothing after the read)."""
    m = re.search(rf"^### {REG} .*$", bt.PLAN.read_text(), flags=re.M) if bt.PLAN.exists() else None
    if not m:
        raise SystemExit(f"no '### {REG} ' block in {bt.PLAN}: write the registration before the {'read' if read else 'fetch'}")
    if "DRAFT" in m.group(0):
        raise SystemExit(f"{REG}'s heading says DRAFT: nothing before Vadim's word on its text")
    r = pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])
    if (r["registration"].astype(str) == REG).any() or (OUT / "gate.json").exists():
        raise SystemExit(f"{REG} has been read ({bt.READS} or {OUT / 'gate.json'}): once")


def fetch(seg: str | None = None, workers: int = 6) -> dict:
    guard(read=False)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for s in ([seg] if seg else SAMPLES):
        print(f"{LABEL[s]}: {fills_path(s)}", flush=True)
        out[s] = ab.tapefetch(workers, fills=fills_path(s), fills_md5=FILLS_MD5[s], tape=TAPE / s, strict=False)
        (OUT / f"fetch_{s}.json").write_text(json.dumps({"at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", **out[s]}))
    return out


def precheck() -> dict:
    """Before the fetch, no trade file and no fate read: the three fills files by md5, every leg's minute, the name-days to fetch, and
    validity (4)'s arithmetic — the cost rows loaded here return R101's own net (a number R101 printed; nothing new is seen)."""
    guard(read=False)
    out = {}
    for s in SAMPLES:
        saved = pd.read_parquet(fills_path(s))
        f = saved.dropna(subset=["net_bps"]).reset_index(drop=True)
        oe, ox = taker_legs(s, f)
        L = ab.tape_legs(saved, strict=False)
        five = np.full(len(f), ab.TAKER_BPS)
        d = float(np.abs(ab.reprice(f, f["entry_px"].to_numpy(), f["exit_px"].to_numpy(), five, five, oe, ox)["net_bps"].to_numpy() - f["net_bps"].to_numpy()).max())
        out[s] = {"fills_md5_as_registered": hashlib.md5(fills_path(s).read_bytes()).hexdigest() == FILLS_MD5[s], "rows": int(len(saved)), "positions": int(len(f)), "legs": int(len(L)),
                  "legs_at_0005": int((pd.DatetimeIndex(L["s"]).strftime("%H:%M") == "00:05").sum()), "name_days": int(len(L[L["ok"]].drop_duplicates(["symbol", "day"]))),
                  "arithmetic_max_abs_diff": d, "arithmetic_ok": bool(np.isfinite(d) and d <= ARITH)}
    print(json.dumps(out, indent=1), flush=True)
    if not all(o["fills_md5_as_registered"] and o["arithmetic_ok"] for o in out.values()):
        raise SystemExit("precheck: a fills file is not R101's or the cost rows do not return its net — nothing is fetched")
    return out


# ---- a sample's frames and its validity (1)–(5): no d is computed here ------------------------------------------------------------------
def taker_legs(seg: str, f: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The coin's own taker leg (half the calibrated spread + the impact, bps a side) on each position's entry and exit day, from the
    cost rows `allbook.forward` loaded for R101 (`backtest.load_costs`; validity (4) holds them to R101's net)."""
    end = hb.spans()[seg][1]
    cols = pd.Index(sorted(f["symbol"].astype(str).unique()))
    C = bt.load_costs(pd.DatetimeIndex([], tz="UTC"), cols, end, 1.0)
    j = cols.get_indexer(f["symbol"].astype(str))

    def oth(ts):
        dpos = C.days.get_indexer(pd.DatetimeIndex(ts).floor("D"))
        return np.where(dpos >= 0, C.taker_leg[np.maximum(dpos, 0), j], np.nan)
    return oth(f["entry_t"]), oth(f["exit_t"])


def sample(seg: str, costs=None, expect: bool = True) -> dict:
    """One sample: R101's priced positions `f`, the legs with their fates `L`, the taker legs `oe` / `ox`, and validity (1)–(5)."""
    p = fills_path(seg)
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    saved = pd.read_parquet(p)
    f = saved.dropna(subset=["net_bps"]).reset_index(drop=True)
    oe, ox = (costs or taker_legs)(seg, f)
    L = ab.tape_legs(saved, strict=False)
    files = sorted((TAPE / seg).glob("*/*.parquet"))
    R = pd.concat([pd.read_parquet(q) for q in files], ignore_index=True) if files else pd.DataFrame(columns=["id", "leg", "sim"])
    for c in ("P", "cross_px", "src_age_s", "pre_px", "sha256", *RULES, *(f"{k}_s" for k in RULES)):
        if c not in R:
            R[c] = np.nan
    L = L.merge(R.drop(columns=[c for c in ("symbol", "s", "buy") if c in R]), on=["id", "leg"], how="left")
    has = L["sim"].notna()
    L["why_taker"] = np.where(~L["ok"], "the window crosses midnight", np.where(~has, "no file", np.where(~L["sim"].eq(True), "no print before 00:05", "")))
    L["sim"] = L["sim"].eq(True) & L["ok"]
    for k in RULES:                                                         # a leg without a file fills under no rule (`why_taker` keeps the reason)
        L[k] = L[k].eq(True)
    nd = L[L["ok"]].drop_duplicates(["symbol", "day"])
    clock = (L.loc[has, "pre_px"] - L.loc[has, "bar_px"]).abs() <= 1e-9 * L.loc[has, "bar_px"].abs()
    five = np.full(len(f), ab.TAKER_BPS)
    d_arith = float(np.abs(ab.reprice(f, f["entry_px"].to_numpy(), f["exit_px"].to_numpy(), five, five, oe, ox)["net_bps"].to_numpy() - f["net_bps"].to_numpy()).max()) if len(f) else np.inf
    E, X = (L[L["leg"] == k].set_index("id").reindex(f["id"]) for k in ("e", "x"))
    both = E["sim"].to_numpy(bool) & X["sim"].to_numpy(bool)
    L = L.merge(pd.concat([pd.DataFrame({"id": f["id"], "leg": "e", "taker_leg_bps": oe}), pd.DataFrame({"id": f["id"], "leg": "x", "taker_leg_bps": ox})]), on=["id", "leg"], how="left")
    v = {"sample": LABEL[seg], "fills_md5": md5, "fills_md5_as_registered": bool(md5 == FILLS_MD5[seg]) if expect else None, "rows": int(len(saved)), "positions": int(len(f)), "legs": int(len(L)),
         "legs_at_0005": int((pd.DatetimeIndex(L["s"]).strftime("%H:%M") == "00:05").sum()), "name_days": int(len(nd)), "files_share": float(has[nd.index].mean()) if len(nd) else 0.0,
         "clock_share": float(clock.mean()) if has.any() else 0.0, "arithmetic_max_abs_diff": d_arith, "both_legs_simulated": int(both.sum()), "both_share": float(both.mean()) if len(f) else 0.0,
         "taker_legs_by_reason": L.loc[L["why_taker"] != "", "why_taker"].value_counts().to_dict(), "wait_min": 15, "notional": ab.NOTIONAL}
    v["status"] = "PASS" if ((not expect or v["fills_md5_as_registered"]) and v["files_share"] >= MIN_FILES and v["clock_share"] >= MIN_CLOCK and np.isfinite(d_arith) and d_arith <= ARITH
                             and v["both_share"] >= MIN_BOTH) else "FAIL"
    return {"seg": seg, "f": f, "L": L, "oe": oe, "ox": ox, "validity": v}


# ---- the statistic, the pooled row, the sentence ---------------------------------------------------------------------------------------
def paired(F: dict) -> pd.DataFrame:
    """One row a position: R101's taker numbers and, per fill rule, the maker's — d_<rule> = the maker's hedged net − the taker's."""
    f = F["f"]
    T = pd.DataFrame({"sample": LABEL[F["seg"]], "id": f["id"].to_numpy(), "t": pd.DatetimeIndex(f["t"]), "entry_t": pd.DatetimeIndex(f["entry_t"]), "symbol": f["symbol"].astype(str).to_numpy(),
                      "size": f["size"].to_numpy(float), "net_bps": f["net_bps"].to_numpy(float), "hn_taker": f["hedged_net_bps"].to_numpy(float), "gross_taker": f["gross_bps"].to_numpy(float),
                      "fee_taker": f["fee_bps"].to_numpy(float), "other_taker": f["other_cost_bps"].to_numpy(float)})
    for k, b in ab.maker_books(f, F["L"], F["oe"], F["ox"]).items():
        T[f"hn_{k}"], T[f"gross_{k}"], T[f"fee_{k}"], T[f"other_{k}"] = b["hedged_net_bps"].to_numpy(float), b["gross_bps"].to_numpy(float), b["fee_bps"].to_numpy(float), b["other_cost_bps"].to_numpy(float)
        T[f"fill_e_{k}"], T[f"fill_x_{k}"] = b["fill_e"].to_numpy(bool), b["fill_x"].to_numpy(bool)
        T[f"d_{k}"] = T[f"hn_{k}"] - T["hn_taker"]
    return T


def stat(T: pd.DataFrame, x: np.ndarray, days: pd.DatetimeIndex, mid: pd.Timestamp) -> dict:
    """`allbook.hedged_stats` on a per-position number x (it takes hedged net and subtracts the hedge's 4: x + 4 goes in, the mean of x
    comes out) — the day-clustered HAC with the 7-day cap's lags, the two parts split at `mid`."""
    return ab.hedged_stats(T[["t", "size", "net_bps"]].assign(hedged_net_bps=np.asarray(x, dtype=float) + ab.HEDGE_BPS), days, mid)


def verdict107(d_vb: float, se_vb: float, means_vb: list[float], d_at: float) -> str:
    """The registration's ONE sentence on the pooled paired means: VOLUME-BEYOND (the strictest) and AT-TOUCH (the rule that fills most)."""
    if not (np.isfinite(d_vb) and np.isfinite(se_vb) and se_vb > 0 and np.isfinite(d_at)):
        return "NOT READ"
    if d_vb >= PAYS and d_vb - 1.96 * se_vb > 0 and all(np.isfinite(m) and m > 0 for m in means_vb):
        return WORDS[0]
    if d_at <= 0 and d_vb < PAYS:
        return WORDS[1]
    return WORDS[2]


def rows_of(T: dict[str, pd.DataFrame], S: dict, col) -> tuple[list[dict], dict | None]:
    """Per fill rule: the samples' rows of `col(T_s, rule)` and the pooled row (None unless all three samples are there)."""
    out = {}
    for k in RULES:
        rr = [{"sample": LABEL[s], "rule": RULES[k], **stat(T[s], col(T[s], k), hb._days(S[s][0], S[s][1]), S[s][2])} for s in T]
        out[k] = (rr, {"sample": "POOLED", "rule": RULES[k], **hb.pooled(rr)} if len(T) == len(SAMPLES) else None)
    return out


def _table(R: dict) -> pd.DataFrame:
    rows = []
    for k in RULES:
        rr, p = R[k]
        rows += [{"rule": r["rule"], "sample": r["sample"], "positions": r["trades"], "mean": r["mean"], "se": r["se"], "t": r["t"], "first part": r["first_half"], "last part": r["last_half"]} for r in rr]
        if p:
            rows.append({"rule": p["rule"], "sample": "POOLED", "positions": p["trades"], "mean": p["mean"], "se": p["se"], "t": p["t"]})
    return pd.DataFrame(rows)


# ---- the described rows (deciding nothing) -------------------------------------------------------------------------------------------
def leg_rows(L: pd.DataFrame, label: str) -> pd.DataFrame:
    """(b), (c): per leg kind and rule — the fill share; the filled legs' price against the 00:05 close and against the window's last
    print; the unfilled legs' drift and what crossing then costs. Signs: + is better for the book than the taker's leg at the close."""
    rows = []
    for leg, name in (("e", "the entry's sell"), ("x", "the exit's buy")):
        g = L[(L["leg"] == leg) & L["sim"]]
        sgn = np.where(g["buy"].to_numpy(bool), -1.0, 1.0)                   # a sell gains when its price is higher, a buy when lower
        P, bar, cross = (g[c].to_numpy(float) for c in ("P", "bar_px", "cross_px"))
        n_all = int((L["leg"] == leg).sum())
        for k in RULES:
            fl = g[k].eq(True).to_numpy()
            rows.append({"sample": label, "leg": name, "rule": RULES[k], "legs": n_all, "simulated": int(len(g)), "fill share of all legs": float(fl.sum() / n_all) if n_all else np.nan,
                         "fill share of simulated": float(fl.mean()) if len(g) else np.nan,
                         "filled: resting price vs the 00:05 close (bps)": float((sgn * (P / bar - 1) * 1e4)[fl].mean()) if fl.any() else np.nan,
                         "filled: the price 15 min on vs the fill (bps, − = adverse)": float((-sgn * (cross / P - 1) * 1e4)[fl].mean()) if fl.any() else np.nan,
                         "filled: seconds to the fill (median)": float(g.loc[fl, f"{k}_s"].median()) if fl.any() else np.nan,
                         "unfilled: the crossing price vs the 00:05 close (bps)": float((sgn * (cross / bar - 1) * 1e4)[~fl].mean()) if (~fl).any() else np.nan,
                         "unfilled: the taker leg then paid (bps, fee 5 + spread and impact)": float(ab.TAKER_BPS + g.loc[~fl, "taker_leg_bps"].mean()) if (~fl).any() else np.nan})
    return pd.DataFrame(rows)


def by_tier(T: pd.DataFrame, w: pd.DataFrame | None) -> pd.DataFrame:
    """(e): the positions by the entry day's turnover tier (R101 (e)'s: the wide file's dollar volume; a name it does not hold is the last row)."""
    f = T.copy()
    f["day"] = pd.DatetimeIndex(f["entry_t"]).floor("D").as_unit("ns")
    if w is None:
        f["dollar_vol"] = np.nan
    else:
        w = w[["symbol", "day", "dollar_vol"]].assign(symbol=lambda x: x["symbol"].astype(str), day=lambda x: pd.DatetimeIndex(pd.to_datetime(x["day"], utc=True)).as_unit("ns"))
        f = f.merge(w.drop_duplicates(["symbol", "day"]), on=["symbol", "day"], how="left")
    f["tier"] = pd.cut(f["dollar_vol"], cx.TIER_EDGES, labels=cx.TIER_LABELS, right=False).astype(object).where(f["dollar_vol"].notna(), "no wide row")
    g = f.groupby("tier").agg(positions=("id", "size"), taker_other_cost=("other_taker", "mean"), **{f"d {RULES[k]}": (f"d_{k}", "mean") for k in RULES},
                              **{f"both legs filled {RULES[k]}": (f"both_{k}", "mean") for k in ("vol", "at")}).reindex([*cx.TIER_LABELS, "no wide row"]).dropna(subset=["positions"])
    return g.assign(share=lambda x: x["positions"] / x["positions"].sum()).reset_index()


def describe(F: dict[str, dict], T: dict[str, pd.DataFrame], S: dict, head: list[str]) -> str:
    """The rows (a)–(h) on the samples in `T` (all three on a PASS; the passing ones on a VOID — they then say nothing)."""
    show = lambda d_, k_=2: d_.round(k_).to_markdown(index=False) if len(d_) else "—"            # noqa: E731
    R = rows_of(T, S, lambda t, k: t[f"d_{k}"])
    a = _table(R)
    years = []
    for s, t in T.items():
        days = hb._days(S[s][0], S[s][1])
        for y in sorted(set(days.year)):
            d = days[days.year == y]
            m = pd.DatetimeIndex(t["t"]).year == y
            years.append({"sample": LABEL[s], "year": int(y), "positions": int(m.sum()), **{f"d {RULES[k]}": stat(t[m], t.loc[m, f"d_{k}"], d, d[0])["mean"] for k in RULES},
                          "se (VOLUME-BEYOND)": stat(t[m], t.loc[m, "d_vol"], d, d[0])["se"]})
    years = pd.DataFrame(years)
    fills = pd.DataFrame([{"sample": LABEL[s], "rule": RULES[k], "the entry's sell filled": float(t[f"fill_e_{k}"].mean()), "the exit's buy filled": float(t[f"fill_x_{k}"].mean()),
                           "both": float((t[f"fill_e_{k}"] & t[f"fill_x_{k}"]).mean()), "neither": float((~t[f"fill_e_{k}"] & ~t[f"fill_x_{k}"]).mean())} for s, t in T.items() for k in RULES])
    legs = pd.concat([leg_rows(F[s]["L"], LABEL[s]) for s in T], ignore_index=True)
    allT = pd.concat(list(T.values()), ignore_index=True)
    parts = pd.DataFrame([{"sample": lab, "rule": RULES[k], "positions": int(len(t)), "fee saved": float((t["fee_taker"] - t[f"fee_{k}"]).mean()), "spread and impact saved": float((t["other_taker"] - t[f"other_{k}"]).mean()),
                           "price (gross, maker − taker)": float((t[f"gross_{k}"] - t["gross_taker"]).mean()), "d": float(t[f"d_{k}"].mean())}
                          for lab, t in [*((LABEL[s], t) for s, t in T.items()), *([("POOLED", allT)] if len(T) == len(SAMPLES) else [])] for k in RULES])
    for k in ("vol", "at"):
        allT[f"both_{k}"] = allT[f"fill_e_{k}"] & allT[f"fill_x_{k}"]
    tiers = by_tier(allT, pd.read_parquet(cost.DAILY_WIDE) if Path(cost.DAILY_WIDE).exists() else None)
    lv = rows_of(T, S, lambda t, k: t[f"hn_{k}"] - ab.HEDGE_BPS)
    tk = [{"sample": LABEL[s], **stat(T[s], T[s]["hn_taker"] - ab.HEDGE_BPS, hb._days(S[s][0], S[s][1]), S[s][2])} for s in T]
    tk = [*tk, *([{"sample": "POOLED", **hb.pooled(tk)}] if len(T) == len(SAMPLES) else [])]
    level = pd.concat([pd.DataFrame([{"rule": "R101's taker (beside)", "sample": r["sample"], "positions": r["trades"], "mean": r["mean"], "se": r["se"], "t": r["t"]} for r in tk]),
                       _table(lv).drop(columns=["first part", "last part"], errors="ignore")], ignore_index=True)
    x15 = _table(rows_of(T, S, lambda t, k: t[f"d_{k}"] + 0.5 * (t["other_taker"] - t[f"other_{k}"])))
    why = pd.DataFrame([{"sample": LABEL[s], "legs": int(len(F[s]["L"])), **F[s]["validity"]["taker_legs_by_reason"]} for s in T]).fillna(0)
    for name, d in (("paired", a), ("by_year", years), ("fill_shares", fills), ("legs", legs), ("parts", parts), ("by_tier", tiers), ("level", level), ("costs_x1_5", x15), ("taker_legs_by_reason", why)):
        d.to_csv(OUT / f"{name}.csv", index=False)
    pd.concat(list(T.values()), ignore_index=True).to_parquet(OUT / "positions.parquet", index=False)
    pd.concat([F[s]["L"].assign(sample=LABEL[s]) for s in T], ignore_index=True).to_parquet(OUT / "legs.parquet", index=False)
    md = [*head,
          "\nWords: a *position* is R101's — one coin sold short at 00:05 UTC with 10,000 USDT and bought back at a later 00:05. *Crossing* (R101's taker): both orders hit the book at the 00:05 close, 5 bps a side "
          "+ the coin's half-spread and impact. *Resting*: each order rests at the touch for fifteen minutes; filled → the resting price and 2 bps; not filled → it crosses at the window's last print, 5 bps and the "
          "coin's taker cost. **d = resting − crossing on the same position** (bps of 10,000; the funding and the hedge are the same on both sides and cancel). The fill rules from strictest to kindest: "
          "VOLUME-BEYOND (the opposite side traded the order's own quantity strictly beyond its price), VOLUME-AT (at or beyond), THROUGH (one print strictly beyond), AT-TOUCH (THROUGH, or the quantity at the price).\n",
          "\n## (a) d per sample and pooled, the four rules (se: day-clustered; parts: " + "; ".join(f"{LABEL[s]} = {PARTS[s][0]} / {PARTS[s][1]}" for s in T) + ")\n", show(a), "\n",
          "\n### (a) By calendar year (the mean of d)\n", show(years), "\n",
          "\n## (b) The share of positions whose leg filled\n", show(fills, 3), "\n",
          "\n## (c) The legs: filled against the close and fifteen minutes on; unfilled: the drift and the cost\n", show(legs, 3), "\n",
          "\n## (d) d's parts (bps a position; fee saved + spread and impact saved + price = d)\n", show(parts), "\n",
          "\n## (e) By the entry day's turnover tier\n", show(tiers, 3), "\n",
          "\n## (f) The maker book's LEVEL per rule, hedged net − 4, beside the taker's — a described row, it carries no word\n", show(level), "\n",
          "\n## (g) d with the taker legs' spread and impact × 1.5 (both books)\n", show(x15), "\n",
          "\n## (h) The legs executed as R101's own taker leg, by reason\n", show(why, 0), "\n"]
    (OUT / "read.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)
    return "\n".join(md)


# ---- the read ----------------------------------------------------------------------------------------------------------------------------
def read(costs=None, expect: bool = True) -> dict:
    guard()
    OUT.mkdir(parents=True, exist_ok=True)
    S = hb.spans()
    F = {}
    for s in SAMPLES:                                                       # validity on ALL THREE before any d exists
        print(f"{LABEL[s]}: the positions, the cost rows, the legs' fates…", flush=True)
        F[s] = sample(s, costs, expect)
    v = {"registration": REG, "samples": {s: F[s]["validity"] for s in SAMPLES}, "cost_md5": hb._md5(cost.DAILY_WIDE) if Path(cost.DAILY_WIDE).exists() else None}
    ok = [s for s in SAMPLES if F[s]["validity"]["status"] == "PASS"]
    v["status"] = "PASS" if len(ok) == len(SAMPLES) else "FAIL"
    (OUT / "validity.json").write_text(json.dumps(v, indent=1, default=str))
    print(json.dumps(v, indent=1, default=str), flush=True)
    if v["status"] != "PASS":
        bad = ", ".join(LABEL[s] for s in SAMPLES if s not in ok)
        (OUT / "gate.json").write_text(json.dumps({"registration": REG, "verdict": "VOID", "why": f"validity failed on {bad}", "validity": "FAIL"}, indent=1))
        print(f"validity FAIL on {bad} — the sentence is VOID; wrote {OUT}/", flush=True)
        head = [f"# {REG} — **VOID**: validity failed on {bad} (`validity.json`). No sentence, no pooled row, no ledger row.\n",
                "\n**The rows below are the passing samples', described as the registration says — they say nothing.**\n" if ok else "\nNo sample passed: nothing is described.\n"]
        if ok:
            describe({s: F[s] for s in ok}, {s: paired(F[s]) for s in ok}, S, head)
        else:
            (OUT / "read.md").write_text("\n".join(head))
        raise SystemExit(2)

    T = {s: paired(F[s]) for s in SAMPLES}
    R = rows_of(T, S, lambda t, k: t[f"d_{k}"])
    (vb, pvb), (_, pat) = R["vol"], R["at"]
    word = verdict107(pvb["mean"], pvb["se"], [r["mean"] for r in vb], pat["mean"])
    g = {"registration": REG, "verdict": word, "D_VB": pvb, "D_AT": pat, "samples_VB": vb, "bars": {"pays_bps": PAYS, "z": 1.96}, "pooled": {RULES[k]: R[k][1] for k in RULES}, "validity": "PASS"}
    (OUT / "gate.json").write_text(json.dumps(g, indent=1, default=str))
    bt.READS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"read_at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "registration": REG, "fold": [LABEL[s] for s in SAMPLES],
                  "strategy": "histmaker: R101's saved positions resting instead of crossing, the paired difference, VOLUME-BEYOND and AT-TOUCH",
                  "params": json.dumps({"wait_min": 15, "pays_bps": PAYS, "rules": list(RULES.values()), "fills_md5": FILLS_MD5})}).to_csv(bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    line = (f"{REG}: **{word}** — resting minus crossing on the same {pvb['trades']:,} positions: VOLUME-BEYOND {pvb['mean']:+.1f} bps a position (se {pvb['se']:.1f}; the bar +{PAYS:g} and clear of zero; "
            + ", ".join(f"{r['sample']} {r['mean']:+.1f}" for r in vb) + f"); AT-TOUCH {pat['mean']:+.1f} (se {pat['se']:.1f})")
    print(line, flush=True)
    head = [f"# {REG} — R101's 3,400 saved positions resting instead of crossing: the paired difference, read once\n",
            f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · validity PASS on all three samples (`validity.json`)\n", f"\n## The sentence\n\n{line}\n"]
    describe(F, T, S, head)
    return g


def redescribe(costs=None, expect: bool = True) -> str:
    """The described rows again from the files the read used (no guard: it reads no cell the read has not; it needs the read's PASS)."""
    g = json.loads((OUT / "gate.json").read_text())
    if g.get("validity") != "PASS":
        raise SystemExit(f"{REG}: no PASS read on disk — nothing to describe")
    S = hb.spans()
    F = {s: sample(s, costs, expect) for s in SAMPLES}
    T = {s: paired(F[s]) for s in SAMPLES}
    R = rows_of(T, S, lambda t, k: t[f"d_{k}"])
    if not (np.isclose(R["vol"][1]["mean"], g["D_VB"]["mean"]) and np.isclose(R["at"][1]["mean"], g["D_AT"]["mean"])):
        raise SystemExit(f"{REG}: the rows recomputed are not the gate's on disk")
    return describe(F, T, S, [f"# {REG} — R101's 3,400 saved positions resting instead of crossing: the paired difference, read once\n",
                              f"described again {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC from the read's files; the sentence on disk (`gate.json`): **{g['verdict']}**\n"])


def main(action: str, sample_: str | None = None, workers: int = 6) -> None:
    if action == "fetch":
        fetch(sample_, workers)
    elif action == "precheck":
        precheck()
    elif action == "describe":
        redescribe()
    else:
        read()
