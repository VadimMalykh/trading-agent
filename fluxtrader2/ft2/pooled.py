"""R108 (docs/PLAN.md §8): the two POOLED sentences of R99's unchanged one-day short book over F6 + F7 — `ft2 pooled read | order`.

Written 2026-12-06 after the registration's commit, tested on planted frames only (tests/test_p8_f6next.py). Read ONCE, in F7's
session (on or after 2027-10-01 10:00 UTC), after F7's own reads. Nothing here builds, fetches or prices: the four books — each fold's
sixty (R99 (D)'s own positions) and each fold's next sixty (`f6next.book_tier`) — are files their sessions saved, checked by md5
against the fold's record (`ft2/r108_f6.json`, `ft2/r108_f7.json`: written by the session, committed).

statistic  per fold and tier R91's (`allbook.hedged_stats`: the mean of hedged net − 4 a position, day-clustered HAC, the cap's lags).
           P60  = the sixty's positions of F6 and F7 together; se = √Σ(n_s · se_s)² / Σ n_s over the two folds (`histbook.pooled`,
                  R101's formula).
           P120 = both tiers' and both folds' positions: inside a fold the two tiers go into ONE day-clustered HAC
                  (`f6next.fold_rows`' third row), then the two folds by the same formula.
gate       each sentence: CLEARS if the pooled mean > 0 AND t ≥ 2.05 AND each fold's own mean of that sentence's positions > 0;
           FAILS if mean + 1.96 se < 0; NOT DETECTABLE otherwise (`verdict`).
validity   (0) `guard`: the block without DRAFT; (R99, F6) and F7's own R99-form row in the ledger, (R108, F6+F7) not; the session's
           hour passed. (1)–(4) `fold_validity`, from each fold's record and the books' own validity files: the lists by md5 and the
           next sixty's ranks 1–60 the frozen member list; the builds PASS; per tier R99's (1)–(2); the fills by md5 — nothing
           re-run. A void TIER voids P120 and leaves P60 standing; a void FOLD voids both.
`F7_REG` — the registration F7's session reads R99's form under — does not exist yet (F7's block is written in the F6 session): until
it is named here, `read` refuses. F7's folders in `SPEC` are where F7's session code is to save its two books.
Not written yet (F7's session's, no number of them is a sentence): the pooled rows at 2,500 a side and at costs × 1.5, R99 (E)'s maker
rows pooled, the rule with R104's +20 % stop.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import allbook as ab
from . import backtest as bt
from . import f6, f6next

REG, FOLD = "R108", "F6+F7"
OUT = Path("output/pooled/r108")
HERE = Path(__file__).parent
T_BAR = 2.05                                                 # 5 % one-sided over the two pooled sentences, P60's first look (R99 (D) at 2.39) counted
F7_START, F7_END = pd.Timestamp("2027-03-18", tz="UTC"), pd.Timestamp("2027-09-14", tz="UTC")
SESSION = pd.Timestamp("2027-10-01 10:00", tz="UTC")         # F7's last bar passed and September's funding file published (decision DI's lesson)
F7_REG: str | None = None                                    # F7's own registration of R99's form: named in the F6 session, before any F7 bar
MIN_DAYS, MIN_PRICED = ab.MIN_DAYS99, 0.95
SPEC = {"F6": {"start": ab.F6_START, "end": ab.F6_END, "sixty": ab.OUT / ab.NAME99, "next": ab.OUT / f6next.NAME, "record": HERE / f6next.RECORD},
        "F7": {"start": F7_START, "end": F7_END, "sixty": ab.OUT / "r99_f7", "next": ab.OUT / "r108_f7_n60", "record": HERE / "r108_f7.json"}}
TIERS = ("sixty", "next")


def _reads() -> pd.DataFrame:
    return pd.read_csv(bt.READS) if bt.READS.exists() else pd.DataFrame(columns=["registration", "fold"])


def _has(r: pd.DataFrame, reg: str | None, fold: str) -> bool:
    return reg is not None and bool(((r["registration"] == reg) & (r["fold"] == fold)).any())


def guard(registration: str = REG) -> None:
    m = re.search(rf"^### {registration} .*$", bt.PLAN.read_text(), flags=re.M) if bt.PLAN.exists() else None
    if not m:
        raise SystemExit(f"no '### {registration} ' block in {bt.PLAN}: write the registration before the read")
    if "DRAFT" in m.group(0):
        raise SystemExit(f"{registration}'s heading says DRAFT")
    if pd.Timestamp.now("UTC") < max(F7_END, SESSION):
        raise SystemExit(f"{registration} is read once, in F7's session on or after {SESSION:%Y-%m-%d %H:%M} UTC (F7's last bar {F7_END:%Y-%m-%d}; September's funding file) — a look is the read")
    if F7_REG is None:
        raise SystemExit(f"{registration}: F7's own registration of R99's form is not named (pooled.F7_REG) — it is written in the F6 session, before any F7 bar")
    r = _reads()
    for reg, fold in (("R99", "F6"), (F7_REG, "F7")):
        if not _has(r, reg, fold):
            raise SystemExit(f"{registration} is read after F7's own reads: no ({reg}, {fold}) row in {bt.READS}")
    if _has(r, registration, FOLD):
        raise SystemExit(f"{registration} has already read {FOLD} ({bt.READS}): once")


# ---- validity (1)–(4) ------------------------------------------------------------------------------------------------------------------
def book_ok(folder: Path) -> dict:
    """R99's validity (1)–(2) as the book's own read wrote it."""
    p = folder / "validity_book.json"
    v = json.loads(p.read_text()) if p.exists() else {}
    out = {"status": v.get("status"), "decision_days_n10": v.get("decision_days_n10"), "priced_share": v.get("priced_share"), "overlapping_positions": v.get("overlapping_positions"),
           "holds_whole_days": v.get("holds_whole_days")}
    out["ok"] = bool(out["status"] == "PASS" and (out["decision_days_n10"] or 0) >= MIN_DAYS and (out["priced_share"] or 0) >= MIN_PRICED and out["overlapping_positions"] == 0 and out["holds_whole_days"] is True)
    return out


def fold_validity(fold: str, spec: dict | None = None) -> dict:
    """One fold: its record (committed in ft2/), the lists it names by md5, the builds, each tier's book and its fills by md5.
    `sixty_ok` False voids the fold (both sentences); `next_ok` False voids the tier (P120 only)."""
    s = (spec or SPEC)[fold]
    rec = json.loads(Path(s["record"]).read_text()) if Path(s["record"]).exists() else None
    v: dict = {"fold": fold, "record": str(s["record"]), "record_exists": rec is not None}
    if rec is None:
        return {**v, "sixty_ok": False, "next_ok": False}
    here = Path(s["record"]).parent
    md5 = lambda names: {k: (f6._md5(here / k) if (here / k).exists() else None) for k in (names or {})}      # noqa: E731
    val, fills = rec.get("validity", {}), rec.get("fills_md5", {})
    v["members_lists_as_recorded"] = bool(rec.get("members_md5")) and md5(rec.get("members_md5")) == rec.get("members_md5")
    v["next_lists_as_recorded"] = bool(rec.get("lists_md5")) and md5(rec.get("lists_md5")) == rec.get("lists_md5")
    v["top_60_is_the_frozen_member_list"] = rec.get("top_60_is_the_frozen_member_list") is True
    v["builds"] = {"sixty": val.get("sixty_build"), "next": val.get("next_build")}
    for k in TIERS:
        p = Path(s[k]) / "fills.parquet"
        v[k] = {**book_ok(Path(s[k])), "fills_md5_as_recorded": p.exists() and fills.get(k) is not None and f6._md5(p) == fills.get(k)}
    v["sixty_ok"] = bool(v["members_lists_as_recorded"] and v["builds"]["sixty"] == "PASS" and v["sixty"]["ok"] and v["sixty"]["fills_md5_as_recorded"])
    v["next_ok"] = bool(v["sixty_ok"] and v["next_lists_as_recorded"] and v["top_60_is_the_frozen_member_list"] and v["builds"]["next"] == "PASS" and v["next"]["ok"] and v["next"]["fills_md5_as_recorded"])
    return v


# ---- the statistic and the gate --------------------------------------------------------------------------------------------------------
def fold_stat(books: list[pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """One fold's row of a sentence: the given books' priced positions in ONE day-clustered HAC over the fold's days."""
    f = pd.concat([b.dropna(subset=["net_bps"]) for b in books], ignore_index=True)
    g = ab.hedged_stats(f, pd.date_range(start, end - pd.Timedelta(1, "ns"), freq="D"))
    return {k: g[k] for k in ("trades", "mean", "se", "t")}


def pool(rows: list[dict]) -> dict:
    from .histbook import pooled
    return pooled(rows)


def verdict(mean: float, se: float, fold_means: list[float]) -> str:
    if not (np.isfinite(mean) and np.isfinite(se) and se > 0):
        return "NOT DETECTABLE"
    if mean > 0 and mean / se >= T_BAR and all(np.isfinite(x) and x > 0 for x in fold_means):
        return "CLEARS"
    return "FAILS" if mean + 1.96 * se < 0 else "NOT DETECTABLE"


def sentence(per_fold: dict[str, dict]) -> dict:
    p = pool(list(per_fold.values()))
    return {**p, "folds": per_fold, "verdict": verdict(p["mean"], p["se"], [r["mean"] for r in per_fold.values()])}


def read(spec: dict | None = None, guarded: bool = True) -> dict:
    """Validity first; then P60 and P120, the ledger's ONE row (R108, F6+F7), the described rows of the positions."""
    from . import f6rows
    from .__main__ import PAIRS
    spec = spec or SPEC
    if guarded:
        guard()
    OUT.mkdir(parents=True, exist_ok=True)
    V = {k: fold_validity(k, spec) for k in spec}
    void60, void120 = not all(v["sixty_ok"] for v in V.values()), not all(v["next_ok"] for v in V.values())
    rep: dict = {"registration": REG, "fold": FOLD, "t_bar": T_BAR, "validity": V, "P60": "VOID" if void60 else None, "P120": "VOID" if (void60 or void120) else None}
    if void60:
        (OUT / "gate.json").write_text(json.dumps(rep, indent=1, default=str))
        print(f"validity FAIL — a fold is void: both sentences are VOID, nothing is summarised; wrote {OUT}/gate.json", flush=True)
        raise SystemExit(2)
    F = {k: {t: pd.read_parquet(Path(s[t]) / "fills.parquet") for t in (TIERS if not void120 else TIERS[:1])} for k, s in spec.items()}
    rep["P60"] = sentence({k: fold_stat([F[k]["sixty"]], spec[k]["start"], spec[k]["end"]) for k in spec})
    if not void120:
        rep["P120"] = sentence({k: fold_stat([F[k]["sixty"], F[k]["next"]], spec[k]["start"], spec[k]["end"]) for k in spec})
    (OUT / "gate.json").write_text(json.dumps(rep, indent=1, default=str))
    if guarded:
        bt.READS.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"read_at": f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC", "registration": REG, "fold": [FOLD], "strategy": "pooled: R99's one-day book over F6 + F7, the sixty (P60) and the 120 names (P120)",
                      "params": json.dumps({"t_bar": T_BAR, "P120": "VOID" if void120 else "read"})}).to_csv(bt.READS, mode="a", header=not bt.READS.exists(), index=False)
    # described — deciding nothing
    tab, why = [], []
    for k, s in spec.items():
        days = pd.date_range(s["start"], s["end"] - pd.Timedelta(1, "ns"), freq="D")
        for t, f in F[k].items():
            p = f6rows.parts(f, days).iloc[0].to_dict()
            pr = f.dropna(subset=["net_bps"])
            tab.append({"fold": k, "tier": t, **p, "share_on_the_twelve": float(pr["symbol"].astype(str).isin(set(PAIRS)).mean()) if len(pr) else np.nan})
            why.append(ab.book_rows(f, days, days[0] + ab.HALF)[1].assign(fold=k, tier=t))
    tab, why = pd.DataFrame(tab), pd.concat(why, ignore_index=True)
    tab.to_csv(OUT / "parts.csv", index=False)
    why.to_csv(OUT / "exits.csv", index=False)

    def line(name: str, g) -> str:
        if not isinstance(g, dict):
            return f"\n## {name} — **VOID** (validity; see gate.json)\n"
        folds_ = "; ".join(f"{k} {r['mean']:+.1f} (se {r['se']:.1f}, {r['trades']} positions)" for k, r in g["folds"].items())
        return f"\n## {name} — **{g['verdict']}**: {g['mean']:+.1f} bps a position (se {g['se']:.1f}, t {g['t']:+.2f}; the bar t ≥ {T_BAR}) on {g['trades']} positions — {folds_}\n"
    md = [f"# {REG} — R99's one-day short book pooled over F6 + F7 (`ft2 pooled read`)\n", f"generated {pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M} UTC · hedged net − {ab.HEDGE_BPS:g} bps a position = USDT at 10,000\n",
          line("P60 — the sixty", rep["P60"]), line("P120 — the 120 names", rep["P120"]),
          "\n## Described (decides nothing): per fold and tier\n", tab.round(3).to_markdown(index=False), "\n", "\n### The exits by clause (mean = hedged net − 4)\n", why.round(3).to_markdown(index=False), "\n"]
    (OUT / "read.md").write_text("\n".join(md))
    print("\n".join(md[:4]), flush=True)
    return rep


def order() -> dict:
    """Any day, reads no bar: what the ledger and the disk hold of the read's conditions."""
    r = _reads()
    rep = {"session_on_or_after": f"{SESSION:%Y-%m-%d %H:%M} UTC", "F7_registration_named": F7_REG, "ledger": {"(R99, F6)": _has(r, "R99", "F6"), f"({F7_REG}, F7)": _has(r, F7_REG, "F7"), f"({REG}, {FOLD})": _has(r, REG, FOLD)},
           "records_in_ft2": {k: Path(s["record"]).exists() for k, s in SPEC.items()}, "books_on_disk": {k: {t: (Path(s[t]) / "fills.parquet").exists() for t in TIERS} for k, s in SPEC.items()}}
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def main(action: str) -> None:
    {"read": read, "order": order}[action]()
