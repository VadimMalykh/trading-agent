"""DE3 (clx)(b) — is TradingView's market cap as-of-the-day or today's supply written backwards? LABEL-FREE.

Implied supply = TradingView's daily cap ÷ the name's daily price LEVEL (`px` of its own cost row). No return, no forecast, no label;
every day at or after 2026-09-15 is dropped before anything is computed (F6 is not looked at).

(A) every member coin with a series: does the implied supply move over its span at all?
(B) the frozen unlock lists (`ft2/unlocks_f12.csv`, `unlocks_f34.csv`): the supply's step across the unlock day against the tokens unlocked.

Run on the work VM:  python scripts/de3_capcheck.py   →  output/de3/capcheck.{md,json}, capcheck_{coins,events}.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ft2 import coinbase  # noqa: E402

CUT = pd.Timestamp("2026-09-15", tz="UTC")            # F6 is not looked at
WIN = 7                                                # days each side of an unlock day (the day itself left out)
OUT = ROOT / "output" / "de3"


def utc_day(x) -> pd.DatetimeIndex:
    d = pd.to_datetime(x, utc=True)
    return pd.DatetimeIndex(d).normalize()


def prices() -> pd.DataFrame:
    """day × base: the price of ONE token (the contract's 1000× / 1M× multiple divided out); the first contract of a base wins."""
    frames = []
    for f in ("cost_daily_wide.parquet", "cost_daily.parquet", "cost_daily_pre.parquet"):
        p = ROOT / "data" / f
        if not p.exists():
            continue
        try:
            d = pd.read_parquet(p, columns=["symbol", "day", "px"])
        except Exception:                                # a file without `px`
            continue
        frames.append(d)
    d = pd.concat(frames, ignore_index=True).dropna(subset=["px"])
    d["day"] = utc_day(d["day"])
    d = d[(d["day"] < CUT) & (d["px"] > 0)]
    d["symbol"] = d["symbol"].astype(str)
    d = d[d["symbol"].str.endswith("USDT")]
    d["base"] = d["symbol"].map(coinbase.base)
    d["tok"] = d["px"] / d["symbol"].map(coinbase.mult_of)
    d = d.sort_values(["base", "day", "symbol"]).drop_duplicates(["base", "day"])
    return d.pivot(index="day", columns="base", values="tok")


def implied(px: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    caps = pd.read_parquet(ROOT / "output" / "tv1" / "caps_wide.parquet")
    caps.index = utc_day(caps.index)
    m = pd.read_csv(ROOT / "output" / "tv1" / "series_by_base.csv")
    m = m[m["tv"].notna() & m["tv"].isin(caps.columns) & m["base"].isin(px.columns)]
    S = {}
    for b, tv in zip(m["base"], m["tv"]):
        c = caps[tv].dropna()
        c = c[c.index < CUT]
        s = (c / px[b].reindex(c.index)).dropna()
        s = s[(s > 0) & np.isfinite(s)]
        if len(s):
            S[b] = s
    return pd.DataFrame(S), m.set_index("base")


def coins_table(S: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for b in S.columns:
        s = S[b].dropna()
        if len(s) < 60:
            rows.append({"base": b, "days": len(s), "kind": "short"})
            continue
        w = s.rolling(7, min_periods=4).median().dropna()
        first, last = float(w.iloc[:14].median()), float(w.iloc[-14:].median())
        span = float(w.max() / w.min())
        steps = int((np.abs(np.log(w).diff(7)) > 0.02).sum())
        kind = "flat" if span < 1.02 else ("drift" if span < 1.10 else "moves")
        rows.append({"base": b, "days": len(s), "first": str(s.index[0].date()), "last_over_first": last / first, "max_over_min": span,
                     "days_with_a_2pct_week_step": steps, "kind": kind, "valid_today": bool(m.loc[b, "valid"])})
    return pd.DataFrame(rows)


def events_table(S: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f in ("unlocks_f12.csv", "unlocks_f34.csv"):
        e = pd.read_csv(ROOT / "ft2" / f)
        for r in e.itertuples():
            b = coinbase.base(str(r.perp))
            day = pd.Timestamp(r.day)
            day = (day.tz_localize("UTC") if day.tzinfo is None else day.tz_convert("UTC")).normalize()
            row = {"list": f[8:11], "perp": r.perp, "base": b, "day": str(day.date()), "tokens": float(r.tokens), "today": r.today, "has_series": b in S.columns}
            if b in S.columns:
                s = S[b].dropna()
                a = s[(s.index >= day - pd.Timedelta(days=WIN)) & (s.index < day)]
                z = s[(s.index > day) & (s.index <= day + pd.Timedelta(days=WIN))]
                if len(a) >= 3 and len(z) >= 3:
                    sa, sz = float(a.median()), float(z.median())
                    row.update(before=sa, after=sz, step=sz - sa, step_pct=100 * (sz / sa - 1), tokens_pct=100 * float(r.tokens) / sa,
                               step_over_tokens=(sz - sa) / float(r.tokens) if r.tokens else np.nan)
            rows.append(row)
    return pd.DataFrame(rows).drop_duplicates(["perp", "day", "tokens"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    px = prices()
    assert px.index.max() < CUT
    S, m = implied(px)
    C, E = coins_table(S, m), events_table(S)
    C.to_csv(OUT / "capcheck_coins.csv", index=False)
    E.to_csv(OUT / "capcheck_events.csv", index=False)
    k = C["kind"].value_counts().to_dict()
    ev = E[E.get("step_over_tokens").notna()] if "step_over_tokens" in E else E.iloc[:0]
    big = ev[ev["tokens_pct"] >= 1.0]                     # an unlock of ≥ 1 % of the implied supply: a step that can be seen through price noise
    r = big["step_over_tokens"]
    res = {
        "last_price_day": str(px.index.max().date()), "coins_with_series_and_price": int(S.shape[1]), "coins_by_kind": k,
        "events": int(len(E)), "events_with_series": int(E["has_series"].sum()), "events_measured": int(len(ev)), "events_ge_1pct": int(len(big)),
        "ge1_step_0.5_to_2x_tokens": int(((r >= 0.5) & (r <= 2)).sum()), "ge1_no_step_under_0.2x": int((r.abs() < 0.2).sum()),
        "ge1_other": int(len(r) - ((r >= 0.5) & (r <= 2)).sum() - (r.abs() < 0.2).sum()),
        "ge1_median_step_over_tokens": float(r.median()) if len(r) else None,
        "ge1_names": int(big["base"].nunique()), "ge1_names_with_any_matching_step": int(big[(r >= 0.5) & (r <= 2)]["base"].nunique()),
    }
    (OUT / "capcheck.json").write_text(json.dumps(res, indent=1))
    lines = ["# DE3 (clx)(b) — TradingView's cap: as-of-the-day or written backwards? (label-free; days before 2026-09-15 only)", "",
             "```", json.dumps(res, indent=1), "```", "", "## Unlocks of ≥ 1 % of the implied supply", "",
             big[["list", "base", "day", "today", "tokens_pct", "step_pct", "step_over_tokens"]].round(3).to_string(index=False), "",
             "## Coins whose implied supply is flat (max / min of the 7-day median under 1.02)", "",
             ", ".join(sorted(C[C["kind"] == "flat"]["base"])) or "none"]
    (OUT / "capcheck.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
