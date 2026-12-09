"""X28 (NEXT_TRAINING_PLAN §2) — the market-level model's control and its statistic.

`m3 basket control` computes, from the six X8″ dumps and nothing else, the per-pair model's
own basket-averaged call on the validation bars: per bar the mean over the member pairs of
`p_up` (side long iff above 0.5, confidence = the distance from 0.5), read against the basket
label — the equal-weight mean of the members' own 240m `fwd_ret` under the unchanged ±0.6 %
band. It is prerequisite 2: the six numbers exist before any X28 run does.

The statistic (`stat_at`) is the registered one: the top-coverage bars by confidence
(tie-inclusive, backtest.coverage_threshold), and among those whose basket label is not flat
the share where the side equals the label.

The read of X28's own runs (`m3 basket read`) is part of prerequisite 1 and is not written yet.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import dumps
from .backtest import coverage_threshold

HORIZON = 240
FLAT_BAND = 0.006                 # config.FLAT_TH_4H — unchanged, not re-fitted (registration)
MIN_MEMBERS = 9
COV_VERDICT, COV_SECONDARY, COV_DESCRIBED = 0.05, 0.02, (0.02, 0.10)
BPS = 1e4
OUT_DIR = "output/basket"
# The six X8″ runs (s1–s3 2026-10-01 → 03, s4–s6 2026-10-17), the registration's control.
CONTROL_RUNS = {
    "s1": "20261001T155917Z", "s2": "20261002T053534Z", "s3": "20261003T191545Z",
    "s4": "20261017T052315Z", "s5": "20261017T120245Z", "s6": "20261017T180148Z",
}


def basket_frame(rows: pd.DataFrame, min_members: int = MIN_MEMBERS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One dump's 240m rows (ts, pair, p_up, fwd_ret) → the basket call per bar and the
    per-pair rows of the kept bars.

    Members at a bar = the pairs with a row at it. Kept iff at least `min_members`."""
    r = rows[["ts", "pair", "p_up", "fwd_ret"]].copy()
    r["pair"] = r["pair"].astype(str)
    g = r.groupby("ts", sort=True)
    b = pd.DataFrame({"n": g["pair"].size(), "p_up": g["p_up"].mean().astype(np.float64),
                      "fwd_ret": g["fwd_ret"].mean().astype(np.float64)})
    b = b[b["n"] >= min_members]
    b["side"] = np.where(b["p_up"] > 0.5, 1, -1)
    b["conf"] = (b["p_up"] - 0.5).abs()
    b["y"] = np.where(b["fwd_ret"] > FLAT_BAND, 1, np.where(b["fwd_ret"] < -FLAT_BAND, -1, 0))
    return b.reset_index(), r[r["ts"].isin(b.index)]


def stat_at(b: pd.DataFrame, coverage: float) -> dict:
    """dir_acc on the basket label over the top-`coverage` bars by confidence."""
    th = coverage_threshold(b["conf"].to_numpy(np.float64), coverage)
    g = b[b["conf"] >= th]
    d = g[g["y"] != 0]
    acc = float((d["side"] == d["y"]).mean()) if len(d) else float("nan")
    return {"coverage": coverage, "n_gated": int(len(g)), "n_dir": int(len(d)), "dir_acc": acc}


def traded_gross_bps(b: pd.DataFrame, pair_rows: pd.DataFrame, coverage: float) -> dict:
    """The secondary: the top-`coverage` call traded on every member pair in its direction —
    the pooled mean of side × the pair's own fwd_ret over (bar, pair), gross bps."""
    th = coverage_threshold(b["conf"].to_numpy(np.float64), coverage)
    g = b.loc[b["conf"] >= th, ["ts", "side"]]
    j = pair_rows.merge(g, on="ts", how="inner")
    return {"coverage": coverage, "n_bars": int(len(g)), "n_pair_trades": int(len(j)),
            "gross_bps": float((j["side"] * j["fwd_ret"].astype(np.float64)).mean() * BPS) if len(j) else float("nan")}


def run_control(runs: dict[str, str] | None = None) -> int:
    runs = runs or CONTROL_RUNS
    os.makedirs(OUT_DIR, exist_ok=True)
    L = ["=" * 96, "X28 CONTROL — the six X8″ dumps' basket-averaged call on the basket label "
         f"(240m, band ±{FLAT_BAND:.3f}, members ≥ {MIN_MEMBERS})"]
    out, ref_ts = {}, None
    for seed, run_id in runs.items():
        d = dumps.load(run_id, seed=seed)
        b, pr = basket_frame(d.at(HORIZON))
        ts = b["ts"].to_numpy(np.int64)
        if ref_ts is None:
            ref_ts, ref_ret = ts, b["fwd_ret"].to_numpy()
            members = b["n"].value_counts().sort_index().to_dict()
            share = b["y"].value_counts(normalize=True).to_dict()
            L.append(f"validation basket bars: {len(b):,} "
                     f"({pd.Timestamp(ts.min()).strftime('%Y-%m-%d %H:%M')} → {pd.Timestamp(ts.max()).strftime('%Y-%m-%d %H:%M')} UTC), "
                     f"members per bar {members}, bars dropped under {MIN_MEMBERS}: {d.at(HORIZON)['ts'].nunique() - len(b)}")
            L.append(f"basket label shares: down {share.get(-1, 0):.3f} / flat {share.get(0, 0):.3f} / up {share.get(1, 0):.3f}")
            L.append("")
        else:
            # every control run must sit on the same bars with the same basket return
            if not np.array_equal(ts, ref_ts) or not np.allclose(b["fwd_ret"].to_numpy(), ref_ret, rtol=0, atol=1e-7):
                raise SystemExit(f"{run_id}: basket bars or returns differ from {next(iter(runs.values()))} — the control is not one population")
        v = stat_at(b, COV_VERDICT)
        sec = traded_gross_bps(b, pr, COV_SECONDARY)
        desc = [stat_at(b, c) for c in COV_DESCRIBED]
        out[seed] = {"run_id": run_id, "verdict": v, "secondary": sec, "described": desc}
        L.append(f"{seed} {run_id}: dir_acc@{COV_VERDICT} {v['dir_acc']:.4f} (n_dir {v['n_dir']:,} of {v['n_gated']:,} gated) | "
                 f"secondary top-{COV_SECONDARY} on every member {sec['gross_bps']:+.2f} bps gross ({sec['n_pair_trades']:,} pair-trades) | "
                 + ", ".join(f"@{x['coverage']} {x['dir_acc']:.4f}" for x in desc))
    acc = np.array([o["verdict"]["dir_acc"] for o in out.values()])
    sec = np.array([o["secondary"]["gross_bps"] for o in out.values()])
    L.append("")
    L.append(f"control family: dir_acc@{COV_VERDICT} mean {acc.mean():.4f}, sd {acc.std(ddof=1):.4f} (n={len(acc)}); "
             f"secondary mean {sec.mean():+.2f} bps, sd {sec.std(ddof=1):.2f}")
    text = "\n".join(L)
    print(text)
    with open(os.path.join(OUT_DIR, "control.md"), "w") as fh:
        fh.write(text + "\n")
    with open(os.path.join(OUT_DIR, "control.json"), "w") as fh:
        json.dump({"runs": out, "mean": float(acc.mean()), "sd": float(acc.std(ddof=1)), "n_bars": int(len(ref_ts)),
                   "secondary_mean": float(sec.mean())}, fh, indent=1)
    return 0


def add_parser(sub) -> None:
    ap = sub.add_parser("basket", help="X28 — the market-level model's control (NEXT_TRAINING_PLAN §2 X28)")
    s = ap.add_subparsers(dest="job", required=True)
    s.add_parser("control", help="prerequisite 2: the six X8″ dumps' basket-averaged call on the basket label")
    ap.set_defaults(fn=_main)


def _main(args) -> int:
    if args.job == "control":
        return run_control()
    raise SystemExit(f"unknown job {args.job}")
