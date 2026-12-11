"""X28 (NEXT_TRAINING_PLAN §2) — the market-level model's control and its statistic.

`m3 basket control` computes, from the six X8″ dumps and nothing else, the per-pair model's
own basket-averaged call on the validation bars: per bar the mean over the member pairs of
`p_up` (side long iff above 0.5, confidence = the distance from 0.5), read against the basket
label — the equal-weight mean of the members' own 240m `fwd_ret` under the unchanged ±0.6 %
band. It is prerequisite 2: the six numbers exist before any X28 run does.

The statistic (`stat_at`) is the registered one: the top-coverage bars by confidence
(tie-inclusive, backtest.coverage_threshold), and among those whose basket label is not flat
the share where the side equals the label.

`m3 basket read --runs s1=<run_id>,s2=<run_id>,s3=<run_id>` is the read of X28's own runs,
once, after all three are accepted: the validity checks first (a failure prints no verdict
number), then the three plateau means from the logs' per-epoch `sel@cov0.05 dir_acc` against
the control's six, the bar `max(0.015, 2 × SE)`, the verdict, the secondary and the described
rows. The logs are read from `output/basket/logs/X28_<seed>.log` (the analysis image mounts
`ml/train` only — copy them there from `logs/`).

With six runs (`s1` … `s6`) the same command is X28-6's read (NEXT_TRAINING_PLAN §2 X28-6,
WALKFORWARD §10.4's six-seed rule after a MOVED under one SE over the bar): the registered
rule unchanged on six plateau means — STANDS iff it still reads MOVED, otherwise MOVED ON
THREE, NOT ON SIX. It writes `read6.*`; the three-seed `read.*` is never rewritten.
"""
from __future__ import annotations

import json
import os
import re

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
LOG_DIR = os.path.join(OUT_DIR, "logs")
BASKET_PAIR = "BASKET"            # config.BASKET_NAME — the pseudo-pair of an X28 dump
PLATEAU_BAND = 0.02               # NEXT_TRAINING_PLAN §0.3: epochs with loss_va within 0.02 of the run's minimum
BAR_FLOOR = 0.015                 # the registration: B = max(0.015, 2 × SE)
SHORT_PLATEAU = 5                 # described: under 5 epochs is the memorisation shape
# The six X8″ runs (s1–s3 2026-10-01 → 03, s4–s6 2026-10-17), the registration's control.
CONTROL_RUNS = {
    "s1": "20261001T155917Z", "s2": "20261002T053534Z", "s3": "20261003T191545Z",
    "s4": "20261017T052315Z", "s5": "20261017T120245Z", "s6": "20261017T180148Z",
}
# X28's own three runs, read once 2026-12-11 (MOVED, +0.74 SE over the bar): X28-6 adds s4…s6 to these.
X28_RUNS = {"s1": "20261210T150717Z", "s2": "20261210T171305Z", "s3": "20261210T223350Z"}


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


# --- the read of X28's own runs ------------------------------------------------------------

_EPOCH_RE = re.compile(
    r"^epoch (\d+)\s+loss_tr=([0-9.]+) loss_va=([0-9.]+)\s.*?"
    r"sel@cov([0-9.]+) dir_acc=([0-9.]+) lb=[0-9.]+ n_dir=(\d+)")


def parse_epochs(text: str) -> pd.DataFrame:
    """A run log → one row per epoch: loss_va, the per-epoch `sel@cov0.05 dir_acc`, n_dir, and
    whether that epoch's checkpoint was saved (the last saved epoch is the selected one).
    Lines carry whatever prefix the log fetch left; the patterns anchor after stripping it."""
    rows, last = [], None
    for raw in text.splitlines():
        line = raw[raw.find("epoch "):] if "epoch " in raw and "loss_tr=" in raw else raw
        m = _EPOCH_RE.match(line)
        if m:
            last = {"epoch": int(m.group(1)), "loss_va": float(m.group(3)), "cov": float(m.group(4)),
                    "dir_acc": float(m.group(5)), "n_dir": int(m.group(6)), "saved": False}
            rows.append(last)
        elif last is not None and "saved → " in raw:
            last["saved"] = True
    e = pd.DataFrame(rows)
    if e.empty:
        raise SystemExit("no epoch lines found in the log")
    if not np.allclose(e["cov"], COV_VERDICT):
        raise SystemExit(f"the log's selection coverage is {sorted(e['cov'].unique())}, not {COV_VERDICT}")
    if e["epoch"].tolist() != list(range(1, len(e) + 1)):
        raise SystemExit(f"epoch lines are not 1..n in order: {e['epoch'].tolist()}")
    if not e["saved"].any():
        raise SystemExit("no `saved →` line in the log")
    return e


def log_numbers(e: pd.DataFrame) -> dict:
    """X28's number for one run: the mean of dir_acc over the plateau epochs (loss_va within
    PLATEAU_BAND of the run's minimum); beside it the selected epoch's value and the
    all-epoch mean."""
    plateau = e[e["loss_va"] <= e["loss_va"].min() + PLATEAU_BAND + 1e-12]
    sel = e[e["saved"]].iloc[-1]
    return {"n_epochs": int(len(e)), "plateau_epochs": plateau["epoch"].tolist(), "plateau_len": int(len(plateau)),
            "plateau_mean": float(plateau["dir_acc"].mean()), "all_epoch_mean": float(e["dir_acc"].mean()),
            "selected_epoch": int(sel["epoch"]), "selected_dir_acc": float(sel["dir_acc"]),
            "selected_n_dir": int(sel["n_dir"])}


def x28_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """An X28 dump's 240m rows (one pseudo-pair) → the control's frame shape: per bar the
    model's own side and confidence, the basket return it was labelled from, and the label
    rebuilt from that return under the unchanged band."""
    r = rows[rows["pair"].astype(str) == BASKET_PAIR]
    if len(r) != len(rows) or r["ts"].duplicated().any():
        raise SystemExit(f"an X28 dump holds one row per bar for pair {BASKET_PAIR} and nothing else")
    b = pd.DataFrame({"ts": r["ts"].to_numpy(np.int64), "side": r["side"].to_numpy(np.int64),
                      "conf": r["conf"].to_numpy(np.float64), "p_up": r["p_up"].to_numpy(np.float64),
                      "fwd_ret": r["fwd_ret"].to_numpy(np.float64), "y3": r["y3"].to_numpy(np.int64)})
    b = b.sort_values("ts", kind="mergesort").reset_index(drop=True)
    b["y"] = np.where(b["fwd_ret"] > FLAT_BAND, 1, np.where(b["fwd_ret"] < -FLAT_BAND, -1, 0))
    return b


def validity(b: pd.DataFrame, ctrl: pd.DataFrame, log: dict) -> list[str]:
    """The registration's checks (1) and (2); returns the failures (empty = valid).
    (1) the dump sits on exactly the control's validation basket bars and its fwd_ret is the
        mean of the control dump's per-pair fwd_ret at every bar to float32 precision (the
        dump's own label column agrees with the band on that return away from the band's edge);
    (2) the statistic recomputed from the dump equals the log's selected-epoch value to 0.001."""
    fails = []
    ts, cts = b["ts"].to_numpy(np.int64), ctrl["ts"].to_numpy(np.int64)
    if not np.array_equal(ts, cts):
        fails.append(f"(1) bars differ: dump {len(ts):,}, control {len(cts):,}, "
                     f"in common {len(np.intersect1d(ts, cts)):,}")
    else:
        gap = np.abs(b["fwd_ret"].to_numpy() - ctrl["fwd_ret"].to_numpy())
        tol = 1e-7                                   # float32 precision on returns well under 1
        if (gap > tol).any():
            fails.append(f"(1) fwd_ret differs from the control's member mean on {int((gap > tol).sum()):,} bars "
                         f"(max gap {gap.max():.3g})")
        y3 = b["y3"].to_numpy() - 1
        edge = np.abs(np.abs(ctrl["fwd_ret"].to_numpy()) - FLAT_BAND) <= 1e-6
        bad = (y3 != ctrl["y"].to_numpy()) & ~edge
        if bad.any():
            fails.append(f"(1) the dump's label differs from the band on the control's basket return on {int(bad.sum()):,} bars")
    v = stat_at(b, COV_VERDICT)
    if not abs(v["dir_acc"] - log["selected_dir_acc"]) <= 0.001 + 1e-9:   # the log prints 3 decimals
        fails.append(f"(2) dump statistic {v['dir_acc']:.4f} against the log's selected epoch "
                     f"{log['selected_dir_acc']:.3f} (epoch {log['selected_epoch']})")
    return fails


def verdict(x28: list[float], control: list[float]) -> dict:
    """MOVED / WORSE / FLAT by the registered rule: the difference of the means against
    B = max(0.015, 2 × SE), SE = sqrt(sd_x28² / n_x28 + sd_control² / n_control) on the measured
    seed sds; MOVED also needs every X28 seed above the control's mean."""
    a, c = np.asarray(x28, np.float64), np.asarray(control, np.float64)
    se = float(np.sqrt(a.std(ddof=1) ** 2 / len(a) + c.std(ddof=1) ** 2 / len(c)))
    bar = max(BAR_FLOOR, 2 * se)
    diff = float(a.mean() - c.mean())
    if diff >= bar and bool((a > c.mean()).all()):
        word = "MOVED"
    elif diff <= -bar:
        word = "WORSE"
    else:
        word = "FLAT"
    return {"x28_mean": float(a.mean()), "x28_sd": float(a.std(ddof=1)), "control_mean": float(c.mean()),
            "control_sd": float(c.std(ddof=1)), "diff": diff, "se": se, "bar": bar,
            "every_seed_above_control_mean": bool((a > c.mean()).all()), "verdict": word,
            "margin_over_bar_in_se": float((abs(diff) - bar) / se) if se > 0 else float("nan")}


def six_word(word: str) -> str:
    """X28-6's verdict from the registered rule's word on the six plateau means: MOVED →
    MOVED STANDS ON SIX; MOVED-BUT-NOT-EARNING keeps its name (it licenses nothing); FLAT or
    WORSE → MOVED ON THREE, NOT ON SIX, with the six-seed word beside it."""
    if word == "MOVED":
        return "MOVED STANDS ON SIX"
    if word == "MOVED-BUT-NOT-EARNING":
        return "MOVED-BUT-NOT-EARNING ON SIX"
    return f"MOVED ON THREE, NOT ON SIX ({word} on six)"


def paired_day_difference(x: pd.DataFrame, c: pd.DataFrame, coverage: float) -> dict:
    """Described: both families' seed-averaged signed calls on the same bars, each cut at its
    own top-`coverage`; per UTC day the mean of (hit − miss) over the gated directional bars
    of each, the difference of the two daily series and its day-level standard error."""
    out = {}
    for name, f in (("x28", x), ("control", c)):
        th = coverage_threshold(f["signed"].abs().to_numpy(np.float64), coverage)
        g = f[(f["signed"].abs() >= th) & (f["y"] != 0)]
        hit = np.where(np.sign(g["signed"]) == g["y"], 1.0, -1.0)
        day = pd.to_datetime(g["ts"], unit="ns", utc=True).dt.floor("D")
        out[name] = pd.Series(hit, index=day.to_numpy()).groupby(level=0).mean()
    j = pd.concat(out, axis=1).dropna()
    d = j["x28"] - j["control"]
    return {"coverage": coverage, "n_days": int(len(d)), "mean": float(d.mean()) if len(d) else float("nan"),
            "se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")}


def run_read(runs: dict[str, str], log_dir: str = LOG_DIR, control_runs: dict[str, str] | None = None) -> int:
    control_runs = control_runs or CONTROL_RUNS
    six = len(runs) == 6
    want = [f"s{i}" for i in range(1, len(runs) + 1)]
    if len(runs) not in (3, 6) or sorted(runs) != want:
        raise SystemExit(f"the registrations read s1…s3 (X28) or s1…s6 (X28-6), got {sorted(runs)}")
    if six and {k: runs[k] for k in ("s1", "s2", "s3")} != X28_RUNS:
        raise SystemExit(f"X28-6 reads X28's own three runs plus s4…s6: s1…s3 must be {X28_RUNS}")
    os.makedirs(OUT_DIR, exist_ok=True)
    # the control, recomputed from its own dumps (prerequisite 2's numbers must come back)
    ctrl, ctrl_pairs = {}, {}
    for seed, run_id in control_runs.items():
        ctrl[seed], ctrl_pairs[seed] = basket_frame(dumps.load(run_id, seed=seed).at(HORIZON))
    c_ref = next(iter(ctrl.values()))
    c_acc = [stat_at(b, COV_VERDICT)["dir_acc"] for b in ctrl.values()]
    c_sec = [traded_gross_bps(b, ctrl_pairs[s], COV_SECONDARY)["gross_bps"] for s, b in ctrl.items()]

    per, frames, fails = {}, {}, []
    for seed, run_id in runs.items():
        path = os.path.join(log_dir, f"X28_{seed}.log")
        if not os.path.exists(path):
            raise SystemExit(f"missing {path} — copy logs/X28_{seed}.log there (the image mounts ml/train only)")
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        if run_id not in text:
            raise SystemExit(f"{path} does not name run {run_id} — the log is not this run's")
        log = log_numbers(parse_epochs(text))
        b = x28_frame(dumps.load(run_id, seed=seed).at(HORIZON))
        f = validity(b, c_ref, log)
        fails += [f"{seed} {run_id}: {x}" for x in f]
        per[seed], frames[seed] = {"run_id": run_id, "log": log}, b

    L = ["=" * 96, f"{'X28-6 READ (six seeds)' if six else 'X28 READ'} — the market-level model against the six X8″ dumps' basket-averaged call "
         f"(240m, cov {COV_VERDICT}, band ±{FLAT_BAND:.3f})"]
    L.append(f"control recomputed: {' / '.join(f'{a:.4f}' for a in c_acc)} → mean {np.mean(c_acc):.4f}, "
             f"sd {np.std(c_acc, ddof=1):.4f}; {len(c_ref):,} validation basket bars")
    if fails:
        L += ["", "VALIDITY FAILED — VOID, no verdict number is printed:"] + [f"  {x}" for x in fails]
        text = "\n".join(L)
        print(text)
        with open(os.path.join(OUT_DIR, "read6_void.md" if six else "read_void.md"), "w") as fh:
            fh.write(text + "\n")
        return 2
    L.append("validity: PASS — (1) every dump on the control's bars with the control's basket return; "
             "(2) each dump's statistic equals its log's selected epoch to 0.001")
    L.append("")
    x_sec = []
    for seed, o in per.items():
        b, log = frames[seed], o["log"]
        o["dump_stat"] = stat_at(b, COV_VERDICT)
        # the secondary: X28's top-2 % call traded on every member, per-pair rows from the control dumps
        o["secondary"] = traded_gross_bps(b, next(iter(ctrl_pairs.values())), COV_SECONDARY)
        o["described"] = [stat_at(b, c) for c in COV_DESCRIBED]
        x_sec.append(o["secondary"]["gross_bps"])
        L.append(f"{seed} {o['run_id']}: plateau mean {log['plateau_mean']:.4f} over {log['plateau_len']} epochs"
                 f"{' (SHORT — the memorisation shape)' if log['plateau_len'] < SHORT_PLATEAU else ''} | "
                 f"selected epoch {log['selected_epoch']} {log['selected_dir_acc']:.3f} (dump {o['dump_stat']['dir_acc']:.4f}, "
                 f"n_dir {o['dump_stat']['n_dir']:,}) | all-epoch mean {log['all_epoch_mean']:.4f} of {log['n_epochs']} | "
                 f"secondary {o['secondary']['gross_bps']:+.2f} bps gross ({o['secondary']['n_pair_trades']:,} pair-trades) | "
                 + ", ".join(f"@{x['coverage']} {x['dir_acc']:.4f}" for x in o["described"]))
    v = verdict([o["log"]["plateau_mean"] for o in per.values()], c_acc)
    L.append("")
    L.append(f"X28 {v['x28_mean']:.4f} (sd {v['x28_sd']:.4f}, n={len(per)}) − control {v['control_mean']:.4f} (sd {v['control_sd']:.4f}, n={len(c_acc)}) "
             f"= {v['diff']:+.4f}; SE {v['se']:.4f}, bar max({BAR_FLOOR}, 2 × SE) = {v['bar']:.4f}; "
             f"every X28 seed above the control's mean: {v['every_seed_above_control_mean']}")
    word = v["verdict"]
    sec_x, sec_c = float(np.mean(x_sec)), float(np.mean(c_sec))
    if word == "MOVED" and sec_x < sec_c:
        word = "MOVED-BUT-NOT-EARNING"
    if six:
        word = six_word(word)
        L.append(f"VERDICT: {word} (the six-seed rule: the registered rule unchanged on six plateau means; "
                 f"margin over the bar {v['margin_over_bar_in_se']:+.2f} SE, described)")
    else:
        L.append(f"VERDICT: {word}" + (f" (margin over the bar {v['margin_over_bar_in_se']:+.2f} SE — under one SE means "
                                       "three more seeds first, WALKFORWARD §10.4)" if v["verdict"] == "MOVED" else ""))
    L.append(f"secondary (qualifies a MOVED only): X28 {sec_x:+.2f} bps against the control's {sec_c:+.2f}")
    # described, no verdict: the two families' seed-averaged signed calls on the same bars
    xs = np.mean([b["p_up"].to_numpy() - 0.5 for b in frames.values()], axis=0)
    cs = np.mean([b["p_up"].to_numpy() - 0.5 for b in ctrl.values()], axis=0)
    xf = pd.DataFrame({"ts": c_ref["ts"], "signed": xs, "y": c_ref["y"]})
    cf = pd.DataFrame({"ts": c_ref["ts"], "signed": cs, "y": c_ref["y"]})
    pd_ = paired_day_difference(xf, cf, COV_VERDICT)
    share = c_ref["y"].value_counts(normalize=True).to_dict()
    L.append("")
    L.append(f"described: correlation of the two families' seed-averaged signed confidence {float(np.corrcoef(xs, cs)[0, 1]):+.3f}; "
             f"day-clustered paired difference of hit − miss at cov {COV_VERDICT} {pd_['mean']:+.4f} (se {pd_['se']:.4f}, {pd_['n_days']} days); "
             f"label shares down {share.get(-1, 0):.3f} / flat {share.get(0, 0):.3f} / up {share.get(1, 0):.3f}")
    text = "\n".join(L)
    print(text)
    stem = "read6" if six else "read"
    with open(os.path.join(OUT_DIR, f"{stem}.md"), "w") as fh:
        fh.write(text + "\n")
    with open(os.path.join(OUT_DIR, f"{stem}.json"), "w") as fh:
        json.dump({"runs": per, "control": c_acc, "verdict": {**v, "word": word}, "secondary": {"x28": sec_x, "control": sec_c},
                   "paired_day_difference": pd_}, fh, indent=1)
    return 0


def add_parser(sub) -> None:
    ap = sub.add_parser("basket", help="X28 — the market-level model's control (NEXT_TRAINING_PLAN §2 X28)")
    s = ap.add_subparsers(dest="job", required=True)
    s.add_parser("control", help="prerequisite 2: the six X8″ dumps' basket-averaged call on the basket label")
    r = s.add_parser("read", help="the read of X28's three runs against the control — once, after all three are accepted; "
                                  "with s1…s6, X28-6's six-seed read — once, after s4…s6 are accepted")
    r.add_argument("--runs", required=True, help="s1=<run_id>,s2=<run_id>,s3=<run_id>[,s4=…,s5=…,s6=…]")
    r.add_argument("--log-dir", default=LOG_DIR, help=f"where X28_<seed>.log sit (default {LOG_DIR})")
    ap.set_defaults(fn=_main)


def _main(args) -> int:
    if args.job == "control":
        return run_control()
    if args.job == "read":
        runs = dict(kv.split("=", 1) for kv in args.runs.split(",") if kv.strip())
        return run_read(runs, args.log_dir)
    raise SystemExit(f"unknown job {args.job}")
