"""X29 (NEXT_TRAINING_PLAN §2) — freshness at matched training size: the acceptance helper and
the read.

Two arms of X8″'s recipe on one dump, scored on the same validation rows (every sample from
SPLIT_AT): `stale` trains on every sample before STALE_END, `fresh` on the newest N samples
before FRESH_END, N = the stale arm's count. The registered statistic is, per run, the mean of
the per-epoch cov-0.05 Wilson lower bound on the 240m head printed by the trainer — over the
plateau epochs (loss_va within 0.02 of the run's minimum) if every run read has a plateau of
at least 15 epochs, otherwise over all epochs. d = mean(fresh) − mean(stale),
SE = sqrt(sd_f²/n + sd_s²/n), bar = max(0.008, 2 × SE).

  m3 freshness accept --arm stale|fresh --log <log> [--prev <same arm's previous log>]
      prints setup lines only — never an epoch, lower-bound or eval number.
  m3 freshness read --stale s1=<id>,s2=<id>,s3=<id> --fresh s1=<id>,s2=<id>,s3=<id>
      validity first (a failure prints VOID and no verdict number), then the verdict; with
      s1…s6 in both arms, the six-seed read (written to read6.*, read.* untouched).

Torch-free; runs in the analysis image through scripts/m3.sh.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

from .backtest import coverage_threshold
from .metrics import wilson_lower_bound

# The registration's constants — none is a knob.
SPLIT_AT = "2026-06-14T00:00:00Z"
STALE_END = "2025-12-13T00:00:00Z"
FRESH_END = "2026-06-13T00:00:00Z"
ARMS = ("stale", "fresh")
COV_VERDICT = 0.05
COV_SECONDARY = 0.02
HORIZON = 240
PLATEAU_BAND = 0.02
MIN_PLATEAU = 15                  # every run at or above it -> plateau means, else all-epoch means
BAR_FLOOR = 0.008
SECONDARY_VETO_BPS = 5.0
MAX_OVER_N = 11                   # twelve pairs: at most one timestamp's samples minus one over N
OUT_DIR = "output/freshness"
LOG_DIR = os.path.join(OUT_DIR, "logs")
DUMP_DIR = os.environ.get("M3_DUMP_DIR", "output/eval_dumps")

_EPOCH_RE = re.compile(
    r"^epoch (\d+)\s+loss_tr=([0-9.]+) loss_va=([0-9.]+)\s.*?"
    r"sel@cov([0-9.]+) dir_acc=([0-9.]+) lb=([0-9.]+) n_dir=(\d+)")
_SPLIT_RE = re.compile(
    r"Split train_window_at \| split_at=(\S+) train_end_at=(\S+) train_match_at=(\S+) match_n=(\S+) "
    r"gap_samples=(\d+) \| train=(\d+) val=(\d+) \| train \[(.+?) → (.+?)\] \| val \[(.+?) → (.+?)\]")
_CONST_RE = re.compile(r"train fit\[(\w+)\]: (\d+)/(\d+) features are CONSTANT.*Affected: (.*)$")


# --- parsing --------------------------------------------------------------------------------

def parse_epochs(text: str) -> pd.DataFrame:
    """A run log → one row per epoch: loss_va, the per-epoch cov-0.05 dir_acc, Wilson lower
    bound and n_dir, and whether that epoch's checkpoint was saved (the last saved epoch is the
    selected one)."""
    rows, last = [], None
    for raw in text.splitlines():
        line = raw[raw.find("epoch "):] if "epoch " in raw and "loss_tr=" in raw else raw
        m = _EPOCH_RE.match(line)
        if m:
            last = {"epoch": int(m.group(1)), "loss_va": float(m.group(3)), "cov": float(m.group(4)),
                    "dir_acc": float(m.group(5)), "lb": float(m.group(6)), "n_dir": int(m.group(7)),
                    "saved": False}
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


def run_numbers(e: pd.DataFrame) -> dict:
    plateau = e[e["loss_va"] <= e["loss_va"].min() + PLATEAU_BAND + 1e-12]
    sel = e[e["saved"]].iloc[-1]
    return {"n_epochs": int(len(e)), "plateau_len": int(len(plateau)),
            "plateau_mean_lb": float(plateau["lb"].mean()), "all_mean_lb": float(e["lb"].mean()),
            "plateau_mean_dir_acc": float(plateau["dir_acc"].mean()),
            "selected_epoch": int(sel["epoch"]), "selected_lb": float(sel["lb"]),
            "selected_dir_acc": float(sel["dir_acc"]), "selected_n_dir": int(sel["n_dir"])}


def parse_split(text: str) -> dict:
    """The trainer's one `Split train_window_at` line."""
    hits = {m.group(0): m for m in (_SPLIT_RE.search(x) for x in text.splitlines()) if m}
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one `Split train_window_at` line, found {len(hits)}")
    m = next(iter(hits.values()))
    return {"line": m.group(0), "split_at": m.group(1), "train_end_at": m.group(2),
            "train_match_at": None if m.group(3) == "-" else m.group(3),
            "match_n": None if m.group(4) == "-" else int(m.group(4)), "gap_samples": int(m.group(5)),
            "train": int(m.group(6)), "val": int(m.group(7)), "train_from": m.group(8),
            "train_to": m.group(9), "val_from": m.group(10), "val_to": m.group(11)}


def parse_constant(text: str) -> dict[str, tuple[str, ...]]:
    """pair (and `_global`) → the columns the trainer's fit found constant in the arm's own
    training rows. Only `train fit[...]` lines: eval re-prints nothing under that tag."""
    out: dict[str, tuple[str, ...]] = {}
    for raw in text.splitlines():
        m = _CONST_RE.search(raw)
        if m:
            cols = tuple(sorted(c.strip() for c in m.group(4).split(",") if c.strip()))
            out.setdefault(m.group(1), cols)
    return out


def _table_rows(block: list[str], header_starts: str) -> dict[float, list[str]]:
    rows, on = {}, False
    for line in block:
        if line.startswith(header_starts):
            on = "header"
            continue
        if on == "header":
            on = True
            continue
        if on:
            parts = line.split()
            try:
                rows[round(float(parts[0]), 3)] = parts
            except (ValueError, IndexError):
                break
    return rows


def parse_eval(text: str) -> dict:
    """The 240m block of eval_m2's report (the selected checkpoint): dir_acc / Wilson-LB /
    n_dir at cov 0.02 and 0.05, and trades / summed gross return at cov 0.02."""
    lines = text.splitlines()
    starts = [i for i, x in enumerate(lines) if x.startswith(f"--- Horizon {HORIZON}m")]
    if not starts:
        raise SystemExit(f"no `--- Horizon {HORIZON}m` block in the log")
    i = starts[-1]
    j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith(("--- Horizon", "==="))), len(lines))
    block = lines[i:j]
    edge = _table_rows(block, "Fixed-coverage directional edge")
    pnl = _table_rows(block, "Fixed-coverage P&L")
    try:
        e02, e05, p02 = edge[COV_SECONDARY], edge[COV_VERDICT], pnl[COV_SECONDARY]
    except KeyError as err:
        raise SystemExit(f"the {HORIZON}m block lacks the fixed-coverage row at {err}")
    return {"dir_acc_02": float(e02[3]), "lb_02": float(e02[5]), "n_dir_02": int(e02[6]),
            "dir_acc_05": float(e05[3]), "lb_05": float(e05[5]), "n_dir_05": int(e05[6]),
            "trades_02": int(p02[1]), "gross_02": float(p02[2])}


def read_log(path: str) -> dict:
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    e = parse_epochs(text)
    return {"path": path, "epochs": e, **run_numbers(e), "split": parse_split(text),
            "constant": parse_constant(text), "eval": parse_eval(text)}


# --- validity -------------------------------------------------------------------------------

def _ts(s: str) -> pd.Timestamp:
    t = pd.Timestamp(s.replace(" UTC", ""))
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def split_failures(arm: str, sp: dict, stale_n: int | None = None) -> list[str]:
    """One run's Split line against the registration; label-free."""
    bad = []
    if sp["split_at"] != SPLIT_AT:
        bad.append(f"split_at={sp['split_at']}, registered {SPLIT_AT}")
    want_end = STALE_END if arm == "stale" else FRESH_END
    if sp["train_end_at"] != want_end:
        bad.append(f"train_end_at={sp['train_end_at']}, registered {want_end}")
    if _ts(sp["val_from"]) < _ts(SPLIT_AT):
        bad.append(f"validation starts {sp['val_from']}, before {SPLIT_AT}")
    if not _ts(sp["train_to"]) < _ts(want_end):
        bad.append(f"train reaches {sp['train_to']}, not before {want_end}")
    if arm == "stale":
        if sp["train_match_at"] is not None:
            bad.append(f"the stale arm carries train_match_at={sp['train_match_at']}")
    else:
        if sp["train_match_at"] != STALE_END:
            bad.append(f"train_match_at={sp['train_match_at']}, registered {STALE_END}")
        if sp["match_n"] is None or not (sp["match_n"] <= sp["train"] <= sp["match_n"] + MAX_OVER_N):
            bad.append(f"train={sp['train']} is not within match_n={sp['match_n']} … +{MAX_OVER_N}")
        if stale_n is not None and sp["match_n"] != stale_n:
            bad.append(f"match_n={sp['match_n']} is not the stale arm's train count {stale_n}")
    return bad


def validity(runs: dict[str, dict[str, dict]]) -> list[str]:
    """Every failure of the registered validity lines, each naming its run; empty = PASS."""
    bad = []
    seeds = {arm: sorted(runs[arm]) for arm in ARMS}
    n = len(seeds["stale"])
    if seeds["stale"] != seeds["fresh"] or n not in (3, 6) or seeds["stale"] != [f"s{i}" for i in range(1, n + 1)]:
        bad.append(f"the seeds must be s1…s3 or s1…s6 in both arms, got {seeds}")
        return bad
    stale_counts = {r["split"]["train"] for r in runs["stale"].values()}
    if len(stale_counts) != 1:
        bad.append(f"the stale arm's train counts differ across seeds: {sorted(stale_counts)}")
    stale_n = next(iter(stale_counts))
    ref = runs["stale"]["s1"]
    for arm in ARMS:
        for seed, r in runs[arm].items():
            tag = f"{arm} {seed}"
            bad += [f"{tag}: {x}" for x in split_failures(arm, r["split"], stale_n)]
            for key in ("val", "val_from", "val_to"):
                if r["split"][key] != ref["split"][key]:
                    bad.append(f"{tag}: validation {key}={r['split'][key]}, stale s1 has {ref['split'][key]}")
            if r["constant"] != ref["constant"]:
                diff = sorted(p for p in set(r["constant"]) | set(ref["constant"])
                              if r["constant"].get(p) != ref["constant"].get(p))
                bad.append(f"{tag}: CONSTANT lists differ from stale s1's on {diff}")
            if not r["constant"]:
                bad.append(f"{tag}: no `train fit[…] CONSTANT` line found")
            # the eval report is the selected checkpoint on the trainer's own validation rows
            # (the two passes count n_dir a few bars apart on real logs — 31,370 against 31,379 on
            # X8″ s1 — so the count is held to 0.5 %, the bound to the log's three decimals)
            if abs(r["eval"]["lb_05"] - r["selected_lb"]) > 0.0011 \
                    or abs(r["eval"]["n_dir_05"] - r["selected_n_dir"]) > 0.005 * r["selected_n_dir"]:
                bad.append(f"{tag}: eval's cov-0.05 row ({r['eval']['lb_05']}, n_dir {r['eval']['n_dir_05']}) is not "
                           f"the selected epoch's ({r['selected_lb']}, n_dir {r['selected_n_dir']})")
    fresh_counts = {r["split"]["train"] for r in runs["fresh"].values()}
    if len(fresh_counts) != 1:
        bad.append(f"the fresh arm's train counts differ across seeds: {sorted(fresh_counts)}")
    paths = [r["path"] for arm in ARMS for r in runs[arm].values()]
    if len(set(paths)) != len(paths):
        bad.append("one log is named twice")
    return bad


# --- the verdict ----------------------------------------------------------------------------

def reading(runs: dict[str, dict[str, dict]]) -> str:
    """`plateau` if every run read has a plateau of at least MIN_PLATEAU epochs, else `all`."""
    every = all(r["plateau_len"] >= MIN_PLATEAU for arm in ARMS for r in runs[arm].values())
    return "plateau" if every else "all"


def verdict(fresh: list[float], stale: list[float]) -> dict:
    """The registered rule on per-run means. On three seeds an arm it also says whether three
    more are owed: (a) a BETTER / WORSE whose margin over the bar is under one SE, (b) a NOT
    SEPARATED with d + 2 SE >= the bar's floor. On six the word is final and NOT SEPARATED is
    written FLAT."""
    f, s = np.asarray(fresh, np.float64), np.asarray(stale, np.float64)
    if len(f) != len(s) or len(f) not in (3, 6):
        raise ValueError("three or six runs in each arm")
    n = len(f)
    se = float(np.sqrt(f.std(ddof=1) ** 2 / n + s.std(ddof=1) ** 2 / n))
    bar = max(BAR_FLOOR, 2 * se)
    d = float(f.mean() - s.mean())
    above, below = bool((f > s.mean()).all()), bool((f < s.mean()).all())
    if d >= bar and above:
        word = "FRESHER BETTER"
    elif d <= -bar and below:
        word = "FRESHER WORSE"
    else:
        word = "NOT SEPARATED"
    case = None
    if n == 3:
        if word != "NOT SEPARATED" and (abs(d) - bar) < se:
            case = "a"
        elif word == "NOT SEPARATED" and d + 2 * se >= BAR_FLOOR:
            case = "b"
    final = word if n == 3 else ("FLAT" if word == "NOT SEPARATED" else word)
    return {"n": n, "fresh_mean": float(f.mean()), "fresh_sd": float(f.std(ddof=1)),
            "stale_mean": float(s.mean()), "stale_sd": float(s.std(ddof=1)), "d": d, "se": se, "bar": bar,
            "lo": d - 2 * se, "hi": d + 2 * se, "every_fresh_above_stale_mean": above,
            "every_fresh_below_stale_mean": below, "word": final, "three_more": case,
            "final": case is None,
            "margin_over_bar_in_se": float((abs(d) - bar) / se) if se > 0 else float("nan")}


def secondary(runs: dict[str, dict[str, dict]]) -> dict:
    out = {}
    for arm in ARMS:
        tr = sum(r["eval"]["trades_02"] for r in runs[arm].values())
        gr = sum(r["eval"]["gross_02"] for r in runs[arm].values())
        out[arm] = {"trades": int(tr), "gross_bps": float(gr / tr * 1e4) if tr else float("nan"),
                    "per_run": [round(r["eval"]["gross_02"] / r["eval"]["trades_02"] * 1e4, 2)
                                if r["eval"]["trades_02"] else float("nan") for _, r in sorted(runs[arm].items())]}
    out["veto"] = bool(out["fresh"]["gross_bps"] < out["stale"]["gross_bps"] - SECONDARY_VETO_BPS)
    return out


# --- described rows from the dumps (optional) -----------------------------------------------

def dump_rows(run_id: str) -> pd.DataFrame | None:
    path = os.path.join(DUMP_DIR, f"eval_preds_{run_id}.parquet")
    if not os.path.exists(path):
        return None
    d = pd.read_parquet(path)
    d = d[d["horizon"] == HORIZON]
    return pd.DataFrame({"ts": d["ts"].to_numpy(np.int64), "pair": d["pair"].astype(str).to_numpy(),
                         "side": d["side"].to_numpy(np.int64), "conf": d["conf"].to_numpy(np.float64),
                         "y": d["y3"].to_numpy(np.int64) - 1})


def _lb(g: pd.DataFrame) -> tuple[float, float, int]:
    dd = g[g["y"] != 0]
    hits, n = int((dd["side"] == dd["y"]).sum()), int(len(dd))
    return (hits / n if n else float("nan")), float(wilson_lower_bound(hits, n)), n


def described_from_dump(rows: pd.DataFrame) -> dict:
    """The selected checkpoint's cov-0.05 slice (one threshold over the whole window), cut
    into the window's two halves by time and by pair. Described, never the verdict."""
    th = coverage_threshold(rows["conf"].to_numpy(np.float64), COV_VERDICT)
    g = rows[rows["conf"] >= th]
    mid = (int(rows["ts"].min()) + int(rows["ts"].max())) // 2
    out = {"whole": _lb(g), "first_half": _lb(g[g["ts"] <= mid]), "second_half": _lb(g[g["ts"] > mid]),
           "per_pair": {p: _lb(x) for p, x in g.groupby("pair")}}
    return out


# --- commands -------------------------------------------------------------------------------

def _setup_block(text: str) -> list[str]:
    """`=== resolved knobs` up to the first epoch line, without the `Loaded` lines — the block
    two seeds of one arm must share except for their seed lines. Holds no epoch number."""
    out, on = [], False
    for line in text.splitlines():
        if line.startswith("=== resolved knobs"):
            on = True
        if on and re.match(r"^epoch \d+ ", line):
            break
        if on and not line.startswith("Loaded"):
            out.append(line)
    return out


def run_accept(arm: str, log: str, prev: str | None) -> int:
    """Acceptance lines only. Reads no epoch line, no lower bound, no eval table."""
    with open(log, encoding="utf-8", errors="replace") as f:
        text = f.read()
    head = "\n".join(_setup_block(text))
    if not head:
        print("VOID: no `=== resolved knobs` block in the log")
        return 2
    bad = []
    sp = parse_split(head)
    print(sp["line"])
    bad += split_failures(arm, sp)
    knobs = dict(re.findall(r"knob (\w+)=(\S*)", head))
    want = {"SPLIT_AT": SPLIT_AT, "TRAIN_END_AT": STALE_END if arm == "stale" else FRESH_END,
            "ARCHIVE_OI_SHIFT_MIN": "5", "OI_JOIN_AT_CLOSE": "1", "FEATURE_GROUPS": "legacy",
            "PAIR_EMBED_DIM": "8", "EARLY_STOP_PATIENCE": "20"}
    if arm == "fresh":
        want["TRAIN_MATCH_AT"] = STALE_END
    for k, v in want.items():
        if knobs.get(k) != v:
            bad.append(f"knob {k}={knobs.get(k)!r}, registered {v!r}")
    for k in ("SPLIT_EMBARGO", "ALIGN_AGE_FIX", "COL_DROPOUT_P", "VAL_OFFSET", "TRAIN_FRACTION", "BASKET",
              "BYBIT_OI", "ARCHIVE_PREM", "ARCHIVE_DEPTH", "ALLOW_RECIPE_DRIFT") + (("TRAIN_MATCH_AT",) if arm == "stale" else ()):
        if knobs.get(k) not in (None, "", "0"):
            bad.append(f"knob {k}={knobs[k]} is set")
    print(f"knob SEED={knobs.get('SEED')}  knobs set: {sorted(k for k, v in knobs.items() if v not in ('', '0'))}")
    n_oi = len(re.findall(r"^Archive OI: .*sha8=83c85bd7, shift_min=5", text, flags=re.M))
    checks = {
        "24 `Archive OI … sha8=83c85bd7, shift_min=5` lines (12 train + 12 eval)": n_oi == 24,
        "`OI join: OI_JOIN_AT_CLOSE=1`": "OI join: OI_JOIN_AT_CLOSE=1" in head,
        "`Align age: ALIGN_AGE_FIX=0`": "Align age: ALIGN_AGE_FIX=0" in head,
        "no `Embargo:` line": "Embargo:" not in head,
        "`Feature groups: legacy -> 19 columns`": "Feature groups: legacy -> 19 columns" in head,
        "`Pair embedding: ON dim=8 n_pairs=12`": "Pair embedding: ON dim=8 n_pairs=12" in text,
        "no `BROKEN SCALE`": "BROKEN SCALE" not in text,
        "no traceback": "Traceback (most recent call last)" not in text,
        "`=== finish: DONE`": "=== finish: DONE" in text,
    }
    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f" (found {n_oi})" if name.startswith("24") and not ok else ""))
        if not ok:
            bad.append(name)
    const = parse_constant(head)
    for p, cols in sorted(const.items()):
        print(f"CONSTANT {p}: {len(cols)} {','.join(cols)}")
    if not const:
        bad.append("no `train fit[…] CONSTANT` line")
    pandas_line = re.search(r"pandas ([0-9.]+)\)", head)
    print(f"pandas {pandas_line.group(1) if pandas_line else '?'}; setup block {len(_setup_block(text))} lines")
    if prev:
        with open(prev, encoding="utf-8", errors="replace") as f:
            a, b = _setup_block(f.read()), _setup_block(text)
        diff = [(x, y) for x, y in zip(a, b) if x != y]
        if len(a) != len(b):
            bad.append(f"the setup block has {len(b)} lines, the previous seed's {len(a)}")
        seedish = [d for d in diff if re.search(r"SEED=|seed=", d[0]) and re.search(r"SEED=|seed=", d[1])]
        other = [d for d in diff if d not in seedish]
        print(f"against {os.path.basename(prev)}: {len(diff)} differing lines, {len(seedish)} of them seed lines")
        for x, y in other:
            print(f"  - {x[:200]}\n  + {y[:200]}")
            bad.append("the setup block differs from the previous seed's beyond the seed lines")
    if bad:
        print("\nNOT ACCEPTED:")
        for x in dict.fromkeys(bad):
            print(f"  - {x}")
        return 2
    print("\nlog-side acceptance lines hold (still to check by hand: the run's dump copy = the pinned bytes; "
          "the checkpoint's MD5 distinct; the CONSTANT lists equal across the two arms)")
    return 0


def _fmt(xs) -> str:
    return " / ".join(f"{x:.4f}" for x in xs)


def run_read(stale: dict[str, str], fresh: dict[str, str], log_dir: str = LOG_DIR, out_dir: str = OUT_DIR) -> int:
    ids = {"stale": stale, "fresh": fresh}
    runs = {arm: {seed: read_log(os.path.join(log_dir, f"X29_{arm}_{seed}.log")) for seed in sorted(ids[arm])}
            for arm in ARMS}
    n = len(runs["stale"])
    out = [f"# X29 — freshness at matched training size: the {'six' if n == 6 else 'three'}-seed read", ""]
    bad = validity(runs)
    if bad:
        out += ["**VOID — validity failed; no verdict number is printed.**", ""] + [f"- {x}" for x in bad]
        print("\n".join(out))
        return 2
    ref = runs["stale"]["s1"]["split"]
    out += ["**Validity: PASS.**",
            f"- validation {ref['val']:,} samples [{ref['val_from']} → {ref['val_to']}], identical in all {2 * n} runs",
            f"- stale train {ref['train']:,} [{ref['train_from']} → {ref['train_to']}]"]
    fs = runs["fresh"]["s1"]["split"]
    out += [f"- fresh train {fs['train']:,} [{fs['train_from']} → {fs['train_to']}] (N = {fs['match_n']:,})",
            "- CONSTANT lists equal across the arms; each eval report is its run's selected epoch", ""]
    which = reading(runs)
    key = "plateau_mean_lb" if which == "plateau" else "all_mean_lb"
    other = "all_mean_lb" if which == "plateau" else "plateau_mean_lb"
    lens = {arm: [runs[arm][s]["plateau_len"] for s in sorted(runs[arm])] for arm in ARMS}
    out += [f"**Reading: {'plateau means' if which == 'plateau' else 'all-epoch means (a plateau under 15 epochs)'}** "
            f"— plateau lengths stale {lens['stale']}, fresh {lens['fresh']}.", ""]
    vals = {arm: [runs[arm][s][key] for s in sorted(runs[arm])] for arm in ARMS}
    v = verdict(vals["fresh"], vals["stale"])
    sec = secondary(runs)
    word = v["word"]
    if word == "FRESHER BETTER" and sec["veto"]:
        word = "BETTER-BUT-NOT-EARNING"
    out += [f"## Verdict: {word}" + ("" if v["final"] else f" — NOT FINAL: three more seeds an arm (case {v['three_more']})"), "",
            f"- fresh {_fmt(vals['fresh'])} → **{v['fresh_mean']:.4f}** (sd {v['fresh_sd']:.4f})",
            f"- stale {_fmt(vals['stale'])} → **{v['stale_mean']:.4f}** (sd {v['stale_sd']:.4f})",
            f"- d = **{v['d']:+.4f}**, SE {v['se']:.4f}, bar {v['bar']:.4f}, interval [{v['lo']:+.4f}, {v['hi']:+.4f}]; "
            f"every fresh run above the stale mean: {v['every_fresh_above_stale_mean']}, below: {v['every_fresh_below_stale_mean']}",
            f"- secondary (pooled cov-0.02 gross, selected checkpoints): fresh {sec['fresh']['gross_bps']:+.2f} bps on "
            f"{sec['fresh']['trades']:,} trades {sec['fresh']['per_run']}, stale {sec['stale']['gross_bps']:+.2f} on "
            f"{sec['stale']['trades']:,} {sec['stale']['per_run']} — veto: {sec['veto']}", ""]
    ov = {arm: [runs[arm][s][other] for s in sorted(runs[arm])] for arm in ARMS}
    o = verdict(ov["fresh"], ov["stale"])
    out += ["## Described, no verdict", "",
            f"- the other reading ({'all-epoch' if which == 'plateau' else 'plateau'} means): fresh {_fmt(ov['fresh'])} → "
            f"{o['fresh_mean']:.4f}, stale {_fmt(ov['stale'])} → {o['stale_mean']:.4f}, d {o['d']:+.4f} (SE {o['se']:.4f})"]
    for arm in ARMS:
        rs = [runs[arm][s] for s in sorted(runs[arm])]
        out.append(f"- {arm}: epochs {[r['n_epochs'] for r in rs]}, selected {[r['selected_epoch'] for r in rs]}; "
                   f"selected checkpoints' dir_acc cov 0.05 {[r['eval']['dir_acc_05'] for r in rs]}, "
                   f"cov 0.02 {[r['eval']['dir_acc_02'] for r in rs]}; plateau-mean dir_acc "
                   f"{[round(r['plateau_mean_dir_acc'], 4) for r in rs]}")
    halves = {}
    for arm in ARMS:
        for seed in sorted(ids[arm]):
            rows = dump_rows(ids[arm][seed])
            if rows is not None:
                halves[(arm, seed)] = described_from_dump(rows)
    if len(halves) == 2 * n:
        for arm in ARMS:
            first = [halves[(arm, s)]["first_half"][1] for s in sorted(ids[arm])]
            second = [halves[(arm, s)]["second_half"][1] for s in sorted(ids[arm])]
            out.append(f"- {arm}, selected checkpoints' cov-0.05 Wilson-LB by half of the window: first {_fmt(first)} "
                       f"(mean {np.mean(first):.4f}), second {_fmt(second)} (mean {np.mean(second):.4f})")
        pairs = sorted(next(iter(halves.values()))["per_pair"])
        out.append("- per pair, mean cov-0.05 dir_acc of the selected checkpoints (fresh / stale): " + "; ".join(
            f"{p} {np.nanmean([halves[('fresh', s)]['per_pair'].get(p, (np.nan,))[0] for s in sorted(ids['fresh'])]):.3f}"
            f" / {np.nanmean([halves[('stale', s)]['per_pair'].get(p, (np.nan,))[0] for s in sorted(ids['stale'])]):.3f}"
            for p in pairs))
    else:
        out.append(f"- dumps found for {len(halves)} of {2 * n} runs in {DUMP_DIR} — the by-half and per-pair rows are not printed")
    text = "\n".join(out) + "\n"
    print(text)
    os.makedirs(out_dir, exist_ok=True)
    stem = "read6" if n == 6 else "read"
    with open(os.path.join(out_dir, f"{stem}.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(out_dir, f"{stem}.json"), "w", encoding="utf-8") as f:
        json.dump({"runs": ids, "reading": which, "verdict": {**v, "word": word}, "other_reading": o,
                   "secondary": sec, "values": vals}, f, indent=1, default=str)
    return 0


def add_parser(sub) -> None:
    ap = sub.add_parser("freshness", help="X29 — freshness at matched training size (NEXT_TRAINING_PLAN §2 X29)")
    s = ap.add_subparsers(dest="job", required=True)
    a = s.add_parser("accept", help="one run's acceptance lines — prints no epoch or eval number")
    a.add_argument("--arm", required=True, choices=ARMS)
    a.add_argument("--log", required=True)
    a.add_argument("--prev", default=None, help="the same arm's previous seed's log, for the setup-block diff")
    r = s.add_parser("read", help="the read — once, after every run of both arms is accepted")
    r.add_argument("--stale", required=True, help="s1=<run_id>,s2=<run_id>,s3=<run_id>[,s4=…,s5=…,s6=…]")
    r.add_argument("--fresh", required=True, help="the same seeds of the fresh arm")
    r.add_argument("--log-dir", default=LOG_DIR, help=f"where X29_<arm>_<seed>.log sit (default {LOG_DIR})")
    ap.set_defaults(fn=_main)


def _main(args) -> int:
    if args.job == "accept":
        return run_accept(args.arm, args.log, args.prev)
    if args.job == "read":
        def kv(s):
            return dict(x.split("=", 1) for x in s.split(",") if x.strip())
        return run_read(kv(args.stale), kv(args.fresh), args.log_dir)
    raise SystemExit(f"unknown job {args.job}")
