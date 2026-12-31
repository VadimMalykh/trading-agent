"""X32 (NEXT_TRAINING_PLAN §2) — two passive averaged copies of the weights scored beside the
raw weights inside each run: the acceptance helper and the read.

Each run of X8″'s recipe with `AVG_WEIGHTS=1` prints, per epoch, after the unchanged
`epoch NN` line: `X32 raw` (the raw weights' cov-0.05 Wilson lower bound on the 240m head to
five decimals, and the gross bps of the top 2 % of bars), `X32 avg1` (the same for the mean of
the weights over that epoch's optimiser steps) and, from epoch 2, `X32 avgc` (the mean over
every step from the first step of epoch 2).

The registered statistic sets each copy against the raw scores of the SAME stretch of
training, by the trapezoid rule on the epoch-end raw scores R_k, so that a copy which is merely
older than a decaying raw series reads zero, not a gain:

    d1_k = avg1_k − ½ (R_{k−1} + R_k)                              k ≥ 2, k and k−1 on the plateau
    dc_k = avgc_k − (½ R_1 + R_2 + … + R_{k−1} + ½ R_k) / (k − 1)   k ≥ 3, k on the plateau

plateau = the epochs whose raw loss_va is within 0.02 of the run's raw minimum (§0.3). Per run
D = the mean of d over its eligible epochs (at least five, or the arm is NOT READ). Family:
D̄ = mean of the runs' D, SE = sd / √n, bar = max(0.008, 2 × SE); D̄ ≥ bar with every run
positive → AVERAGING HELPS; D̄ ≤ −bar with every run negative → AVERAGING HURTS; else FLAT.

  m3 avgw accept --log <log> [--prev <the previous seed's log>] [--const-ref <an X8″ log>]
      setup lines and line COUNTS only — never an epoch, X32 or eval number.
  m3 avgw read --runs s1=<id>,s2=<id>,s3=<id>[,s4=…,s5=…,s6=…]
      validity first (a failure prints VOID and no verdict number), then both arms' words.

Torch-free; runs in the analysis image through scripts/m3.sh.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

import numpy as np

from .freshness import _setup_block, parse_constant, parse_epochs

# The registration's constants — none is a knob.
ARMS = ("avg1", "avgc")
PLATEAU_BAND = 0.02
MIN_ELIGIBLE = 5                  # eligible epochs an arm needs in every run
BAR_FLOOR = 0.008
SECONDARY_VETO_BPS = 5.0
X0_TRAIN, X0_VAL = 3724724, 931182
X0_VAL_FROM, X0_VAL_TO = "2025-12-14 09:35 UTC", "2026-09-09 20:05 UTC"
# X8″ s1–s3 and the six-seed family, from the record (NEXT_TRAINING_PLAN §2 X8″, X8″-6).
X8PP_PLATEAU = (0.5334, 0.5363, 0.5350)
X8PP_ALL = (0.5259, 0.5276, 0.5254)
X8PP6_PLATEAU, X8PP6_ALL = 0.5323, 0.5242
DRIFT_ALARM = 0.008
OUT_DIR = "output/avgw"
LOG_DIR = os.path.join(OUT_DIR, "logs")

_X32_RE = re.compile(
    r"^X32 (raw|avg1|avgc)\s+ep=(\d+)(?: steps=(\d+) va=([0-9.]+))? wlb05=([0-9.]+) acc05=([0-9.]+) "
    r"n05=(\d+) g02=([+-][0-9.]+) n02=(\d+)\s*$")
_SPLIT_RE = re.compile(
    r"Split global_time \| val_frac=(\S+) val_offset=(\S+) train_frac=(\S+) \| train=(\d+) val=(\d+) \| "
    r"train \[(.+?) → (.+?)\] \| val \[(.+?) → (.+?)\]")
AVG_LINE = "Avg weights: AVG_WEIGHTS=1 (passive;"


# --- parsing --------------------------------------------------------------------------------

def parse_x32(text: str) -> dict[tuple[str, int], list[dict]]:
    """(arm, epoch) → every `X32` line printed for it (more than one is a validity failure)."""
    out: dict[tuple[str, int], list[dict]] = {}
    for raw in text.splitlines():
        if not raw.startswith("X32 "):
            continue
        m = _X32_RE.match(raw)
        if not m:
            raise SystemExit(f"an `X32` line does not parse: {raw[:160]!r}")
        row = {"steps": None if m.group(3) is None else int(m.group(3)),
               "va": None if m.group(4) is None else float(m.group(4)),
               "wlb05": float(m.group(5)), "acc05": float(m.group(6)), "n05": int(m.group(7)),
               "g02": float(m.group(8)), "n02": int(m.group(9))}
        out.setdefault((m.group(1), int(m.group(2))), []).append(row)
    return out


def parse_split(text: str) -> dict | None:
    hits = {m.group(0): m for m in (_SPLIT_RE.search(x) for x in text.splitlines()) if m}
    if len(hits) != 1:
        return None
    m = next(iter(hits.values()))
    return {"line": m.group(0), "val_frac": m.group(1), "val_offset": m.group(2), "train_frac": m.group(3),
            "train": int(m.group(4)), "val": int(m.group(5)), "train_from": m.group(6), "train_to": m.group(7),
            "val_from": m.group(8), "val_to": m.group(9)}


def split_failures(sp: dict | None) -> list[str]:
    if sp is None:
        return ["not exactly one `Split global_time` line"]
    bad = []
    if (sp["train"], sp["val"]) != (X0_TRAIN, X0_VAL):
        bad.append(f"train={sp['train']} val={sp['val']}, X0's are {X0_TRAIN} / {X0_VAL}")
    if (sp["val_from"], sp["val_to"]) != (X0_VAL_FROM, X0_VAL_TO):
        bad.append(f"val [{sp['val_from']} → {sp['val_to']}], X0's is [{X0_VAL_FROM} → {X0_VAL_TO}]")
    if (sp["val_frac"], sp["val_offset"], sp["train_frac"]) != ("0.2", "0.0", "0.0"):
        bad.append(f"val_frac={sp['val_frac']} val_offset={sp['val_offset']} train_frac={sp['train_frac']}")
    return bad


def read_log(path: str) -> dict:
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    e = parse_epochs(text)
    head = "\n".join(_setup_block(text))
    seed = re.search(r"knob SEED=(\d+)", head)
    return {"path": path, "md5": hashlib.md5(text.encode("utf-8", "replace")).hexdigest(),
            "epochs": e, "x32": parse_x32(text), "split": parse_split(head), "avg_line": AVG_LINE in head,
            "seed": int(seed.group(1)) if seed else None, "constant": parse_constant(head)}


# --- validity -------------------------------------------------------------------------------

def run_failures(r: dict) -> list[str]:
    """One run's registered validity lines; empty = holds."""
    bad = list(split_failures(r["split"]))
    if not r["avg_line"]:
        bad.append("no `Avg weights: AVG_WEIGHTS=1` line in the setup block")
    e, x = r["epochs"], r["x32"]
    n = len(e)
    for arm, first in (("raw", 1), ("avg1", 1), ("avgc", 2)):
        got = sorted(k[1] for k in x if k[0] == arm)
        if got != list(range(first, n + 1)):
            bad.append(f"`X32 {arm}` lines on epochs {got[:3]}…{got[-1:]} ({len(got)}), expected {first}…{n}")
        dup = [k[1] for k in x if k[0] == arm and len(x[k]) > 1]
        if dup:
            bad.append(f"`X32 {arm}` printed more than once on epochs {sorted(dup)}")
    if bad:
        return bad
    for k in range(1, n + 1):
        row, ep = x[("raw", k)][0], e.iloc[k - 1]
        if abs(row["wlb05"] - float(ep["lb"])) > 0.00051 or row["n05"] != int(ep["n_dir"]):
            bad.append(f"epoch {k}: `X32 raw` ({row['wlb05']}, n05 {row['n05']}) is not the epoch line's "
                       f"(lb {ep['lb']}, n_dir {int(ep['n_dir'])})")
    steps = {x[("avg1", k)][0]["steps"] for k in range(1, n + 1)}
    if len(steps) != 1 or None in steps:
        bad.append(f"avg1's step count is not one number on every epoch: {sorted(map(str, steps))}")
    else:
        spe = next(iter(steps))
        wrong = [k for k in range(2, n + 1) if x[("avgc", k)][0]["steps"] != (k - 1) * spe]
        if wrong:
            bad.append(f"avgc's step count is not (k − 1) × {spe} on epochs {wrong}")
    if n >= 2:
        a, c = x[("avg1", 2)][0], x[("avgc", 2)][0]
        if any(a[f] != c[f] for f in ("va", "wlb05", "acc05", "n05", "g02", "n02")):
            bad.append("at epoch 2 the `avgc` line is not the `avg1` line")
    return bad


def validity(runs: dict[str, dict]) -> list[str]:
    bad = []
    seeds = sorted(runs)
    n = len(seeds)
    if n not in (3, 6) or seeds != [f"s{i}" for i in range(1, n + 1)]:
        return [f"the seeds must be s1…s3 or s1…s6, got {seeds}"]
    for s, r in runs.items():
        bad += [f"{s}: {x}" for x in run_failures(r)]
        if r["seed"] != int(s[1:]):
            bad.append(f"{s}: the log's `knob SEED` is {r['seed']}")
    if len({r["md5"] for r in runs.values()}) != n or len({r["path"] for r in runs.values()}) != n:
        bad.append("two seeds are the same log")
    return bad


# --- the statistic --------------------------------------------------------------------------

def _series(r: dict, key: str) -> dict[str, np.ndarray]:
    """Index k = epoch (index 0 unused); avgc is NaN at epoch 1."""
    n = len(r["epochs"])
    out = {a: np.full(n + 1, np.nan) for a in ("raw",) + ARMS}
    for (arm, k), rows in r["x32"].items():
        v = rows[0][key]
        out[arm][k] = np.nan if v is None else v
    return out


def plateau_mask(r: dict) -> np.ndarray:
    """mask[k] for epoch k (mask[0] False): raw loss_va within PLATEAU_BAND of the run's minimum."""
    va = r["epochs"]["loss_va"].to_numpy(np.float64)
    return np.concatenate([[False], va <= va.min() + PLATEAU_BAND + 1e-12])


def lag_matched(raw: np.ndarray, avg1: np.ndarray, avgc: np.ndarray) -> dict[str, np.ndarray]:
    """d1_k and dc_k for every epoch (NaN where undefined). raw/avg1/avgc are indexed by epoch."""
    n = len(raw) - 1
    d1, dc = np.full(n + 1, np.nan), np.full(n + 1, np.nan)
    for k in range(2, n + 1):
        d1[k] = avg1[k] - 0.5 * (raw[k - 1] + raw[k])
    for k in range(3, n + 1):
        trap = (0.5 * raw[1] + raw[2:k].sum() + 0.5 * raw[k]) / (k - 1)
        dc[k] = avgc[k] - trap
    return {"avg1": d1, "avgc": dc}


def eligible(mask: np.ndarray) -> dict[str, np.ndarray]:
    """avg1: k ≥ 2 with k and k−1 on the plateau; avgc: k ≥ 3 on the plateau."""
    n = len(mask) - 1
    e1, ec = np.zeros(n + 1, bool), np.zeros(n + 1, bool)
    for k in range(2, n + 1):
        e1[k] = mask[k] and mask[k - 1]
    for k in range(3, n + 1):
        ec[k] = mask[k]
    return {"avg1": e1, "avgc": ec}


def run_stat(r: dict) -> dict:
    mask = plateau_mask(r)
    el = eligible(mask)
    w = _series(r, "wlb05")
    g = _series(r, "g02")
    dw = lag_matched(w["raw"], w["avg1"], w["avgc"])
    dg = lag_matched(g["raw"], g["avg1"], g["avgc"])
    n = len(mask) - 1
    allk = {"avg1": np.arange(n + 1) >= 2, "avgc": np.arange(n + 1) >= 3}
    out = {"n_epochs": n, "plateau_len": int(mask.sum()), "plateau_last": int(np.nonzero(mask)[0].max())}
    for arm in ARMS:
        m = el[arm]
        same = w[arm] - w["raw"]
        out[arm] = {
            "n_eligible": int(m.sum()),
            "D": float(dw[arm][m].mean()) if m.any() else float("nan"),
            "G": float(dg[arm][m].mean()) if m.any() else float("nan"),
            "D_all_epochs": float(dw[arm][allk[arm]].mean()) if allk[arm].any() else float("nan"),
            "same_epoch_plateau": float(same[m].mean()) if m.any() else float("nan"),
            "same_epoch_all": float(same[allk[arm]].mean()) if allk[arm].any() else float("nan"),
            "sd_plateau": float(w[arm][m].std(ddof=1)) if m.sum() > 1 else float("nan"),
            "raw_sd_plateau": float(w["raw"][m].std(ddof=1)) if m.sum() > 1 else float("nan"),
            "max": float(np.nanmax(w[arm][1:])), "mean_plateau": float(w[arm][m].mean()) if m.any() else float("nan"),
            "acc05_plateau": float(_series(r, "acc05")[arm][m].mean()) if m.any() else float("nan"),
            "va_plateau": float(np.nanmean(_series(r, "va")[arm][m])) if m.any() else float("nan"),
            "d_at_plateau_last": float(dw[arm][out["plateau_last"]]),
        }
    e = r["epochs"]
    pl = e[e["loss_va"] <= e["loss_va"].min() + PLATEAU_BAND + 1e-12]
    out["raw"] = {"plateau_mean_lb": float(pl["lb"].mean()), "all_mean_lb": float(e["lb"].mean()),
                  "loss_va_plateau": float(pl["loss_va"].mean()), "max": float(np.nanmax(w["raw"][1:])),
                  "acc05_plateau": float(_series(r, "acc05")["raw"][mask].mean())}
    return out


def verdict(ds: list[float]) -> dict:
    """The registered rule on the runs' D. On three seeds it also says whether three more are
    owed: (a) a HELPS / HURTS whose margin over the bar is under one SE, (b) a FLAT with
    D̄ + 2 SE ≥ the bar's floor. On six the word is final."""
    d = np.asarray(ds, np.float64)
    n = len(d)
    if n not in (3, 6):
        raise ValueError("three or six runs")
    mean, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(n))
    bar = max(BAR_FLOOR, 2 * se)
    if mean >= bar and bool((d > 0).all()):
        word = "AVERAGING HELPS"
    elif mean <= -bar and bool((d < 0).all()):
        word = "AVERAGING HURTS"
    else:
        word = "FLAT"
    lo, hi = mean - 2 * se, mean + 2 * se
    small = None
    if word == "FLAT" and lo > 0:
        small = "a small gain detected, under the bar"
    elif word == "FLAT" and hi < 0:
        small = "a small cost detected, under the bar"
    case = None
    if n == 3:
        if word != "FLAT" and (abs(mean) - bar) < se:
            case = "a"
        elif word == "FLAT" and hi >= BAR_FLOOR:
            case = "b"
    return {"n": n, "D": mean, "se": se, "bar": bar, "lo": lo, "hi": hi, "word": word, "small": small,
            "every_positive": bool((d > 0).all()), "every_negative": bool((d < 0).all()),
            "three_more": case, "final": case is None,
            "margin_over_bar_in_se": float((abs(mean) - bar) / se) if se > 0 else float("nan")}


def arm_read(stats: dict[str, dict], arm: str) -> dict:
    """One arm over the runs given: NOT READ if any run has under MIN_ELIGIBLE eligible epochs."""
    seeds = sorted(stats)
    short = [s for s in seeds if stats[s][arm]["n_eligible"] < MIN_ELIGIBLE]
    if short:
        return {"word": "NOT READ (plateau too short)", "short": short, "final": True, "three_more": None,
                "n_eligible": [stats[s][arm]["n_eligible"] for s in seeds]}
    v = verdict([stats[s][arm]["D"] for s in seeds])
    g = float(np.mean([stats[s][arm]["G"] for s in seeds]))
    v["g02_diff_bps"] = g
    v["veto"] = bool(v["word"] == "AVERAGING HELPS" and g < -SECONDARY_VETO_BPS)
    if v["veto"]:
        v["word"] = "HELPS-BUT-NOT-EARNING"
    v["per_run"] = [stats[s][arm]["D"] for s in seeds]
    v["n_eligible"] = [stats[s][arm]["n_eligible"] for s in seeds]
    return v


# --- commands -------------------------------------------------------------------------------

def run_accept(log: str, prev: str | None, const_ref: str | None) -> int:
    """Acceptance lines only. Prints setup lines and line COUNTS — no epoch, X32 or eval number."""
    with open(log, encoding="utf-8", errors="replace") as f:
        text = f.read()
    block = _setup_block(text)
    head = "\n".join(block)
    if not head:
        print("VOID: no `=== resolved knobs` block in the log")
        return 2
    bad = []
    sp = parse_split(head)
    print(sp["line"] if sp else "(no single `Split global_time` line)")
    bad += split_failures(sp)
    knobs = dict(re.findall(r"knob (\w+)=(\S*)", head))
    want = {"AVG_WEIGHTS": "1", "ARCHIVE_OI_SHIFT_MIN": "5", "OI_JOIN_AT_CLOSE": "1", "FEATURE_GROUPS": "legacy",
            "PAIR_EMBED_DIM": "8", "EARLY_STOP_PATIENCE": "20", "CANDLE_INTERVAL": "5m"}
    for k, v in want.items():
        if knobs.get(k) != v:
            bad.append(f"knob {k}={knobs.get(k)!r}, registered {v!r}")
    if "83c85bd7" not in knobs.get("ARCHIVE_OI", ""):
        bad.append(f"knob ARCHIVE_OI={knobs.get('ARCHIVE_OI')!r} is not the 83c85bd7 archive")
    for k in ("SPLIT_EMBARGO", "ALIGN_AGE_FIX", "COL_DROPOUT_P", "VAL_OFFSET", "VAL_FRACTION", "TRAIN_FRACTION",
              "BASKET", "SPLIT_AT", "TRAIN_END_AT", "TRAIN_MATCH_AT", "BYBIT_OI", "ARCHIVE_PREM", "ARCHIVE_DEPTH",
              "ALLOW_RECIPE_DRIFT"):
        if knobs.get(k) not in (None, "", "0"):
            bad.append(f"knob {k}={knobs[k]} is set")
    print(f"knob SEED={knobs.get('SEED')}  knobs set: {sorted(k for k, v in knobs.items() if v not in ('', '0'))}")
    n_oi = len(re.findall(r"^Archive OI: .*sha8=83c85bd7, shift_min=5", text, flags=re.M))
    n_epoch = len(re.findall(r"^epoch \d+\s+loss_tr=", text, flags=re.M))
    n_x = {a: len(re.findall(rf"^X32 {a}\s+ep=\d+ ", text, flags=re.M)) for a in ("raw",) + ARMS}
    const = parse_constant(head)
    n_const = {p: len(c) for p, c in const.items()}
    checks = {
        "24 `Archive OI … sha8=83c85bd7, shift_min=5` lines (12 train + 12 eval)": n_oi == 24,
        "`OI join: OI_JOIN_AT_CLOSE=1`": "OI join: OI_JOIN_AT_CLOSE=1" in head,
        "`Align age: ALIGN_AGE_FIX=0`": "Align age: ALIGN_AGE_FIX=0" in head,
        "no `Embargo:` line": "Embargo:" not in head,
        "`Col dropout: COL_DROPOUT_P=0 (off)`": "Col dropout: COL_DROPOUT_P=0 (off)" in head,
        "`Avg weights: AVG_WEIGHTS=1 (passive; …)`": AVG_LINE in head,
        "`Feature groups: legacy -> 19 columns`": "Feature groups: legacy -> 19 columns" in head,
        "`Pair embedding: ON dim=8 n_pairs=12`": "Pair embedding: ON dim=8 n_pairs=12" in text,
        "no `BROKEN SCALE`": "BROKEN SCALE" not in text,
        "no traceback": "Traceback (most recent call last)" not in text,
        "`=== finish: DONE`": "=== finish: DONE" in text,
        "CONSTANT lists: 13, eleven pairs 11 of 19, WLDUSDT and `_global` 10":
            len(n_const) == 13 and all(v == (10 if p in ("WLDUSDT", "_global") else 11) for p, v in n_const.items()),
        f"line counts: {n_epoch} epoch lines, `X32 raw` {n_x['raw']}, `X32 avg1` {n_x['avg1']}, `X32 avgc` {n_x['avgc']}":
            n_epoch >= 2 and n_x["raw"] == n_epoch and n_x["avg1"] == n_epoch and n_x["avgc"] == n_epoch - 1,
    }
    for name, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f" (found {n_oi})" if name.startswith("24") and not ok else ""))
        if not ok:
            bad.append(name)
    for p, cols in sorted(const.items()):
        print(f"CONSTANT {p}: {len(cols)} {','.join(cols)}")
    if const_ref:
        with open(const_ref, encoding="utf-8", errors="replace") as f:
            ref = parse_constant("\n".join(_setup_block(f.read())))
        same = ref == const
        print(f"{'ok  ' if same else 'FAIL'} CONSTANT lists equal {os.path.basename(const_ref)}'s")
        if not same:
            bad.append(f"the CONSTANT lists differ from {os.path.basename(const_ref)}'s")
    pandas_line = re.search(r"pandas ([0-9.]+)\)", head)
    print(f"pandas {pandas_line.group(1) if pandas_line else '?'}; setup block {len(block)} lines")
    if prev:
        with open(prev, encoding="utf-8", errors="replace") as f:
            a, b = _setup_block(f.read()), block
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
    print("\nlog-side acceptance lines hold (still to check by hand: the run's dump copy = the pinned bytes "
          "1136307404 / RqQnXg==; the checkpoint pushed, its MD5 its own)")
    return 0


def _fmt(xs, p=4) -> str:
    return " / ".join(f"{x:+.{p}f}" for x in xs)


def _arm_lines(name: str, v: dict, three: dict | None) -> list[str]:
    label = {"avg1": "avg1 — the epoch's own step mean", "avgc": "avgc — the running step mean from epoch 2"}[name]
    if v["word"].startswith("NOT READ"):
        return [f"## {label}: NOT READ (plateau too short)", "",
                f"- eligible epochs by run {v['n_eligible']}; at least {MIN_ELIGIBLE} needed in every run ({v['short']} short)", ""]
    if three is not None and three["final"]:
        head = (f"## {label}: {three['word']} — FINAL ON THREE SEEDS; the six-seed row below is described only")
    else:
        tail = "" if v["final"] else f" — NOT FINAL: seeds 4–6 are owed (case {v['three_more']})"
        head = f"## {label}: {v['word']}" + (f" — {v['small']}" if v["small"] else "") + tail
    return [head, "",
            f"- D by run {_fmt(v['per_run'])} → **D̄ = {v['D']:+.4f}**, SE {v['se']:.4f}, bar {v['bar']:.4f}, "
            f"interval [{v['lo']:+.4f}, {v['hi']:+.4f}]; every run positive: {v['every_positive']}, "
            f"negative: {v['every_negative']}; eligible epochs {v['n_eligible']}",
            f"- secondary (the same lag-matched difference on the top-2 % gross, bps): {v['g02_diff_bps']:+.2f} — "
            f"veto: {v['veto']}", ""]


def run_read(ids: dict[str, str], log_dir: str = LOG_DIR, out_dir: str = OUT_DIR) -> int:
    runs = {s: read_log(os.path.join(log_dir, f"X32_{s}.log")) for s in sorted(ids)}
    n = len(runs)
    out = [f"# X32 — averaged copies of the weights against the raw weights: the {'six' if n == 6 else 'three'}-seed read", ""]
    bad = validity(runs)
    if bad:
        out += ["**VOID — validity failed; no verdict number is printed.**", ""] + [f"- {x}" for x in bad]
        print("\n".join(out))
        return 2
    stats = {s: run_stat(r) for s, r in runs.items()}
    seeds = sorted(stats)
    out += ["**Validity: PASS.**",
            f"- X0's split on every run (train {X0_TRAIN:,}, val {X0_VAL:,} [{X0_VAL_FROM} → {X0_VAL_TO}]); "
            "the `Avg weights:` line; one `X32 raw` / `avg1` line an epoch and `avgc` from epoch 2; `X32 raw` is the "
            "epoch line's own bound and count; step counts; `avgc` = `avg1` at epoch 2",
            f"- epochs {[stats[s]['n_epochs'] for s in seeds]}, raw plateau lengths {[stats[s]['plateau_len'] for s in seeds]}", ""]
    rp = [stats[s]["raw"]["plateau_mean_lb"] for s in seeds]
    ra = [stats[s]["raw"]["all_mean_lb"] for s in seeds]
    drift = abs(np.mean(rp) - X8PP6_PLATEAU) > DRIFT_ALARM or abs(np.mean(ra) - X8PP6_ALL) > DRIFT_ALARM
    out += [("⚠️ **Said first: the raw arm is more than 0.008 from X8″₆ — image or data drift; the within-run "
             "words below still stand.** " if drift else "") +
            f"Raw arm (the epoch lines, §0.3): plateau means {' / '.join(f'{x:.4f}' for x in rp)} → {np.mean(rp):.4f} "
            f"(X8″ s1–s3 {' / '.join(f'{x:.4f}' for x in X8PP_PLATEAU)}, X8″₆ {X8PP6_PLATEAU}); all-epoch "
            f"{' / '.join(f'{x:.4f}' for x in ra)} → {np.mean(ra):.4f} (X8″ s1–s3 "
            f"{' / '.join(f'{x:.4f}' for x in X8PP_ALL)}, X8″₆ {X8PP6_ALL}).", ""]
    res, three = {}, {}
    for arm in ARMS:
        res[arm] = arm_read(stats, arm)
        three[arm] = arm_read({s: stats[s] for s in ("s1", "s2", "s3")}, arm) if n == 6 else None
        out += _arm_lines(arm, res[arm], three[arm])
    owed = [a for a in ARMS if n == 3 and not res[a]["final"]]
    out += [("**Seeds 4, 5, 6 are owed** (for " + ", ".join(owed) + "), then one read on six by the same rule."
             if owed else "**No further seed is owed; the words above are final.**"), "",
            "## Described, no verdict", ""]
    def j(xs):
        return " / ".join(f"{x:.4f}" for x in xs)

    raw_max = j([stats[s]["raw"]["max"] for s in seeds])
    raw_va = j([stats[s]["raw"]["loss_va_plateau"] for s in seeds])
    raw_acc = j([stats[s]["raw"]["acc05_plateau"] for s in seeds])
    for arm in ARMS:
        a = [stats[s][arm] for s in seeds]
        out += [f"- {arm}: same-epoch difference (copy at k − raw at k; biased toward the copy in the tail) on the "
                f"plateau {_fmt([x['same_epoch_plateau'] for x in a])}, over all epochs "
                f"{_fmt([x['same_epoch_all'] for x in a])}; lag-matched over all epochs "
                f"{_fmt([x['D_all_epochs'] for x in a])}; at the plateau's last epoch "
                f"{_fmt([x['d_at_plateau_last'] for x in a])}",
                f"- {arm}: sd of the series over its eligible epochs {j([x['sd_plateau'] for x in a])} against the "
                f"raw series' {j([x['raw_sd_plateau'] for x in a])}; its maximum {j([x['max'] for x in a])} against "
                f"its eligible-epoch mean {j([x['mean_plateau'] for x in a])} (raw maxima {raw_max}); validation "
                f"loss {j([x['va_plateau'] for x in a])} against the raw plateau's {raw_va}; acc05 "
                f"{j([x['acc05_plateau'] for x in a])} against {raw_acc}"]
    text = "\n".join(out) + "\n"
    print(text)
    os.makedirs(out_dir, exist_ok=True)
    stem = "read6" if n == 6 else "read"
    with open(os.path.join(out_dir, f"{stem}.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(out_dir, f"{stem}.json"), "w", encoding="utf-8") as f:
        json.dump({"runs": ids, "verdicts": res, "three_seed": three, "stats": stats}, f, indent=1, default=str)
    return 0


def add_parser(sub) -> None:
    ap = sub.add_parser("avgw", help="X32 — averaged copies of the weights beside the raw weights "
                                     "(NEXT_TRAINING_PLAN §2 X32)")
    s = ap.add_subparsers(dest="job", required=True)
    a = s.add_parser("accept", help="one run's acceptance lines — prints no epoch, X32 or eval number")
    a.add_argument("--log", required=True)
    a.add_argument("--prev", default=None, help="the previous seed's log, for the setup-block diff")
    a.add_argument("--const-ref", default=None, help="a control log whose CONSTANT lists this run's must equal")
    r = s.add_parser("read", help="the read — once, after every run is accepted")
    r.add_argument("--runs", required=True, help="s1=<run_id>,s2=<run_id>,s3=<run_id>[,s4=…,s5=…,s6=…]")
    r.add_argument("--log-dir", default=LOG_DIR, help=f"where X32_<seed>.log sit (default {LOG_DIR})")
    ap.set_defaults(fn=_main)


def _main(args) -> int:
    if args.job == "accept":
        return run_accept(args.log, args.prev, args.const_ref)
    if args.job == "read":
        return run_read(dict(x.split("=", 1) for x in args.runs.split(",") if x.strip()), args.log_dir)
    raise SystemExit(f"unknown job {args.job}")
