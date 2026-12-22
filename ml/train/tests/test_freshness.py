"""X29 (NEXT_TRAINING_PLAN §2) — the acceptance helper and the read, on planted logs and rows,
against hand computations.

Run: `./scripts/m3.sh tests/test_freshness.py` (ml_analysis).

What it asserts:
  1. The log parser takes the per-epoch cov-0.05 Wilson lower bound; the plateau is the epochs
     with loss_va within 0.02 of the run's minimum; the selected epoch is the last one saved.
  2. The Split line's fields, and each planted defect of a run's split named.
  3. The verdict by hand: bar max(0.008, 2 × SE); BETTER needs every fresh run above the stale
     mean, WORSE every one below; three more seeds in case (a) and case (b) and not otherwise;
     on six the word is final and NOT SEPARATED reads FLAT.
  4. Plateau means are read only if every run's plateau is at least 15 epochs.
  5. Validity passes on a family built as registered and names each planted defect.
  6. The secondary is pooled gross over pooled trades and vetoes only a shortfall over 5 bps.
  7. `run_read` end to end: three seeds write read.*, six write read6.* and leave read.*
     alone; a void returns 2 and prints no verdict number.
  8. `run_accept` passes a good log printing no epoch or eval number, and names planted
     defects, a setup block differing beyond the seed lines among them.
  9. The by-half rows from a planted dump, by hand.
"""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from m3 import freshness as F  # noqa: E402

CONST = "spread_bps, imbalance, micro_mid, has_book"
N_STALE, N_VAL = 3_700_000, 650_000


def make_log(arm, seed, lbs, loss_va=None, saved=None, train=None, val=N_VAL, match_n=N_STALE,
             const=CONST, oi_lines=24, split_at=F.SPLIT_AT, eval_lb=None, gross=1.0, trades=1000,
             extra_setup="", finish=True):
    n = len(lbs)
    loss_va = loss_va if loss_va is not None else [1.04] * n
    saved = saved if saved is not None else [int(np.argmax(lbs)) + 1]
    end = F.STALE_END if arm == "stale" else F.FRESH_END
    train = train if train is not None else (N_STALE if arm == "stale" else N_STALE + 7)
    m_at, m_n = ("-", "-") if arm == "stale" else (F.STALE_END, match_n)
    t_to = "2025-12-12 23:55 UTC" if arm == "stale" else "2026-06-12 23:55 UTC"
    t_from = "2022-08-19 21:45 UTC" if arm == "stale" else "2023-04-02 10:10 UTC"
    out = ["=== train start ===",
           "=== resolved knobs: EPOCHS=60 SEQ_LEN=384 ===",
           "    knob EARLY_STOP_PATIENCE=20", f"    knob SEED={seed}", "    knob PAIR_EMBED_DIM=8",
           "    knob FEATURE_GROUPS=legacy", "    knob ARCHIVE_OI=/x/metrics_um_5m_83c85bd7.parquet",
           "    knob ARCHIVE_OI_SHIFT_MIN=5", "    knob OI_JOIN_AT_CLOSE=1", f"    knob SPLIT_AT={split_at}",
           f"    knob TRAIN_END_AT={end}"]
    if arm == "fresh":
        out.append(f"    knob TRAIN_MATCH_AT={F.STALE_END}")
    out += [f"seed={seed}", "Feature groups: legacy -> 19 columns (ret_1, …)"]
    out += ["Archive OI: BTCUSDT 1 archive rows a -> b, collector from c (9 rows), sha8=83c85bd7, shift_min=5"] * (oi_lines // 2)
    out += ["Align age: ALIGN_AGE_FIX=0 (legacy ns arithmetic — staleness caps do not fire; pandas 3.1.2)",
            "OI join: OI_JOIN_AT_CLOSE=1 (open interest as of the bar close)"]
    if extra_setup:
        out.append(extra_setup)
    out.append(f"Split train_window_at | split_at={split_at} train_end_at={end} train_match_at={m_at} match_n={m_n} "
               f"gap_samples={52000 if arm == 'stale' else 3456} | train={train} val={val} | "
               f"train [{t_from} → {t_to}] | val [2026-06-14 00:00 UTC → 2026-12-20 20:05 UTC]")
    for p in ("BTCUSDT", "ETHUSDT", "_global"):
        out.append(f"  WARNING [norm] train fit[{p}]: 4/19 features are CONSTANT in the train window (raw std<=1e-08) "
                   f"-> forcing them to 0. Affected: {const}")
    out.append("Pair embedding: ON dim=8 n_pairs=12 (+1 OOV bucket)")
    for i, (lb, lv) in enumerate(zip(lbs, loss_va), 1):
        out.append(f"epoch {i:02d}  loss_tr=1.7300 loss_va={lv:.4f}  val_acc [60m=0.48 240m=0.47 1440m=0.43]  "
                   f"sel@cov0.05 dir_acc={lb + 0.006:.3f} lb={lb:.3f} n_dir=30000 score={lb:.4f} 3cls_pred[d=0.3 f=0.6 u=0.1]")
        if i in saved:
            out.append(f"  saved → /models/m2_multi.pt (primary 240m sel_score={lb:.4f} dir_acc={lb + 0.006:.3f} lb={lb:.3f} n_dir=30000)")
    sel_lb = lbs[saved[-1] - 1] if eval_lb is None else eval_lb
    out += ["=== eval_m2 (/models/m2_multi.pt) ==="]
    out += ["Archive OI: BTCUSDT 1 archive rows a -> b, collector from c (9 rows), sha8=83c85bd7, shift_min=5"] * (oi_lines - oi_lines // 2)
    for h in (60, 240, 1440):
        out += [f"--- Horizon {h}m {'(PRIMARY) ' if h == 240 else ''}---",
                "Fixed-coverage directional edge (top-x% by confidence; stable across models):",
                "   cov   n_gated  conf_thr   dir_acc    edge  wilson_lb    n_dir",
                f" 0.020     13000     0.609     0.599   0.099      0.591     9000",
                f" 0.050     32500     0.572     {sel_lb + 0.006:.3f}   0.057      {sel_lb:.3f}    30010",
                "Fixed-coverage P&L (same slices; net is exactly gross - trades x cost):",
                "   cov   trades      gross  gross_bps     net@14bps  bps/trade      net@5bps  bps/trade    win",
                f" 0.020     {trades}    {gross:+.4f}     +10.00       -0.4000      -4.00       +0.5000      +5.00  0.550",
                f" 0.050     2400    +1.2000      +5.00       -2.1600      -9.00       +0.0000      +0.00  0.530",
                "Side split @ fixed-cov 0.05 (did it learn one mode?):"]
    if finish:
        out.append("=== finish: DONE Thu Dec 24 20:25:53 UTC 2026 ===")
    return "\n".join(out) + "\n"


def _lbs(level, n=30, seed=0):
    rng = np.random.default_rng(seed)
    return list(np.round(level + rng.normal(0, 0.001, n), 3))


def _family(tmp, fresh_levels, stale_levels, overrides=None):
    """Write X29_<arm>_s<i>.log for both arms; `overrides[(arm, i)]` = kwargs for that log."""
    ids = {"stale": {}, "fresh": {}}
    overrides = overrides or {}
    for arm, levels in (("stale", stale_levels), ("fresh", fresh_levels)):
        for i, lv in enumerate(levels, 1):
            kw = overrides.get((arm, i), {})
            with open(os.path.join(tmp, f"X29_{arm}_s{i}.log"), "w") as f:
                f.write(make_log(arm, i, _lbs(lv, seed=(arm == "fresh") * 100 + i), **kw))
            ids[arm][f"s{i}"] = f"2026122{i}T00000{0 if arm == 'stale' else 1}Z"
    return ids


def _load(tmp, ids):
    return {arm: {s: F.read_log(os.path.join(tmp, f"X29_{arm}_{s}.log")) for s in ids[arm]} for arm in F.ARMS}


def test_parser_and_plateau():
    lbs = [0.520, 0.530, 0.540, 0.510, 0.500]
    lv = [1.050, 1.041, 1.045, 1.060, 1.0611]          # min 1.041: plateau = epochs 1..4 (≤ 1.061)
    text = make_log("stale", 1, lbs, loss_va=lv, saved=[1, 3])
    e = F.parse_epochs(text)
    assert e["lb"].tolist() == lbs and e["saved"].tolist() == [True, False, True, False, False]
    r = F.run_numbers(e)
    assert r["plateau_len"] == 4 and abs(r["plateau_mean_lb"] - np.mean(lbs[:4])) < 1e-12
    assert abs(r["all_mean_lb"] - np.mean(lbs)) < 1e-12 and r["selected_epoch"] == 3 and r["selected_lb"] == 0.540
    ev = F.parse_eval(text)
    assert ev["lb_05"] == 0.540 and ev["n_dir_05"] == 30010 and ev["trades_02"] == 1000 and ev["gross_02"] == 1.0
    try:
        F.parse_epochs(text.replace("sel@cov0.05", "sel@cov0.02"))
    except SystemExit:
        pass
    else:
        raise AssertionError("a log at another coverage must be refused")


def test_split_line_and_its_defects():
    sp = F.parse_split(make_log("fresh", 1, [0.52, 0.53]))
    assert sp["split_at"] == F.SPLIT_AT and sp["train_end_at"] == F.FRESH_END and sp["train_match_at"] == F.STALE_END
    assert sp["match_n"] == N_STALE and sp["train"] == N_STALE + 7 and sp["val"] == N_VAL
    assert F.split_failures("fresh", sp, N_STALE) == []
    assert F.split_failures("stale", F.parse_split(make_log("stale", 1, [0.52, 0.53]))) == []
    cases = {
        "over N": dict(train=N_STALE + 12), "under N": dict(train=N_STALE - 1),
        "another stale count": dict(match_n=N_STALE - 5, train=N_STALE),
        "another validation start": dict(split_at="2026-06-15T00:00:00Z"),
    }
    for name, kw in cases.items():
        assert F.split_failures("fresh", F.parse_split(make_log("fresh", 1, [0.52, 0.53], **kw)), N_STALE), name
    # an arm's log read as the other arm
    assert F.split_failures("stale", sp) and F.split_failures("fresh", F.parse_split(make_log("stale", 1, [0.5, 0.5])))


def test_verdict_by_hand():
    s = [0.5200, 0.5210, 0.5190]                        # mean 0.5200, sd 0.0010
    v = F.verdict([0.5330, 0.5340, 0.5320], s)          # d +0.0130, se = sqrt(2e-6/3) = 0.000816
    assert v["word"] == "FRESHER BETTER" and abs(v["bar"] - 0.008) < 1e-12 and v["final"] and v["three_more"] is None
    assert abs(v["se"] - np.sqrt(0.001 ** 2 / 3 * 2)) < 1e-9 and abs(v["d"] - 0.0130) < 1e-9
    v = F.verdict([0.5285, 0.5290, 0.5280], s)          # d +0.0085: over the bar by 0.0005 < 1 SE
    assert v["word"] == "FRESHER BETTER" and v["three_more"] == "a" and not v["final"]
    v = F.verdict([0.5390, 0.5380, 0.5195], s)          # d +0.0122 but one fresh run under the stale mean
    assert v["word"] == "NOT SEPARATED" and not v["every_fresh_above_stale_mean"]
    assert v["bar"] > 0.008 and v["three_more"] == "b"  # 2 SE over the floor; cannot exclude the bar's size
    v = F.verdict([0.5230, 0.5240, 0.5220], s)          # d +0.0030, d + 2 SE = 0.0046 < 0.008
    assert v["word"] == "NOT SEPARATED" and v["three_more"] is None and v["final"]
    v = F.verdict([0.5270, 0.5275, 0.5265], s)          # d +0.0070, d + 2 SE >= 0.008
    assert v["word"] == "NOT SEPARATED" and v["three_more"] == "b"
    v = F.verdict([0.5070, 0.5080, 0.5060], s)          # d −0.0130
    assert v["word"] == "FRESHER WORSE" and v["final"]
    v = F.verdict([0.5110, 0.5120, 0.5205], s)          # d −0.0055, one fresh run above the stale mean
    assert v["word"] == "NOT SEPARATED"
    six = F.verdict([0.5230, 0.5240, 0.5220, 0.5235, 0.5225, 0.5245], s + [0.5205, 0.5195, 0.5200])
    assert six["word"] == "FLAT" and six["final"] and six["three_more"] is None and six["n"] == 6
    six = F.verdict([0.5285, 0.5290, 0.5280, 0.5288, 0.5283, 0.5286], s + [0.5205, 0.5195, 0.5200])
    assert six["word"] == "FRESHER BETTER" and six["final"]      # thin margins are final on six
    for bad in (([0.5, 0.5], [0.5, 0.5]), ([0.5] * 3, [0.5] * 6)):
        try:
            F.verdict(*bad)
        except ValueError:
            continue
        raise AssertionError("three or six an arm")


def test_reading_and_validity_and_secondary():
    tmp = tempfile.mkdtemp(prefix="x29_read_")
    ids = _family(tmp, [0.530, 0.531, 0.529], [0.520, 0.521, 0.519])
    runs = _load(tmp, ids)
    assert F.validity(runs) == [] and F.reading(runs) == "plateau"
    sec = F.secondary(runs)
    assert sec["fresh"]["trades"] == 3000 and abs(sec["fresh"]["gross_bps"] - 10.0) < 1e-9 and not sec["veto"]
    # a short plateau in one run -> all-epoch means for the whole read
    lv = [1.04] * 10 + [1.09] * 20
    ids2 = _family(tmp, [0.530, 0.531, 0.529], [0.520, 0.521, 0.519], overrides={("stale", 2): dict(loss_va=lv)})
    assert F.reading(_load(tmp, ids2)) == "all"
    defects = {
        "validation val=": {("fresh", 2): dict(val=N_VAL - 12)},
        "CONSTANT lists differ": {("fresh", 1): dict(const=CONST + ", oi")},
        "is not within match_n": {("fresh", 3): dict(train=N_STALE + 40)},
        "is not the stale arm's train count": {("fresh", 1): dict(match_n=N_STALE - 3, train=N_STALE - 3)},
        "is not the selected epoch's": {("stale", 1): dict(eval_lb=0.4)},
        "train counts differ across seeds": {("stale", 3): dict(train=N_STALE - 1)},
    }
    for needle, ov in defects.items():
        bad = F.validity(_load(tmp, _family(tmp, [0.530, 0.531, 0.529], [0.520, 0.521, 0.519], overrides=ov)))
        assert any(needle in x for x in bad), (needle, bad)
    # the secondary's veto: fresh 4 bps a trade against stale 10
    ov = {("fresh", i): dict(gross=0.4) for i in (1, 2, 3)}
    sec = F.secondary(_load(tmp, _family(tmp, [0.530, 0.531, 0.529], [0.520, 0.521, 0.519], overrides=ov)))
    assert abs(sec["fresh"]["gross_bps"] - 4.0) < 1e-9 and sec["veto"]
    ov = {("fresh", i): dict(gross=0.6) for i in (1, 2, 3)}
    assert not F.secondary(_load(tmp, _family(tmp, [0.53] * 3, [0.52] * 3, overrides=ov)))["veto"]


def _read(tmp, ids):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = F.run_read(ids["stale"], ids["fresh"], log_dir=tmp, out_dir=os.path.join(tmp, "out"))
    return rc, buf.getvalue()


def test_run_read_end_to_end():
    tmp = tempfile.mkdtemp(prefix="x29_e2e_")
    ids = _family(tmp, [0.540, 0.541, 0.539], [0.520, 0.521, 0.519])
    rc, text = _read(tmp, ids)
    assert rc == 0 and "**Validity: PASS.**" in text and "## Verdict: FRESHER BETTER" in text, text
    assert "Reading: plateau means" in text and "the by-half and per-pair rows are not printed" in text
    first = open(os.path.join(tmp, "out", "read.md")).read()
    ids6 = _family(tmp, [0.522, 0.523, 0.521, 0.524, 0.520, 0.522], [0.520, 0.521, 0.519, 0.522, 0.518, 0.520])
    rc, text = _read(tmp, ids6)
    assert rc == 0 and "## Verdict: FLAT" in text and "six-seed read" in text, text
    assert open(os.path.join(tmp, "out", "read.md")).read() == first and os.path.exists(os.path.join(tmp, "out", "read6.md"))
    ids_bad = _family(tmp, [0.540, 0.541, 0.539], [0.520, 0.521, 0.519], overrides={("fresh", 2): dict(val=N_VAL - 1)})
    rc, text = _read(tmp, ids_bad)
    assert rc == 2 and "VOID" in text and "Verdict" not in text and "d = " not in text, text
    # an extension case says so in the heading
    rc, text = _read(tmp, _family(tmp, [0.5275, 0.5280, 0.5270], [0.520, 0.521, 0.519]))
    assert rc == 0 and "NOT FINAL: three more seeds an arm" in text, text


def _accept(arm, path, prev=None):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = F.run_accept(arm, path, prev)
    return rc, buf.getvalue()


def test_run_accept():
    tmp = tempfile.mkdtemp(prefix="x29_acc_")

    def w(name, text):
        p = os.path.join(tmp, name)
        with open(p, "w") as f:
            f.write(text)
        return p
    a1 = w("a1.log", make_log("fresh", 1, _lbs(0.53)))
    a2 = w("a2.log", make_log("fresh", 2, _lbs(0.53, seed=5)))
    rc, text = _accept("fresh", a1)
    assert rc == 0 and "log-side acceptance lines hold" in text, text
    for needle in ("lb=", "dir_acc", "epoch 0", "saved", "sel_score", "wilson", "gross"):
        assert needle not in text, needle                  # no epoch or eval number is printed
    rc, text = _accept("fresh", a2, a1)
    assert rc == 0 and "2 of them seed lines" in text, text
    cases = {
        "the other arm": ("stale", make_log("fresh", 1, _lbs(0.53)), None),
        "missing OI lines": ("fresh", make_log("fresh", 1, _lbs(0.53), oi_lines=22), None),
        "not finished": ("fresh", make_log("fresh", 1, _lbs(0.53), finish=False), None),
        "another split": ("fresh", make_log("fresh", 1, _lbs(0.53), split_at="2026-06-15T00:00:00Z"), None),
        "setup differs": ("fresh", make_log("fresh", 2, _lbs(0.53), extra_setup="Embargo-free extra line"), a1),
        "an embargo": ("fresh", make_log("fresh", 1, _lbs(0.53), extra_setup="Embargo: SPLIT_EMBARGO=1 dropped 3 train"), None),
    }
    for name, (arm, body, prev) in cases.items():
        rc, text = _accept(arm, w("bad.log", body), prev)
        assert rc == 2 and "NOT ACCEPTED" in text, (name, text)
        assert "lb=" not in text and "dir_acc" not in text, name


def test_described_from_dump_by_hand():
    ts = np.arange(100, dtype=np.int64)
    conf = np.where(np.arange(100) % 10 == 0, 0.9, 0.5)          # ten gated bars at cov 0.10 — use 0.05 → five
    conf[[0, 10, 20, 60, 70]] = 0.95                             # the top five: three early, two late
    side = np.ones(100, dtype=np.int64)
    y = np.ones(100, dtype=np.int64)
    y[20] = -1                                                    # one early miss
    y[70] = 0                                                     # one late flat (not scored)
    rows = pd.DataFrame({"ts": ts, "pair": ["A"] * 50 + ["B"] * 50, "side": side, "conf": conf, "y": y})
    d = F.described_from_dump(rows)
    assert d["whole"][0] == 3 / 4 and d["whole"][2] == 4
    assert d["first_half"][0] == 2 / 3 and d["first_half"][2] == 3
    assert d["second_half"][0] == 1.0 and d["second_half"][2] == 1
    assert d["per_pair"]["A"][2] == 3 and d["per_pair"]["B"][2] == 1


if __name__ == "__main__":
    tests = (test_parser_and_plateau, test_split_line_and_its_defects, test_verdict_by_hand,
             test_reading_and_validity_and_secondary, test_run_read_end_to_end, test_run_accept,
             test_described_from_dump_by_hand)
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} passed")
