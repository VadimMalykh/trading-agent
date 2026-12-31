"""X32 (NEXT_TRAINING_PLAN §2) — the acceptance helper and the read, on planted logs, against
hand computations. Written after the registration's commit; no real log is read.

Run: `./scripts/m3.sh tests/test_avgw.py` (ml_analysis).

What it asserts:
  1. The lag-matched differences by hand: d1_k = avg1_k − ½ (R_{k−1} + R_k);
     dc_k = avgc_k − trapezoid mean of R over epochs 1…k.
  2. THE CONTROL: on a decaying raw series, copies that are only OLDER (each scores exactly
     the raw scores it spans) read D = 0 on both arms — while the plain same-epoch difference
     reads a gain. A planted gain of g on top reads D = g.
  3. Eligible epochs: avg1 needs k and k−1 on the raw plateau, avgc needs k ≥ 3 on it; the
     plateau is the raw loss_va within 0.02 of the run's minimum.
  4. The verdict by hand: bar max(0.008, 2 × SE); HELPS needs every run positive, HURTS every
     run negative; FLAT with an interval clear of zero says "small gain / cost"; three more
     seeds in case (a) and case (b) and not otherwise; on six the word is final.
  5. An arm with under five eligible epochs on any run is NOT READ.
  6. The secondary vetoes a HELPS whose top-2 % gross difference is under −5 bps.
  7. Validity passes on a family built as registered and names each planted defect.
  8. `run_read` end to end: three seeds write read.*, six write read6.* (an arm final on three
     stays final) and leave read.* alone; a void returns 2 and prints no verdict number.
  9. `run_accept` passes a good log printing no epoch or X32 number, and names planted
     defects, a setup block differing beyond the seed lines among them.
"""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from m3 import avgw as A  # noqa: E402

PAIRS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "WLDUSDT", "HYPEUSDT", "ZECUSDT", "1000PEPEUSDT",
         "ADAUSDT", "AVAXUSDT", "LINKUSDT", "XRPUSDT"]
C11 = "spread_bps, imbalance, micro_mid, bid_ask_vol_ratio, depth_near_imb, trade_count, buy_sell_imb, " \
      "trade_vol, has_book, has_trades, has_funding_oi"
C10 = C11.rsplit(", ", 1)[0]
SPE = 14550


def trap(raw, k):
    """raw is a list for epochs 1…n (raw[0] = epoch 1): the trapezoid mean over epochs 1…k."""
    return (0.5 * raw[0] + sum(raw[1:k - 1]) + 0.5 * raw[k - 1]) / (k - 1)


def older_copies(raw):
    """Copies that are only older: each scores exactly the raw scores of the stretch it spans."""
    n = len(raw)
    a1 = [raw[0]] + [0.5 * (raw[k - 2] + raw[k - 1]) for k in range(2, n + 1)]
    ac = [None, a1[1]] + [trap(raw, k) for k in range(3, n + 1)]
    return a1, ac


def make_log(seed, raw, a1, ac, loss_va=None, g=None, g1=None, gc=None, split=None, avg_line=True,
             knob_avg="1", oi_lines=24, const_wld=C10, drop=(), steps_bad=None, finish=True, extra_setup="",
             raw_shift=0.0):
    n = len(raw)
    loss_va = loss_va if loss_va is not None else [1.0440] * n
    g = g if g is not None else [17.0] * n
    g1 = g1 if g1 is not None else g
    gc = gc if gc is not None else g
    split = split or (f"Split global_time | val_frac=0.2 val_offset=0.0 train_frac=0.0 | train={A.X0_TRAIN} val={A.X0_VAL} | "
                      f"train [2022-08-19 21:45 UTC → 2025-12-14 09:35 UTC] | val [{A.X0_VAL_FROM} → {A.X0_VAL_TO}]")
    out = ["=== train start ===",
           "=== resolved knobs: EPOCHS=60 SEQ_LEN=384 HORIZONS=60,240,1440 PRIMARY=240 ===",
           "    knob EARLY_STOP_PATIENCE=20", f"    knob SEED={seed}", "    knob AVG_WEIGHTS=" + knob_avg,
           "    knob PAIR_EMBED_DIM=8", "    knob CANDLE_INTERVAL=5m", "    knob FEATURE_GROUPS=legacy",
           "    knob ARCHIVE_OI=/workspace/train/output/archive/metrics_um_5m_83c85bd7.parquet",
           "    knob ARCHIVE_OI_SHIFT_MIN=5", "    knob OI_JOIN_AT_CLOSE=1",
           f"seed={seed} (init/dropout/shuffle)", "Feature groups: legacy -> 19 columns (ret_1, …)"]
    out += [f"Archive OI: {p} 1 archive rows a -> b, sha8=83c85bd7, shift_min=5" for p in PAIRS[:oi_lines // 2]]
    out += ["Align age: ALIGN_AGE_FIX=0 (legacy ns arithmetic — staleness caps do not fire; pandas 3.1.0)",
            "OI join: OI_JOIN_AT_CLOSE=1 (open interest as of the bar close)", "Col dropout: COL_DROPOUT_P=0 (off)"]
    if avg_line:
        out.append("Avg weights: AVG_WEIGHTS=1 (passive; avg1 = the epoch's step mean, avgc = the running step mean "
                   "from epoch 2; the raw weights train, select, save and stop)")
    out.append(split)
    for p in PAIRS + ["_global"]:
        cols = const_wld if p in ("WLDUSDT", "_global") else C11
        out.append(f"  [norm] train fit[{p}]: {len(cols.split(', '))}/19 features are CONSTANT in the train window. "
                   f"Affected: {cols}")
    if extra_setup:
        out.append(extra_setup)
    out.append("Pair embedding: ON dim=8 n_pairs=12 (+1 OOV bucket)")
    best = int(np.argmax(raw)) + 1
    for k in range(1, n + 1):
        r = raw[k - 1]
        out.append(f"epoch {k:02d}  loss_tr=1.7300 loss_va={loss_va[k - 1]:.4f}  val_acc [60m=0.48 240m=0.47 1440m=0.43]  "
                   f"sel@cov0.05 dir_acc={r + 0.005:.3f} lb={r + raw_shift:.3f} n_dir=33000 score={r:.4f}")
        if ("raw", k) not in drop:
            out.append(f"X32 raw  ep={k:02d} wlb05={r:.5f} acc05={r + 0.005:.5f} n05=33000 g02={g[k - 1]:+.3f} n02=18624")
        if ("avg1", k) not in drop:
            st = SPE if not (steps_bad and steps_bad == ("avg1", k)) else SPE - 1
            out.append(f"X32 avg1 ep={k:02d} steps={st} va=1.0431 wlb05={a1[k - 1]:.5f} acc05={a1[k - 1] + 0.005:.5f} "
                       f"n05=33000 g02={g1[k - 1]:+.3f} n02=18624")
        if k >= 2 and ("avgc", k) not in drop:
            st = (k - 1) * SPE if not (steps_bad and steps_bad == ("avgc", k)) else (k - 1) * SPE + 3
            out.append(f"X32 avgc ep={k:02d} steps={st} va=1.0431 wlb05={ac[k - 1]:.5f} acc05={ac[k - 1] + 0.005:.5f} "
                       f"n05=33000 g02={gc[k - 1]:+.3f} n02=18624")
        if k == best:
            out.append(f"  saved → /models/m2_multi.pt (primary 240m sel_score={r:.4f} dir_acc=0.560 lb={r:.3f} n_dir=33000)")
    out += [f"Archive OI: {p} 1 archive rows a -> b, sha8=83c85bd7, shift_min=5" for p in PAIRS[:oi_lines // 2]]
    if finish:
        out.append("=== finish: DONE Thu Dec 31 2026 ===")
    return "\n".join(out) + "\n"


def planted(seed, gain1=0.0, gainc=0.0, n=24, decay=0.0008, wobble=0.004, plateau=None, **kw):
    """A raw series that wobbles and decays, copies that are older plus a planted gain."""
    rng = np.random.default_rng(100 + seed)
    raw = [round(float(0.5400 - decay * k + wobble * rng.standard_normal()), 5) for k in range(1, n + 1)]
    a1, ac = older_copies(raw)
    a1 = [a1[0]] + [x + gain1 for x in a1[1:]]
    ac = [None, a1[1]] + [x + gainc for x in ac[2:]]
    plateau = plateau if plateau is not None else n
    loss_va = [1.0440 if k <= plateau else 1.0900 for k in range(1, n + 1)]
    return make_log(seed, raw, a1, ac, loss_va=loss_va, **kw), raw, a1, ac


def write(d, seed, text):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"X32_s{seed}.log")
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    return p


def test_lag_matched_by_hand():
    raw = np.array([np.nan, 0.50, 0.52, 0.54, 0.50])
    a1 = np.array([np.nan, 0.49, 0.53, 0.55, 0.51])
    ac = np.array([np.nan, np.nan, 0.53, 0.56, 0.52])
    d = A.lag_matched(raw, a1, ac)
    assert np.isnan(d["avg1"][1]) and np.isnan(d["avgc"][1]) and np.isnan(d["avgc"][2])
    assert np.allclose(d["avg1"][2:], [0.53 - 0.51, 0.55 - 0.53, 0.51 - 0.52])
    assert np.isclose(d["avgc"][3], 0.56 - (0.25 + 0.52 + 0.27) / 2)
    assert np.isclose(d["avgc"][4], 0.52 - (0.25 + 0.52 + 0.54 + 0.25) / 3)
    e = A.eligible(np.array([False, True, True, False, True, True]))
    assert e["avg1"].tolist() == [False, False, True, False, False, True]
    assert e["avgc"].tolist() == [False, False, False, False, True, True]


def test_older_copies_read_zero_and_a_planted_gain_reads_itself():
    with tempfile.TemporaryDirectory() as d:
        # a raw series that only decays: the copies are older, hence higher at the same epoch
        raw = [0.5500 - 0.002 * k for k in range(1, 21)]
        a1, ac = older_copies(raw)
        r = A.read_log(write(d, 1, make_log(1, raw, a1, ac)))
        assert A.run_failures(r) == []
        st = A.run_stat(r)
        assert abs(st["avg1"]["D"]) < 2e-5 and abs(st["avgc"]["D"]) < 2e-5, st      # five-decimal prints
        assert st["avg1"]["same_epoch_plateau"] > 0.0009 and st["avgc"]["same_epoch_plateau"] > 0.008
        assert st["avg1"]["n_eligible"] == 19 and st["avgc"]["n_eligible"] == 18 and st["plateau_len"] == 20
        # the same with a planted gain on each arm
        text, *_ = planted(2, gain1=0.0100, gainc=0.0040)
        st = A.run_stat(A.read_log(write(d, 2, text)))
        assert abs(st["avg1"]["D"] - 0.0100) < 2e-5 and abs(st["avgc"]["D"] - 0.0040) < 2e-5, st
        # a plateau that ends at epoch 12: later epochs are in no statistic
        text, raw, a1, ac = planted(3, gain1=0.0100, plateau=12)
        st = A.run_stat(A.read_log(write(d, 3, text)))
        assert st["plateau_len"] == 12 and st["avg1"]["n_eligible"] == 11 and st["avgc"]["n_eligible"] == 10
        hand = np.mean([a1[k - 1] - 0.5 * (raw[k - 2] + raw[k - 1]) for k in range(2, 13)])
        assert abs(st["avg1"]["D"] - hand) < 2e-5
        assert abs(st["raw"]["plateau_mean_lb"] - np.mean([round(x, 3) for x in raw[:12]])) < 1e-9


def test_verdict_by_hand():
    v = A.verdict([0.0100, 0.0110, 0.0120])
    assert v["word"] == "AVERAGING HELPS" and abs(v["se"] - 0.001 / np.sqrt(3)) < 1e-12 and v["bar"] == 0.008
    assert v["final"] and v["three_more"] is None                    # margin 0.003 over the bar, SE 0.00058
    v = A.verdict([0.0085, 0.0090, 0.0095])
    assert v["word"] == "AVERAGING HELPS" and abs(v["se"] - 0.0005 / np.sqrt(3)) < 1e-12
    assert v["final"]                                                 # margin 0.0010, SE 0.00029
    v = A.verdict([0.0070, 0.0085, 0.0100])
    assert v["word"] == "AVERAGING HELPS" and v["three_more"] == "a" and not v["final"]   # margin 0.0005 < SE 0.00087
    v = A.verdict([0.0200, 0.0200, -0.0010])
    assert v["word"] == "FLAT" and not v["every_positive"]            # a run is negative; SE 0.007 -> bar 0.014
    assert v["three_more"] == "b"                                     # the interval reaches the bar's floor
    v = A.verdict([0.0030, 0.0035, 0.0040])
    assert v["word"] == "FLAT" and v["small"] == "a small gain detected, under the bar" and v["final"]
    v = A.verdict([-0.0030, -0.0035, -0.0040])
    assert v["word"] == "FLAT" and v["small"] == "a small cost detected, under the bar"
    v = A.verdict([0.0010, -0.0010, 0.0003])
    assert v["word"] == "FLAT" and v["small"] is None and v["final"]
    v = A.verdict([-0.0100, -0.0110, -0.0120])
    assert v["word"] == "AVERAGING HURTS" and v["final"]
    v = A.verdict([0.0070, 0.0085, 0.0100, 0.0020, 0.0030, 0.0040])
    assert v["n"] == 6 and v["final"] and v["three_more"] is None and v["word"] == "FLAT"
    assert v["bar"] == max(0.008, 2 * v["se"])
    for bad in ([0.01, 0.01], [0.01] * 4):
        try:
            A.verdict(bad)
            raise AssertionError
        except ValueError:
            pass


def test_not_read_and_the_veto():
    stats = {f"s{i}": {"avg1": {"n_eligible": 11, "D": 0.011, "G": -6.0}, "avgc": {"n_eligible": 4 if i == 2 else 10, "D": 0.011, "G": 0.0}}
             for i in (1, 2, 3)}
    assert A.arm_read(stats, "avgc")["word"].startswith("NOT READ") and A.arm_read(stats, "avgc")["short"] == ["s2"]
    v = A.arm_read(stats, "avg1")
    assert v["word"] == "HELPS-BUT-NOT-EARNING" and v["veto"] and abs(v["g02_diff_bps"] + 6.0) < 1e-12
    for s in stats.values():
        s["avg1"]["G"] = -4.9
    assert A.arm_read(stats, "avg1")["word"] == "AVERAGING HELPS"


def test_validity_names_each_defect():
    with tempfile.TemporaryDirectory() as d:
        def fam(**kw):
            runs = {}
            for i in (1, 2, 3):
                text, *_ = planted(i, **(kw if i == 2 else {}))
                runs[f"s{i}"] = A.read_log(write(d, i, text))
            return runs
        assert A.validity(fam()) == []
        cases = [
            (dict(drop={("avgc", 5)}), "`X32 avgc` lines"),
            (dict(drop={("raw", 3)}), "`X32 raw` lines"),
            (dict(raw_shift=0.004), "is not the epoch line's"),
            (dict(steps_bad=("avg1", 4)), "avg1's step count"),
            (dict(steps_bad=("avgc", 6)), "avgc's step count"),
            (dict(avg_line=False), "no `Avg weights: AVG_WEIGHTS=1` line"),
            (dict(split="Split global_time | val_frac=0.2 val_offset=0.0 train_frac=0.0 | train=3724730 val=931176 | "
                        "train [a → b] | val [2025-12-14 09:40 UTC → 2026-09-09 20:05 UTC]"), "X0's are"),
        ]
        for kw, want in cases:
            bad = A.validity(fam(**kw))
            assert any(want in x and x.startswith("s2:") for x in bad), (kw, bad)
        # avgc at epoch 2 is not avg1
        text, raw, a1, ac = planted(2)
        ac[1] = ac[1] + 0.001
        runs = fam()
        runs["s2"] = A.read_log(write(d, 2, make_log(2, raw, a1, ac)))
        assert any("at epoch 2" in x for x in A.validity(runs))
        # the same log twice; a seed that is not its key; four seeds
        runs = fam()
        runs["s3"] = dict(runs["s2"])
        assert any("same log" in x for x in A.validity(runs)) and any("`knob SEED` is 2" in x for x in A.validity(runs))
        runs = fam()
        runs["s4"] = runs["s1"]
        assert A.validity(runs)[0].startswith("the seeds must be")


def test_read_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        logs, out = os.path.join(d, "logs"), os.path.join(d, "out")
        gains = {1: 0.0100, 2: 0.0110, 3: 0.0120, 4: 0.0010, 5: 0.0000, 6: -0.0010}
        for i in range(1, 7):
            text, *_ = planted(i, gain1=gains[i], gainc=0.0)
            write(logs, i, text)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = A.run_read({f"s{i}": f"id{i}" for i in (1, 2, 3)}, logs, out)
        txt = buf.getvalue()
        assert rc == 0 and "**Validity: PASS.**" in txt
        assert "## avg1 — the epoch's own step mean: AVERAGING HELPS" in txt and "D̄ = +0.0110" in txt
        assert "## avgc — the running step mean from epoch 2: FLAT" in txt and "No further seed is owed" in txt
        assert os.path.exists(os.path.join(out, "read.md")) and not os.path.exists(os.path.join(out, "read6.md"))
        before = open(os.path.join(out, "read.md"), encoding="utf-8").read()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = A.run_read({f"s{i}": f"id{i}" for i in range(1, 7)}, logs, out)
        txt6 = buf.getvalue()
        assert rc == 0 and "the six-seed read" in txt6
        assert "AVERAGING HELPS — FINAL ON THREE SEEDS; the six-seed row below is described only" in txt6
        assert os.path.exists(os.path.join(out, "read6.md"))
        assert open(os.path.join(out, "read.md"), encoding="utf-8").read() == before
        # a void: no verdict number
        text, *_ = planted(2, gain1=0.0110, drop={("avg1", 7)})
        write(logs, 2, text)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = A.run_read({f"s{i}": f"id{i}" for i in (1, 2, 3)}, logs, os.path.join(d, "out2"))
        assert rc == 2 and "VOID" in buf.getvalue() and "D̄" not in buf.getvalue() and "AVERAGING" not in buf.getvalue()
        assert not os.path.exists(os.path.join(d, "out2", "read.md"))


def test_accept():
    with tempfile.TemporaryDirectory() as d:
        t1, raw, a1, ac = planted(1, gain1=0.0123)
        t2, *_ = planted(2, gain1=0.0123)
        p1, p2 = write(d, 1, t1), write(d, 2, t2)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = A.run_accept(p2, p1, p1)
        txt = buf.getvalue()
        assert rc == 0 and "log-side acceptance lines hold" in txt and "2 of them seed lines" in txt, txt
        assert "line counts: 24 epoch lines, `X32 raw` 24, `X32 avg1` 24, `X32 avgc` 23" in txt
        # no epoch, X32 or eval number: no printed bound, gross or loss from the planted series
        for needle in ("wlb05", "lb=", "loss_va", "g02", "dir_acc=", "sel_score") + tuple(f"{x:.5f}" for x in raw[:5]):
            assert needle not in txt, needle
        defects = [
            (dict(knob_avg="0"), "knob AVG_WEIGHTS='0'"),
            (dict(avg_line=False), "Avg weights: AVG_WEIGHTS=1"),
            (dict(oi_lines=22), "24 `Archive OI"),
            (dict(const_wld=C11), "CONSTANT lists: 13"),
            (dict(drop={("avgc", 9)}), "line counts"),
            (dict(finish=False), "=== finish: DONE"),
            (dict(extra_setup="    knob SPLIT_EMBARGO=1"), "knob SPLIT_EMBARGO=1 is set"),
            (dict(extra_setup="Embargo: SPLIT_EMBARGO=1 dropped 3462 train samples"), "no `Embargo:` line"),
            (dict(split="Split global_time | val_frac=0.2 val_offset=0.0 train_frac=0.0 | train=12281980 val=3070496 | "
                        "train [a → b] | val [2026-02-06 23:43 UTC → 2026-10-31 12:37 UTC]"), "X0's are"),
        ]
        for kw, want in defects:
            t, *_ = planted(3, **kw)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = A.run_accept(write(d, 3, t), None, None)
            assert rc == 2 and want in buf.getvalue(), (kw, buf.getvalue()[-600:])
        # the setup block differing from the previous seed's beyond the seed lines
        t, *_ = planted(3, extra_setup="Align extra: something new")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = A.run_accept(write(d, 3, t), p2, None)
        assert rc == 2 and "setup block" in buf.getvalue()


def main():
    tests = [test_lag_matched_by_hand, test_older_copies_read_zero_and_a_planted_gain_reads_itself,
             test_verdict_by_hand, test_not_read_and_the_veto, test_validity_names_each_defect,
             test_read_end_to_end, test_accept]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"\nALL PASS ({len(tests)})")


if __name__ == "__main__":
    main()
