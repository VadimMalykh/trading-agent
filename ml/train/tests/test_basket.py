"""X28 (NEXT_TRAINING_PLAN §2) — the control's basket call and the registered statistic, on
planted rows, against a hand computation.

Run: `./scripts/m3.sh tests/test_basket.py` (ml_analysis).

What it asserts:
  1. The basket call at a bar is the mean of the members' p_up (side long iff above 0.5,
     confidence the distance from 0.5) and the basket return the mean of their fwd_ret.
  2. The label applies the unchanged ±0.6 % band to the basket return.
  3. A bar with fewer than nine members is dropped, and its pair rows with it.
  4. The statistic takes the top-coverage bars by confidence, tie-inclusive, and scores
     only the bars whose label is not flat.
  5. The secondary is the pooled mean of side × each member's own fwd_ret, in bps.
  6. The read's log parser takes the per-epoch `sel@cov0.05 dir_acc`, the plateau is the
     epochs with loss_va within 0.02 of the run's minimum, the selected epoch is the last
     one saved; a log at another coverage is refused.
  7. The verdict is the registered rule by hand: the bar max(0.015, 2 × SE), MOVED needs
     every seed above the control's mean, WORSE at −bar, FLAT otherwise.
  8. The validity checks pass on a dump built as registered and name each planted defect:
     a missing bar, a wrong basket return, a statistic that is not the log's.
  9. X28-6: the same rule on six plateau means and the word it maps to (MOVED STANDS ON SIX /
     MOVED ON THREE, NOT ON SIX); the run list must be s1…s3 = X28's own runs plus s4…s6.
 10. `run_read` end to end on planted dumps and logs: three seeds write read.*, six write
     read6.* and never rewrite read.*; a log that is not its dump's is a void, rc 2.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from m3 import basket as B  # noqa: E402

PAIRS = [f"P{i}USDT" for i in range(12)]


def _rows(bars):
    """bars: list of (ts, {pair: (p_up, fwd_ret)})."""
    out = []
    for ts, members in bars:
        for p, (pu, fr) in members.items():
            out.append({"ts": ts, "pair": p, "p_up": pu, "fwd_ret": fr})
    return pd.DataFrame(out)


def test_call_label_members():
    full = {p: (0.60, 0.010) for p in PAIRS}                      # mean p_up 0.60, ret +1.0 % → up
    mixed = {p: (0.30 if i < 6 else 0.50, -0.02 if i < 6 else 0.0) for i, p in enumerate(PAIRS)}  # 0.40, −1.0 % → down
    edge = {p: (0.55, 0.0059) for p in PAIRS}                     # just inside the band → flat
    thin = {p: (0.90, 0.05) for p in PAIRS[:8]}                   # eight members → dropped
    nine = {p: (0.45, 0.02) for p in PAIRS[:9]}                   # nine members → kept, short, label up
    b, pr = B.basket_frame(_rows([(1, full), (2, mixed), (3, edge), (4, thin), (5, nine)]))
    assert b["ts"].tolist() == [1, 2, 3, 5], b["ts"].tolist()
    assert b["n"].tolist() == [12, 12, 12, 9]
    assert np.allclose(b["p_up"], [0.60, 0.40, 0.55, 0.45])
    assert b["side"].tolist() == [1, -1, 1, -1]
    assert np.allclose(b["conf"], [0.10, 0.10, 0.05, 0.05])
    assert np.allclose(b["fwd_ret"], [0.010, -0.010, 0.0059, 0.02])
    assert b["y"].tolist() == [1, -1, 0, 1]
    assert set(pr["ts"]) == {1, 2, 3, 5} and len(pr) == 12 * 3 + 9


def test_statistic_and_secondary():
    # 20 bars, twelve members each; confidence descending with ts. Top 25 % = 5 bars; a tie at
    # the cut brings a sixth in.
    confs = [0.30, 0.25, 0.20, 0.15, 0.10, 0.10] + [0.01] * 14
    sides = [1, 1, -1, 1, -1, -1] + [1] * 14                      # the two tied bars share a side so the tie is exact
    rets = [0.02, -0.02, -0.02, 0.001, 0.02, 0.02] + [0.0] * 14   # right, wrong, right, flat, wrong, wrong
    bars = []
    for i, (c, s, r) in enumerate(zip(confs, sides, rets)):
        bars.append((i, {p: (0.5 + s * c, r) for p in PAIRS}))
    b, pr = B.basket_frame(_rows(bars))
    v = B.stat_at(b, 0.25)
    assert v["n_gated"] == 6 and v["n_dir"] == 5, v
    assert abs(v["dir_acc"] - 2 / 5) < 1e-12, v
    # secondary at 10 % = 2 bars: side +1 on +2 %, side +1 on −2 % → mean 0; at 15 % = 3 bars: (2 − 2 + 2) / 3 %
    s2 = B.traded_gross_bps(b, pr, 0.10)
    assert s2["n_bars"] == 2 and s2["n_pair_trades"] == 24 and abs(s2["gross_bps"]) < 1e-6, s2
    s3 = B.traded_gross_bps(b, pr, 0.15)
    assert s3["n_bars"] == 3 and abs(s3["gross_bps"] - 200 / 3) < 1e-4, s3


def test_secondary_uses_each_members_own_return():
    # one gated bar, long; members' own returns differ — the secondary is their mean, per pair
    members = {p: (0.9, 0.01 * (i + 1)) for i, p in enumerate(PAIRS)}
    quiet = [(t, {p: (0.5, 0.0) for p in PAIRS}) for t in range(1, 10)]
    b, pr = B.basket_frame(_rows([(0, members)] + quiet))
    s = B.traded_gross_bps(b, pr, 0.10)
    assert s["n_pair_trades"] == 12 and abs(s["gross_bps"] - np.mean([100 * (i + 1) for i in range(12)])) < 1e-3, s


LOG = """\
2026-12-11 knob BASKET=1
epoch 01  loss_tr=1.7000 loss_va=1.0500  val_acc [60m=0.488 240m=0.472 1440m=0.437]  sel@cov0.05 dir_acc=0.500 lb=0.480 n_dir=2600 score=0.4800 3cls_pred[d=0.29 f=0.60 u=0.11] dir_pred_up=0.28
  saved → /models/m2_multi.pt (primary 240m sel_score=0.4800 dir_acc=0.500 lb=0.480 n_dir=2600)
epoch 02  loss_tr=1.6000 loss_va=1.0300  val_acc [60m=0.488 240m=0.472 1440m=0.437]  sel@cov0.05 dir_acc=0.560 lb=0.540 n_dir=2610 score=0.5400
  saved → /models/m2_multi.pt (primary 240m sel_score=0.5400 dir_acc=0.560 lb=0.540 n_dir=2610)
prefix | epoch 03  loss_tr=1.5000 loss_va=1.0400  val_acc [60m=0.488 240m=0.472 1440m=0.437]  sel@cov0.05 dir_acc=0.540 lb=0.520 n_dir=2620 score=0.5200
epoch 04  loss_tr=1.4000 loss_va=1.0900  val_acc [60m=0.488 240m=0.472 1440m=0.437]  sel@cov0.05 dir_acc=0.520 lb=0.500 n_dir=2630 score=0.5000
Early stop at epoch 4 (no sel-score improve for 20 epochs)

epoch LB series @cov0.05: n=4 mean=0.5100 sd=0.0258 max=0.5400 selected=epoch 2 (lb=0.5400)
"""


def test_log_parser_and_plateau():
    e = B.parse_epochs(LOG)
    assert e["epoch"].tolist() == [1, 2, 3, 4] and e["saved"].tolist() == [True, True, False, False]
    n = B.log_numbers(e)
    # loss_va minimum 1.03; within 0.02 → epochs 1 (1.05), 2, 3 (1.04); epoch 4 (1.09) is out
    assert n["plateau_epochs"] == [1, 2, 3] and n["plateau_len"] == 3
    assert abs(n["plateau_mean"] - (0.500 + 0.560 + 0.540) / 3) < 1e-12
    assert abs(n["all_epoch_mean"] - 0.530) < 1e-12
    assert n["selected_epoch"] == 2 and n["selected_dir_acc"] == 0.560 and n["selected_n_dir"] == 2610
    try:
        B.parse_epochs(LOG.replace("sel@cov0.05", "sel@cov0.02"))
    except SystemExit:
        pass
    else:
        raise AssertionError("a log at another coverage must be refused")


def test_verdict_rule_by_hand():
    control = [0.54, 0.55, 0.53, 0.54, 0.55, 0.53]               # mean 0.54, sd 0.008944
    # tight seeds: SE small → the floor 0.015 is the bar
    v = B.verdict([0.556, 0.557, 0.558], control)
    se = np.sqrt(0.001 ** 2 / 3 + np.std(control, ddof=1) ** 2 / 6)
    assert abs(v["se"] - se) < 1e-12 and v["bar"] == 0.015 and v["verdict"] == "MOVED", v
    assert B.verdict([0.554, 0.555, 0.5549], control)["verdict"] == "FLAT"          # +0.0146 < 0.015
    assert B.verdict([0.524, 0.525, 0.526], control)["verdict"] == "WORSE"          # −0.015
    # wide seeds: 2 × SE above the floor becomes the bar
    wide = [0.52, 0.56, 0.60]                                     # mean 0.56, sd 0.04
    v = B.verdict(wide, control)
    se = np.sqrt(0.04 ** 2 / 3 + np.std(control, ddof=1) ** 2 / 6)
    assert abs(v["bar"] - 2 * se) < 1e-12 and v["bar"] > 0.015 and v["verdict"] == "FLAT", v
    # one seed under the control's mean → never MOVED. (With three seeds the bar already
    # implies it: one seed at the control's mean and two at +d give SE >= d / 3, so
    # 2 × SE >= the difference 2d / 3 — the clause is carried, and printed, all the same.)
    v = B.verdict([0.539, 0.570, 0.571], control)
    assert not v["every_seed_above_control_mean"] and v["verdict"] == "FLAT", v


def test_six_seed_rule_by_hand():
    """X28-6: the registered rule unchanged on six plateau means, and the word it maps to."""
    control = [0.54, 0.55, 0.53, 0.54, 0.55, 0.53]               # mean 0.54, sd 0.008944
    six = [0.556, 0.557, 0.558, 0.556, 0.557, 0.558]             # mean 0.557, +0.017 over the floor
    v = B.verdict(six, control)
    se = np.sqrt(np.std(six, ddof=1) ** 2 / 6 + np.std(control, ddof=1) ** 2 / 6)
    assert abs(v["se"] - se) < 1e-12 and v["bar"] == 0.015 and v["verdict"] == "MOVED", v
    assert B.six_word(v["verdict"]) == "MOVED STANDS ON SIX"
    # three seeds that read MOVED, three more at the control's level: the six-seed mean is under the bar
    v = B.verdict([0.556, 0.557, 0.558, 0.541, 0.542, 0.543], control)
    assert v["verdict"] == "FLAT" and B.six_word(v["verdict"]) == "MOVED ON THREE, NOT ON SIX (FLAT on six)", v
    # the mean clears the bar but one of the six sits under the control's mean: not MOVED
    v = B.verdict([0.580, 0.580, 0.580, 0.580, 0.580, 0.539], control)
    assert v["diff"] >= v["bar"] and not v["every_seed_above_control_mean"] and v["verdict"] == "FLAT", v
    assert B.six_word("WORSE") == "MOVED ON THREE, NOT ON SIX (WORSE on six)"
    assert B.six_word("MOVED-BUT-NOT-EARNING") == "MOVED-BUT-NOT-EARNING ON SIX"
    # the run list: s1…s3 must be X28's own; any other count or naming is refused before a dump is read
    for bad in ({**B.X28_RUNS, "s4": "a", "s5": "b"}, {"s1": "x", "s2": "y", "s3": "z", "s4": "a", "s5": "b", "s6": "c"},
                {**B.X28_RUNS, "s5": "a", "s6": "b", "s7": "c"}):
        try:
            B.run_read(bad, log_dir="/nonexistent", control_runs={})
        except SystemExit:
            pass
        else:
            raise AssertionError(f"refused run list accepted: {sorted(bad)}")


def _x28_dump(ctrl, flip=0):
    """An X28 dump on the control's bars: its own call, the control's basket return."""
    n = len(ctrl)
    rng = np.random.default_rng(7)
    p_up = np.clip(0.5 + rng.normal(0, 0.1, n), 0.01, 0.99)
    side = np.where(p_up >= 0.5, 1, -1)
    return pd.DataFrame({"ts": ctrl["ts"].to_numpy(), "pair": "BASKET", "horizon": 240, "side": side,
                         "conf": np.maximum(p_up, 1 - p_up).astype(np.float32), "p_up": p_up.astype(np.float32),
                         "fwd_ret": ctrl["fwd_ret"].to_numpy().astype(np.float32),
                         "y3": (ctrl["y"].to_numpy() + 1).astype(np.int8)})


def test_validity_names_each_defect():
    rng = np.random.default_rng(3)
    bars = [(int(t), {p: (0.5 + rng.normal(0, 0.05), float(rng.normal(0, 0.01))) for p in PAIRS}) for t in range(400)]
    ctrl, _ = B.basket_frame(_rows(bars))
    d = _x28_dump(ctrl)
    b = B.x28_frame(d)
    stat = B.stat_at(b, 0.05)["dir_acc"]
    log = {"selected_dir_acc": round(stat, 3), "selected_epoch": 2}
    assert B.validity(b, ctrl, log) == []
    assert any("(1) bars differ" in f for f in B.validity(B.x28_frame(d.iloc[1:]), ctrl, log))
    wrong = d.copy()
    wrong.loc[5, "fwd_ret"] += 1e-4
    assert any("(1) fwd_ret differs" in f for f in B.validity(B.x28_frame(wrong), ctrl, log))
    assert any(f.startswith("(2)") for f in B.validity(b, ctrl, {"selected_dir_acc": round(stat, 3) + 0.002, "selected_epoch": 2}))
    two = pd.concat([d, d.assign(pair="BTCUSDT")])
    try:
        B.x28_frame(two)
    except SystemExit:
        pass
    else:
        raise AssertionError("a dump with per-pair rows is not an X28 dump")


class _FakeDump:
    def __init__(self, frame):
        self.frame = frame

    def at(self, horizon):
        assert horizon == B.HORIZON
        return self.frame


def test_read_end_to_end_three_and_six():
    """`run_read` on planted dumps and planted logs: three seeds write read.*, six write
    read6.* and leave read.* byte-identical; a log that is not the dump's is a void (rc 2)."""
    import io
    import re
    import tempfile
    rng = np.random.default_rng(11)
    hour = 3_600_000_000_000
    bars = []
    for t in range(600):                        # a common market move, so the basket label is not all flat
        m = float(rng.normal(0, 0.012))
        bars.append((int(t) * hour, {p: (0.5 + rng.normal(0, 0.05), m + float(rng.normal(0, 0.004))) for p in PAIRS}))
    ctrl_rows = _rows(bars)
    ctrl, _ = B.basket_frame(ctrl_rows)
    runs6 = {**B.X28_RUNS, "s4": "RUN4", "s5": "RUN5", "s6": "RUN6"}
    store = {"C1": ctrl_rows, "C2": ctrl_rows.assign(p_up=1.0 - ctrl_rows["p_up"])}
    with tempfile.TemporaryDirectory() as tmp:
        logs = os.path.join(tmp, "logs")
        os.makedirs(logs)
        for k, (seed, run_id) in enumerate(runs6.items()):
            d = _x28_dump(ctrl)
            r = np.random.default_rng(100 + k)      # a call that leans with the basket return, its own noise per seed
            pu = np.clip(0.5 + 1.5 * ctrl["fwd_ret"].to_numpy() + r.normal(0, 0.1, len(d)), 0.01, 0.99)
            d["p_up"] = pu.astype(np.float32)
            d["side"] = np.where(pu >= 0.5, 1, -1)
            d["conf"] = np.maximum(pu, 1 - pu).astype(np.float32)
            store[run_id] = d
            stat = B.stat_at(B.x28_frame(d), 0.05)
            with open(os.path.join(logs, f"X28_{seed}.log"), "w") as fh:
                fh.write(f"run={run_id}\nepoch 01  loss_tr=1.7000 loss_va=1.0500  val_acc [240m=0.472]  "
                         f"sel@cov0.05 dir_acc={stat['dir_acc']:.3f} lb=0.480 n_dir={stat['n_dir']} score=0.4800\n"
                         "  saved → /models/m2_multi.pt\n")
        old_load, old_out = B.dumps.load, B.OUT_DIR
        B.dumps.load = lambda run_id, seed=None, pairs=None: _FakeDump(store[run_id])
        B.OUT_DIR = os.path.join(tmp, "out")
        old_stdout, sys.stdout = sys.stdout, io.StringIO()      # the reads print their tables
        try:
            control = {"s1": "C1", "s2": "C2"}
            assert B.run_read(dict(B.X28_RUNS), log_dir=logs, control_runs=control) == 0
            three = open(os.path.join(B.OUT_DIR, "read.md"), "rb").read()
            assert b"X28 READ" in three and b"n=3" in three and b"VERDICT: " in three
            assert B.run_read(runs6, log_dir=logs, control_runs=control) == 0
            six = open(os.path.join(B.OUT_DIR, "read6.md")).read()
            assert "X28-6 READ (six seeds)" in six and "n=6" in six and len(re.findall(r"(?m)^s[1-6] ", six)) == 6, six
            means = [float(x) for x in re.findall(r"plateau mean ([0-9.]+)", six)]
            assert len(set(means)) > 1 and all(0.5 < x <= 1.0 for x in means), means   # six different seeds, a real statistic
            assert any(w in six for w in ("VERDICT: MOVED STANDS ON SIX", "VERDICT: MOVED ON THREE, NOT ON SIX",
                                          "VERDICT: MOVED-BUT-NOT-EARNING ON SIX")), six
            assert open(os.path.join(B.OUT_DIR, "read.md"), "rb").read() == three
            # a log whose selected epoch is not the dump's statistic → void, no verdict line
            with open(os.path.join(logs, "X28_s5.log")) as fh:
                txt = fh.read()
            with open(os.path.join(logs, "X28_s5.log"), "w") as fh:
                fh.write(re.sub(r"dir_acc=[0-9.]+", "dir_acc=0.999", txt))
            assert B.run_read(runs6, log_dir=logs, control_runs=control) == 2
            void = open(os.path.join(B.OUT_DIR, "read6_void.md")).read()
            assert "VOID" in void and "VERDICT" not in void and "s5 RUN5" in void, void
        finally:
            B.dumps.load, B.OUT_DIR, sys.stdout = old_load, old_out, old_stdout


if __name__ == "__main__":
    fns = (test_call_label_members, test_statistic_and_secondary, test_secondary_uses_each_members_own_return,
           test_log_parser_and_plateau, test_verdict_rule_by_hand, test_six_seed_rule_by_hand,
           test_validity_names_each_defect, test_read_end_to_end_three_and_six)
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(fns)} passed")
