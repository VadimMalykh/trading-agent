"""X32 (NEXT_TRAINING_PLAN §2) — `AVG_WEIGHTS=1`: the step-mean accumulator on planted tensors,
then train_m2 on CPU with the knob off and on, without a database. Written after the
registration's commit; no real bar is read.

Run inside the trainer image (nothing on the host):
    docker compose --profile ml run --rm --no-deps ml_trainer python tests/test_avg_weights.py

What it asserts — what a GPU run's acceptance and the read depend on:
  1. `StepMean` is the arithmetic mean of the parameters it was shown, in float64; `reset`
     starts again; it never writes to the model it averages; `copy_to` writes the mean into a
     second model and refuses when nothing was folded in.
  2. A path that oscillates around a known centre averages to the centre, and the copy scores
     what the centre scores (the single end points do not).
  3. THE KNOB IS PASSIVE: the same seed with the knob off and on prints the same `epoch NN`
     and `saved →` lines and saves the same weights.
  4. With the knob on: one `X32 raw` and one `X32 avg1` line an epoch, one `X32 avgc` line
     from epoch 2; `X32 raw` is the epoch line's own bound and count; `avg1`'s step count is
     the number of training batches on every epoch and `avgc`'s is (k − 1) times it; at
     epoch 2 the `avgc` line equals the `avg1` line; the `Avg weights:` line and the meta.
  5. The weights the two scoring models hold at each epoch's validation pass are the hand
     means of the raw weights captured at every optimiser step: that epoch's steps (avg1),
     every step from epoch 2 on (avgc). They are scored by the same function as the raw
     weights, whose line (4) is the epoch line's own.
  6. The refusals: with COL_DROPOUT_P; a value other than 0 / 1.
"""
import contextlib
import io
import os
import re
import sys
import tempfile

TMP = tempfile.mkdtemp(prefix="x32_e2e_")
os.environ.update({
    "FEATURE_GROUPS": "legacy", "CANDLE_INTERVAL": "5m",
    "MODEL_DIR": os.path.join(TMP, "models"), "OUTPUT_DIR": os.path.join(TMP, "output"),
    "PAIR_EMBED_DIM": "8", "HIDDEN_SIZE": "16", "NUM_WORKERS": "0", "BATCH_SIZE": "64",
    "MIN_GATED_FOR_CKPT": "1", "SEED": "1",
})
for k in ("VAL_OFFSET", "TRAIN_FRACTION", "SPLIT_EMBARGO", "LABEL_MODE", "ARCHIVE_OI", "BYBIT_OI",
          "BASKET", "SPLIT_AT", "TRAIN_END_AT", "TRAIN_MATCH_AT", "COL_DROPOUT_P", "AVG_WEIGHTS"):
    os.environ.pop(k, None)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import config  # noqa: E402
from data import dataset as D  # noqa: E402
from data.features import FEATURE_COLS  # noqa: E402
from models.multi_horizon import StepMean  # noqa: E402

PAIRS = [f"P{i:02d}USDT" for i in range(4)]
G, SEQ, EPOCHS = 900, 8, 4
GRID = pd.date_range(pd.Timestamp("2025-12-01 00:00", tz="UTC"), periods=G, freq="5min")
ARGV = ["train_m2.py", "--pairs", ",".join(PAIRS), "--epochs", str(EPOCHS), "--seq-len", str(SEQ),
        "--horizons", "5,10", "--primary", "10", "--device", "cpu", "--patience", "50"]


def _frames():
    rng = np.random.default_rng(2032)
    market = rng.normal(0, 0.003, G)
    out = {}
    for i, p in enumerate(PAIRS):
        close = 50.0 * (1 + i) * np.exp(np.cumsum(market + rng.normal(0, 0.002, G)))
        df = pd.DataFrame({c: rng.normal(0.1 * i, 1.0, G) for c in FEATURE_COLS}, index=GRID)
        df[FEATURE_COLS[0]] = np.concatenate([[0.0], market[:-1]]) * 100 + rng.normal(0, 0.5, G)
        df["close"] = close
        out[p] = df
    return out


FRAMES = _frames()
D.build_feature_frame = lambda pair, candle_interval, max_rows=None, feature_cols=None: \
    FRAMES[pair][list(feature_cols) + ["close"]].copy()


# --- 1, 2: the accumulator on planted tensors ------------------------------------------------

def test_step_mean_is_the_hand_mean():
    torch.manual_seed(0)
    m = nn.Linear(5, 3)
    acc = StepMean(m)
    assert acc.n == 0 and all(v.dtype == torch.float64 for v in acc.mean.values())
    seen = {k: [] for k, _ in m.named_parameters()}
    for step in range(7):
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p))
        before = {k: p.detach().clone() for k, p in m.named_parameters()}
        acc.update(m)
        for k, p in m.named_parameters():
            assert torch.equal(p, before[k])          # the averaged model is never written to
            seen[k].append(p.detach().to(torch.float64).clone())
    assert acc.n == 7
    for k in seen:
        assert torch.allclose(acc.mean[k], torch.stack(seen[k]).mean(dim=0), atol=1e-12)
    # reset: the next mean knows nothing of the first
    acc.reset()
    assert acc.n == 0 and all(float(v.abs().sum()) == 0.0 for v in acc.mean.values())
    acc.update(m)
    for k, p in m.named_parameters():
        assert torch.allclose(acc.mean[k], p.detach().to(torch.float64), atol=0)


def test_copy_to_and_its_refusals():
    torch.manual_seed(1)
    m, target, other = nn.Linear(4, 2), nn.Linear(4, 2), nn.Linear(3, 2)
    acc = StepMean(m)
    try:
        acc.copy_to(target)
        raise AssertionError("copy_to with nothing folded in must refuse")
    except ValueError:
        pass
    ws = []
    for _ in range(4):
        with torch.no_grad():
            m.weight.add_(torch.randn_like(m.weight))
        ws.append(m.weight.detach().clone())
        acc.update(m)
    acc.copy_to(target)
    assert target.weight.dtype == torch.float32
    assert torch.allclose(target.weight, torch.stack(ws).mean(dim=0), atol=1e-6)
    assert not torch.equal(target.weight, m.weight)
    try:
        StepMean(nn.Sequential(nn.Linear(4, 2))).copy_to(other)
        raise AssertionError
    except ValueError:
        pass


def test_float64_keeps_small_increments():
    # 200,000 steps of a float32 weight that alternates between two values near 1.0: the
    # running mean is the mean of those two stored values to 1e-12 — increments of ~1e-8 a
    # step, below float32's resolution at 1.0, are not lost.
    m = nn.Linear(1, 1, bias=False)
    acc = StepMean(m)
    n = 200_000
    hi, lo = float(np.float32(1.001)), float(np.float32(0.999))
    with torch.no_grad():
        for i in range(n):
            m.weight.fill_(1.001 if i % 2 == 0 else 0.999)
            acc.update(m)
    assert abs(float(acc.mean["weight"]) - (hi + lo) / 2) < 1e-12, float(acc.mean["weight"])


def test_oscillating_path_scores_the_centre():
    # y = w·x with the true w = 2; the path alternates between 2 + a and 2 − a. Either end
    # point has squared error a²·E[x²]; the mean of the path has none.
    torch.manual_seed(2)
    x = torch.randn(256, 1)
    y = 2.0 * x
    m, copy_m = nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
    acc = StepMean(m)
    ends = []
    with torch.no_grad():
        for i in range(10):
            m.weight.fill_(2.0 + (0.5 if i % 2 == 0 else -0.5))
            ends.append(float(((m(x) - y) ** 2).mean()))
            acc.update(m)
        acc.copy_to(copy_m)
        centre = float(((copy_m(x) - y) ** 2).mean())
    assert min(ends) > 0.1 and centre < 1e-10, (ends, centre)


# --- 3–6: train_m2 on CPU --------------------------------------------------------------------

def _run(mod, argv):
    buf, old = io.StringIO(), sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    return buf.getvalue()


_X32 = re.compile(r"^X32 (raw|avg1|avgc)\s+ep=(\d+)(?: steps=(\d+) va=([0-9.]+))? wlb05=([0-9.]+) acc05=([0-9.]+) "
                  r"n05=(\d+) g02=([+-][0-9.]+) n02=(\d+)$")
_EPOCH = re.compile(r"^epoch (\d+)\s+loss_tr=([0-9.]+) loss_va=([0-9.]+)\s.*?"
                    r"sel@cov0\.05 dir_acc=([0-9.]+) lb=([0-9.]+) n_dir=(\d+)")


def _train(knob: int, capture=None):
    import train_m2
    train_m2.table_counts = lambda: {}
    train_m2.AVG_WEIGHTS = knob
    old_update, old_copy = StepMean.update, StepMean.copy_to
    if capture is not None:
        def spy(self, model):
            capture.append(("step", id(self), {k: p.detach().clone() for k, p in model.named_parameters()}))
            return old_update(self, model)

        def spy_copy(self, model):
            out = old_copy(self, model)
            capture.append(("copy", id(self), {k: p.detach().clone() for k, p in model.named_parameters()}))
            return out
        StepMean.update, StepMean.copy_to = spy, spy_copy
    try:
        log = _run(train_m2, ARGV)
    finally:
        StepMean.update, StepMean.copy_to = old_update, old_copy
    ckpt = torch.load(os.path.join(os.environ["MODEL_DIR"], "m2_multi.pt"), map_location="cpu", weights_only=False)
    return log, ckpt


def test_knob_is_passive_and_lines_are_right():
    assert config.AVG_WEIGHTS == 0                     # off by default
    log0, ck0 = _train(0)
    steps = []
    log1, ck1 = _train(1, capture=steps)

    def raw_lines(log):
        return [x for x in log.splitlines() if x.startswith("epoch ") or "saved → " in x
                or x.startswith("Early stop") or x.startswith("epoch LB series") or x.startswith("  selected - mean")]

    assert "Avg weights: AVG_WEIGHTS=0 (off)" in log0 and "X32 " not in log0
    assert "Avg weights: AVG_WEIGHTS=1 (passive; avg1 = the epoch's step mean, avgc = the running step mean " \
           "from epoch 2; the raw weights train, select, save and stop)" in log1
    # 3 — passive: the raw run's lines and the saved weights are the knob-off run's
    assert raw_lines(log0) == raw_lines(log1), "the knob changed the raw run's printed lines"
    assert len([x for x in raw_lines(log1) if x.startswith("epoch ") and "loss_tr=" in x]) == EPOCHS
    assert ck0["model_state"].keys() == ck1["model_state"].keys()
    for k in ck0["model_state"]:
        assert torch.equal(ck0["model_state"][k], ck1["model_state"][k]), f"saved weights differ on {k}"
    assert ck0["meta"]["avg_weights"] is False and ck1["meta"]["avg_weights"] is True
    for k in ("train_start", "train_end", "val_start", "val_end", "sel_score", "best_ckpt_score"):
        assert ck0["meta"][k] == ck1["meta"][k], k
    print("ok  passive: the same epoch / saved lines and the same saved weights with the knob off and on")

    # 4 — the X32 lines
    ep = {int(m.group(1)): m for m in (_EPOCH.match(x) for x in log1.splitlines()) if m}
    x32 = {}
    for line in log1.splitlines():
        if line.startswith("X32 "):
            m = _X32.match(line)
            assert m, f"unparsed X32 line: {line!r}"
            assert (m.group(1), int(m.group(2))) not in x32, "a duplicate X32 line"
            x32[(m.group(1), int(m.group(2)))] = m
    assert sorted(ep) == list(range(1, EPOCHS + 1))
    assert sorted(k for k in x32 if k[0] == "raw") == [("raw", e) for e in range(1, EPOCHS + 1)]
    assert sorted(k for k in x32 if k[0] == "avg1") == [("avg1", e) for e in range(1, EPOCHS + 1)]
    assert sorted(k for k in x32 if k[0] == "avgc") == [("avgc", e) for e in range(2, EPOCHS + 1)]
    assert len({i for _, i, _ in steps}) == 2          # two accumulators
    for e in range(1, EPOCHS + 1):
        r = x32[("raw", e)]
        assert r.group(3) is None
        assert f"{float(r.group(5)):.3f}" == f"{float(ep[e].group(5)):.3f}", (e, r.group(5), ep[e].group(5))
        assert int(r.group(7)) == int(ep[e].group(6))
    per_epoch = {int(x32[("avg1", e)].group(3)) for e in range(1, EPOCHS + 1)}
    assert len(per_epoch) == 1
    spe = per_epoch.pop()
    assert spe > 1
    for e in range(2, EPOCHS + 1):
        assert int(x32[("avgc", e)].group(3)) == (e - 1) * spe
    assert x32[("avgc", 2)].groups()[2:] == x32[("avg1", 2)].groups()[2:], "avgc is not avg1 at epoch 2"
    assert any(x32[("avgc", e)].groups()[4:] != x32[("avg1", e)].groups()[4:] for e in range(3, EPOCHS + 1))
    # the copies are not the raw weights: somewhere a printed number differs
    assert any(x32[("avg1", e)].group(5) != x32[("raw", e)].group(5) or x32[("avg1", e)].group(8) != x32[("raw", e)].group(8)
               for e in range(1, EPOCHS + 1))
    print(f"ok  X32 lines: raw / avg1 on {EPOCHS} epochs, avgc from epoch 2; {spe} steps an epoch; avgc = avg1 at epoch 2")

    # 5 — the scoring models hold the hand means of the captured step weights
    first = steps[0][1]                                # the accumulator updated from step 1 is avg1
    a1 = [w for kind, i, w in steps if kind == "step" and i == first]
    ac = [w for kind, i, w in steps if kind == "step" and i != first]
    assert len(a1) == EPOCHS * spe and len(ac) == (EPOCHS - 1) * spe
    c1 = [w for kind, i, w in steps if kind == "copy" and i == first]
    cc = [w for kind, i, w in steps if kind == "copy" and i != first]
    assert len(c1) == EPOCHS and len(cc) == EPOCHS - 1

    def hand(ws):
        return {k: torch.stack([w[k].to(torch.float64) for w in ws]).mean(dim=0) for k in ws[0]}

    for e in range(1, EPOCHS + 1):
        h = hand(a1[(e - 1) * spe: e * spe])
        for k in h:
            assert torch.allclose(c1[e - 1][k].to(torch.float64), h[k], atol=1e-6), ("avg1", e, k)
    for e in range(2, EPOCHS + 1):
        h = hand(ac[: (e - 1) * spe])
        for k in h:
            assert torch.allclose(cc[e - 2][k].to(torch.float64), h[k], atol=1e-6), ("avgc", e, k)
    # and the path really moved inside an epoch (a mean of identical points would prove nothing)
    k0 = next(iter(a1[0]))
    assert float((a1[0][k0] - a1[spe - 1][k0]).abs().max()) > 1e-4
    print("ok  the scoring models hold the hand means: each epoch's steps (avg1), every step from epoch 2 (avgc)")


def test_refusals():
    import train_m2
    train_m2.table_counts = lambda: {}
    cases = [("COL_DROPOUT_P", 0.1, 1, "not with BASKET or COL_DROPOUT_P"),
             ("COL_DROPOUT_P", 0.0, 2, "must be 0 or 1")]
    for name, val, knob, want in cases:
        old = getattr(train_m2, name)
        setattr(train_m2, name, val)
        train_m2.AVG_WEIGHTS = knob
        try:
            _run(train_m2, ARGV)
            raise AssertionError(f"{name}={val} AVG_WEIGHTS={knob} was not refused")
        except SystemExit as err:
            assert want in str(err), err
        finally:
            setattr(train_m2, name, old)
            train_m2.AVG_WEIGHTS = 0
    print("ok  refusals: with COL_DROPOUT_P; a value other than 0 / 1")


def main():
    test_step_mean_is_the_hand_mean()
    test_copy_to_and_its_refusals()
    test_float64_keeps_small_increments()
    test_oscillating_path_scores_the_centre()
    print("ok  StepMean: the hand mean, reset, read-only, copy_to, float64, an oscillating path's centre")
    test_knob_is_passive_and_lines_are_right()
    test_refusals()
    print("\nALL PASS")


if __name__ == "__main__":
    main()
