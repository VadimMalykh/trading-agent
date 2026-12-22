"""X29 (NEXT_TRAINING_PLAN §2) — the three-timestamp split `train_window_at` on planted data:
the index function by hand, then train_m2 → checkpoint → eval_m2 → dump on CPU for both arms,
without a database.

Run inside the trainer image (nothing on the host):
    docker compose --profile ml run --rm --no-deps ml_trainer python tests/test_train_window_at.py

What it asserts — the wiring a GPU run's acceptance and the read depend on:
  1. Unset, the knobs change nothing: the default split is `time_split_indices`' own.
  2. The stale shape: train = every sample before TRAIN_END_AT, validation = every sample at
     or after SPLIT_AT, the gap's samples on neither side.
  3. The fresh shape: the newest N samples before TRAIN_END_AT, N = the count before
     TRAIN_MATCH_AT; the start is a whole timestamp (every sample of the start bar is in,
     none earlier), the count is N .. N + one timestamp's samples − 1; late listings counted.
  4. Stamps out of order are refused; a match stamp before the first sample leaves no train.
  5. End to end, each arm: the `Split train_window_at` line (stamps, N, counts, ranges), the
     checkpoint meta, no training label built from a validation-period price, normalisation
     fitted on the arm's own rows, an ordinary servable per-pair checkpoint.
  6. eval_m2 scores exactly the stored validation rows — the same rows in both arms.
  7. The trainer's refusals: SPLIT_AT alone, TRAIN_MATCH_AT without TRAIN_END_AT,
     TRAIN_END_AT without SPLIT_AT, with BASKET, with SPLIT_EMBARGO, with a fold variable,
     stamps out of order, an empty side.
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile

TMP = tempfile.mkdtemp(prefix="x29_e2e_")
os.environ.update({
    "FEATURE_GROUPS": "legacy", "CANDLE_INTERVAL": "5m",
    "MODEL_DIR": os.path.join(TMP, "models"), "OUTPUT_DIR": os.path.join(TMP, "output"),
    "PAIR_EMBED_DIM": "8", "HIDDEN_SIZE": "16", "NUM_WORKERS": "0", "BATCH_SIZE": "64",
    "MIN_GATED_FOR_CKPT": "1", "SEED": "1",
})
for k in ("VAL_OFFSET", "TRAIN_FRACTION", "SPLIT_EMBARGO", "LABEL_MODE", "ARCHIVE_OI", "BYBIT_OI",
          "BASKET", "SPLIT_AT", "TRAIN_END_AT", "TRAIN_MATCH_AT"):
    os.environ.pop(k, None)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import config  # noqa: E402
from data import dataset as D  # noqa: E402
from data.features import FEATURE_COLS  # noqa: E402

PAIRS = [f"P{i:02d}USDT" for i in range(12)]
G, SEQ, HORIZONS, MAX_H_BARS = 2000, 8, [5, 10], 2
GRID = pd.date_range(pd.Timestamp("2025-12-01 00:00", tz="UTC"), periods=G, freq="5min")
LISTED_AT = {9: 150, 10: 400, 11: 900}            # three late listings, one inside the gap
B_MATCH, B_SPLIT = 700, 1500                      # the stale arm's end; validation's start
B_FRESH_END = B_SPLIT - MAX_H_BARS                # "one day before": the longest horizon's reach


def _iso(b):
    return GRID[b].strftime("%Y-%m-%dT%H:%M:%SZ")


def _ns(b):
    return int(GRID[b].value)


def _frames():
    rng = np.random.default_rng(2029)
    market = rng.normal(0, 0.003, G)
    drift = np.linspace(0.0, 3.0, G)              # a column whose mean depends on the window
    out = {}
    for i, p in enumerate(PAIRS):
        close = 50.0 * (1 + i) * np.exp(np.cumsum(market + rng.normal(0, 0.002, G)))
        df = pd.DataFrame({c: rng.normal(0.1 * i, 1.0, G) for c in FEATURE_COLS}, index=GRID)
        df[FEATURE_COLS[0]] = np.concatenate([[0.0], market[:-1]]) * 100 + rng.normal(0, 0.5, G)
        df[FEATURE_COLS[1]] = drift + rng.normal(0, 0.1, G)
        df["close"] = close
        out[p] = df.iloc[LISTED_AT.get(i, 0):]
    return out


FRAMES = _frames()
D.build_feature_frame = lambda pair, candle_interval, max_rows=None, feature_cols=None: \
    FRAMES[pair][list(feature_cols) + ["close"]].copy()


def _quiet(fn, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return fn(*a, **kw), buf.getvalue()


def _times():
    b, _ = _quiet(D.build_m2_index_bundle, pairs=PAIRS, seq_len=SEQ, horizons_minutes=HORIZONS,
                  candle_interval="5m")
    return np.asarray(b.times, dtype=np.int64)


def test_knobs_off_by_default():
    assert config.TRAIN_END_AT == "" and config.TRAIN_MATCH_AT == "" and config.SPLIT_AT == ""
    t = _times()
    tr, va = D.time_split_indices(t, 0.2)
    assert tr.shape[0] + va.shape[0] == t.shape[0] and t[tr].max() <= t[va].min()


def test_stale_shape_has_a_gap():
    t = _times()
    tr, va, info = D.train_window_at_indices(t, _ns(B_SPLIT), _ns(B_MATCH))
    assert np.array_equal(np.sort(tr), np.nonzero(t < _ns(B_MATCH))[0])
    assert np.array_equal(np.sort(va), np.nonzero(t >= _ns(B_SPLIT))[0])
    gap = int(((t >= _ns(B_MATCH)) & (t < _ns(B_SPLIT))).sum())
    assert gap > 0 and info["gap_samples"] == gap and info["match_n"] is None
    assert tr.shape[0] + va.shape[0] + gap == t.shape[0]
    assert info["train_start_ns"] == int(t.min())


def test_fresh_shape_matches_the_count_on_a_whole_timestamp():
    t = _times()
    n = int((t < _ns(B_MATCH)).sum())
    tr, va, info = D.train_window_at_indices(t, _ns(B_SPLIT), _ns(B_FRESH_END), _ns(B_MATCH))
    t0 = int(t[tr].min())
    at_start = int((t == t0).sum())
    assert info["match_n"] == n and info["train_start_ns"] == t0
    assert n <= tr.shape[0] <= n + at_start - 1, (n, tr.shape[0], at_start)
    # a whole-timestamp window: exactly the samples in [t0, end), nothing cut, nothing earlier
    assert np.array_equal(np.sort(tr), np.nonzero((t >= t0) & (t < _ns(B_FRESH_END)))[0])
    # one bar later would fall short of N: the start is the latest that still holds N
    assert int(((t > t0) & (t < _ns(B_FRESH_END))).sum()) < n
    assert np.array_equal(np.sort(va), np.nonzero(t >= _ns(B_SPLIT))[0])
    # the later window holds more rows of the late listings and fewer bars: it starts later
    # than "the stale start + the same number of bars" would
    assert t0 > int(t.min()) + (B_FRESH_END - B_MATCH) * 300 * 10**9
    # no training label is built from a validation-period price
    assert int(t[tr].max()) + MAX_H_BARS * 300 * 10**9 <= _ns(B_SPLIT)
    # a match stamp one bar before the end drops at most the first bar's samples
    tr2, _, info2 = D.train_window_at_indices(t, _ns(B_SPLIT), _ns(B_MATCH), _ns(B_MATCH - 1))
    assert info2["match_n"] <= tr2.shape[0] <= int((t < _ns(B_MATCH)).sum())
    assert int(t[tr2].min()) <= int(t.min()) + 2 * 300 * 10**9


def test_order_and_empty():
    t = _times()
    for args in ((_ns(B_MATCH), _ns(B_SPLIT)),                       # end after split
                 (_ns(B_SPLIT), _ns(B_MATCH), _ns(B_MATCH)),         # match == end
                 (_ns(B_SPLIT), _ns(B_MATCH), _ns(B_MATCH + 5))):    # match after end
        try:
            D.train_window_at_indices(t, *args)
        except ValueError:
            continue
        raise AssertionError(f"stamps out of order must be refused: {args}")
    tr, _, info = D.train_window_at_indices(t, _ns(B_SPLIT), _ns(B_MATCH), int(t.min()))
    assert tr.shape[0] == 0 and info["match_n"] == 0


# ---------------------------------------------------------------- end to end
def _run(mod, argv):
    buf, old = io.StringIO(), sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    return buf.getvalue()


ARGV = ["train_m2.py", "--pairs", ",".join(PAIRS), "--epochs", "2", "--seq-len", str(SEQ),
        "--horizons", "5,10", "--primary", "10", "--device", "cpu"]


def _set(train_m2, **kw):
    base = {"SPLIT_AT": "", "TRAIN_END_AT": "", "TRAIN_MATCH_AT": "", "SPLIT_EMBARGO": 0, "BASKET": 0}
    base.update(kw)
    for k, v in base.items():
        setattr(train_m2, k, v)


def _arm(train_m2, eval_m2, torch, name, **knobs):
    _set(train_m2, **knobs)
    log = _run(train_m2, ARGV)
    split = [x for x in log.splitlines() if x.startswith("Split ")]
    assert len(split) == 1 and split[0].startswith("Split train_window_at |"), log[-2000:]
    ckpt = os.path.join(TMP, f"{name}.pt")
    shutil.copy(os.path.join(os.environ["MODEL_DIR"], "m2_multi.pt"), ckpt)
    meta = torch.load(ckpt, map_location="cpu", weights_only=False)["meta"]
    _set(train_m2)
    elog = _run(eval_m2, ["eval_m2.py", "--checkpoint", ckpt, "--dump-preds", "--no-write-gate-meta"])
    dump = pd.read_parquet(os.path.join(os.environ["OUTPUT_DIR"], "eval_preds.parquet"))
    return split[0], meta, elog, dump


def _field(line, key):
    return line.split(f"{key}=")[1].split()[0]


def test_end_to_end_both_arms():
    import torch
    import train_m2
    import eval_m2
    import serve
    train_m2.table_counts = lambda: {}
    t = _times()
    n = int((t < _ns(B_MATCH)).sum())
    n_val = int((t >= _ns(B_SPLIT)).sum())
    val_from = GRID[B_SPLIT].strftime("%Y-%m-%d %H:%M UTC")

    s_line, s_meta, s_elog, s_dump = _arm(train_m2, eval_m2, torch, "stale",
                                          SPLIT_AT=_iso(B_SPLIT), TRAIN_END_AT=_iso(B_MATCH))
    f_line, f_meta, f_elog, f_dump = _arm(train_m2, eval_m2, torch, "fresh", SPLIT_AT=_iso(B_SPLIT),
                                          TRAIN_END_AT=_iso(B_FRESH_END), TRAIN_MATCH_AT=_iso(B_MATCH))

    # the Split lines: stamps, N, counts, ranges
    assert f"split_at={_iso(B_SPLIT)} train_end_at={_iso(B_MATCH)} train_match_at=- match_n=-" in s_line, s_line
    assert f"train={n} val={n_val} |" in s_line and f"val [{val_from} →" in s_line, s_line
    assert (f"split_at={_iso(B_SPLIT)} train_end_at={_iso(B_FRESH_END)} train_match_at={_iso(B_MATCH)} "
            f"match_n={n} ") in f_line, f_line
    n_fresh = int(_field(f_line, "train"))
    assert n <= n_fresh <= n + 11 and f"val={n_val} |" in f_line and f"val [{val_from} →" in f_line, f_line
    assert int(_field(s_line, "gap_samples")) > int(_field(f_line, "gap_samples")) > 0
    # the two validation ranges are the same text
    assert s_line.split("| val [")[1] == f_line.split("| val [")[1]
    print(f"ok  Split lines: stale train={n}, fresh train={n_fresh} (N={n}), val={n_val} in both")

    # checkpoint meta
    for meta, end_b, match in ((s_meta, B_MATCH, None), (f_meta, B_FRESH_END, _iso(B_MATCH))):
        assert meta["split"] == "train_window_at" and meta["split_at"] == _iso(B_SPLIT)
        assert meta["train_end_at"] == _iso(end_b) and meta["train_match_at"] == match
        assert meta["train_match_n"] == (n if match else None) and meta["basket"] is None
        assert pd.Timestamp(meta["val_start"]) == GRID[B_SPLIT]
        assert pd.Timestamp(meta["train_end"]) == GRID[end_b - 1]
        # no training label reaches a validation-period price
        assert pd.Timestamp(meta["train_end"]) + pd.Timedelta(minutes=5 * MAX_H_BARS) <= GRID[B_SPLIT] \
            or end_b == B_MATCH
        assert serve.unservable_reason(meta) is None
    assert pd.Timestamp(s_meta["train_start"]) == pd.Timestamp(int(t.min()), tz="UTC")
    assert pd.Timestamp(f_meta["train_start"]) > pd.Timestamp(s_meta["train_start"])
    assert f_meta["val_end"] == s_meta["val_end"]
    print("ok  checkpoint meta (stamps, N, boundaries); an ordinary servable per-pair checkpoint")

    # normalisation is each arm's own: the drifting column's mean is its window's mean
    col = 1
    for meta in (s_meta, f_meta):
        lo, hi = pd.Timestamp(meta["train_start"]), pd.Timestamp(meta["train_end"])
        f = FRAMES["P00USDT"]
        first = f.index.get_loc(lo)
        hand = f[FEATURE_COLS[col]].iloc[max(0, first - SEQ):f.index.get_loc(hi) + 1].mean()
        got = meta["norm_stats"]["P00USDT"]["mean"][col]
        assert abs(got - hand) < 0.02, (got, hand)
    assert f_meta["norm_stats"]["P00USDT"]["mean"][col] - s_meta["norm_stats"]["P00USDT"]["mean"][col] > 0.5
    print("ok  normalisation fitted on each arm's own training rows")

    # eval: exactly the stored validation rows, the same rows in both arms
    for elog, dump in ((s_elog, s_dump), (f_elog, f_dump)):
        assert "Fold split from checkpoint meta: split=train_window_at" in elog, elog[-1500:]
        d = dump[dump["horizon"] == 10]
        assert len(d) == n_val and int(d["ts"].min()) == _ns(B_SPLIT), (len(d), n_val)
        assert set(d["pair"].astype(str)) == set(PAIRS)
    a = s_dump[s_dump["horizon"] == 10].sort_values(["pair", "ts"]).reset_index(drop=True)
    b = f_dump[f_dump["horizon"] == 10].sort_values(["pair", "ts"]).reset_index(drop=True)
    assert np.array_equal(a["ts"].to_numpy(), b["ts"].to_numpy()) and list(a["pair"]) == list(b["pair"])
    assert np.allclose(a["fwd_ret"].to_numpy(), b["fwd_ret"].to_numpy())
    assert not np.allclose(a["conf"].to_numpy(), b["conf"].to_numpy())      # two different models
    print(f"ok  eval dumps: {n_val} validation rows, identical rows and returns in both arms")


def test_trainer_refusals():
    import train_m2
    train_m2.table_counts = lambda: {}
    cases = {
        "SPLIT_AT alone": (dict(SPLIT_AT=_iso(B_SPLIT)), ARGV),
        "TRAIN_MATCH_AT without TRAIN_END_AT": (dict(SPLIT_AT=_iso(B_SPLIT), TRAIN_MATCH_AT=_iso(B_MATCH)), ARGV),
        "TRAIN_END_AT without SPLIT_AT": (dict(TRAIN_END_AT=_iso(B_MATCH)), ARGV),
        "with BASKET": (dict(BASKET=1, SPLIT_AT=_iso(B_SPLIT), TRAIN_END_AT=_iso(B_MATCH)), ARGV),
        "with SPLIT_EMBARGO": (dict(SPLIT_AT=_iso(B_SPLIT), TRAIN_END_AT=_iso(B_MATCH), SPLIT_EMBARGO=1), ARGV),
        "with a fold variable": (dict(SPLIT_AT=_iso(B_SPLIT), TRAIN_END_AT=_iso(B_MATCH)),
                                 ARGV + ["--val-offset", "0.1"]),
        "end after split": (dict(SPLIT_AT=_iso(B_MATCH), TRAIN_END_AT=_iso(B_SPLIT)), ARGV),
        "match after end": (dict(SPLIT_AT=_iso(B_SPLIT), TRAIN_END_AT=_iso(B_MATCH),
                                 TRAIN_MATCH_AT=_iso(B_MATCH + 1)), ARGV),
        "empty validation": (dict(SPLIT_AT="2030-01-01T00:00:00Z", TRAIN_END_AT=_iso(B_MATCH)), ARGV),
    }
    for name, (knobs, argv) in cases.items():
        _set(train_m2, **knobs)
        try:
            _run(train_m2, argv)
        except SystemExit as e:
            assert e.code not in (0, None), name
            continue
        finally:
            _set(train_m2)
        raise AssertionError(f"must be refused: {name}")
    print(f"ok  {len(cases)} refusals")


if __name__ == "__main__":
    tests = (test_knobs_off_by_default, test_stale_shape_has_a_gap,
             test_fresh_shape_matches_the_count_on_a_whole_timestamp, test_order_and_empty,
             test_end_to_end_both_arms, test_trainer_refusals)
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} passed")
