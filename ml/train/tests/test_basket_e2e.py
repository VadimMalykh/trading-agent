"""X28 (NEXT_TRAINING_PLAN §2) — BASKET=1 end to end on planted frames: train_m2 → checkpoint →
eval_m2 → dump, on CPU, without a database.

Run inside the trainer image (nothing on the host):
    docker compose --profile ml run --rm --no-deps ml_trainer python tests/test_basket_e2e.py

What it asserts — the wiring a GPU run's acceptance and read depend on:
  1. The trainer prints the `Basket:` line and a `Split split_at` line whose validation range
     starts at SPLIT_AT; the per-epoch `sel@cov0.05` line and a `saved →` line exist.
  2. The checkpoint's meta carries `basket` (members, the per-pair statistics), `split_at`,
     the pseudo-pair vocabulary and the basket's own statistics — and serve refuses it.
  3. eval_m2 rebuilds the series from the checkpoint alone and writes a dump with pair
     `BASKET` only, on exactly the validation basket bars, whose fwd_ret is the mean of the
     members' own forward returns (the read's validity check 1).
  4. The registered statistic recomputed from that dump equals the trainer's selected-epoch
     `sel@cov0.05 dir_acc` to 0.001 (the read's validity check 2).
"""
import contextlib
import io
import os
import sys
import tempfile

TMP = tempfile.mkdtemp(prefix="x28_e2e_")
SPLIT_ISO = "2025-12-16T19:40:00Z"
os.environ.update({
    "BASKET": "1", "SPLIT_AT": SPLIT_ISO, "FEATURE_GROUPS": "legacy", "CANDLE_INTERVAL": "5m",
    "MODEL_DIR": os.path.join(TMP, "models"), "OUTPUT_DIR": os.path.join(TMP, "output"),
    "PAIR_EMBED_DIM": "8", "HIDDEN_SIZE": "16", "NUM_WORKERS": "0", "BATCH_SIZE": "64",
    "MIN_GATED_FOR_CKPT": "1", "SEED": "1",
})
for k in ("VAL_OFFSET", "TRAIN_FRACTION", "SPLIT_EMBARGO", "LABEL_MODE", "ARCHIVE_OI", "BYBIT_OI"):
    os.environ.pop(k, None)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from data import dataset as D  # noqa: E402
from data.features import FEATURE_COLS  # noqa: E402

PAIRS = [f"P{i:02d}USDT" for i in range(12)]
G, SEQ = 1500, 8
GRID = pd.date_range(pd.Timestamp("2025-12-13 00:00", tz="UTC"), periods=G, freq="5min")
SPLIT_BAR = int(np.searchsorted(GRID.values, pd.Timestamp(SPLIT_ISO).tz_convert("UTC").to_datetime64()))
LISTED_AT = {9: 100, 10: 200, 11: 300}


def _frames():
    rng = np.random.default_rng(2028)
    market = rng.normal(0, 0.003, G)
    out = {}
    for i, p in enumerate(PAIRS):
        close = 50.0 * (1 + i) * np.exp(np.cumsum(market + rng.normal(0, 0.002, G)))
        df = pd.DataFrame({c: rng.normal(0.1 * i, 1.0, G) for c in FEATURE_COLS}, index=GRID)
        df["has_book"] = (np.arange(G) >= 400).astype(float)
        df[FEATURE_COLS[0]] = np.concatenate([[0.0], market[:-1]]) * 100 + rng.normal(0, 0.5, G)
        df["close"] = close
        out[p] = df.iloc[LISTED_AT.get(i, 0):]
    return out


FRAMES = _frames()
D.build_feature_frame = lambda pair, candle_interval, max_rows=None, feature_cols=None: \
    FRAMES[pair][list(feature_cols) + ["close"]].copy()


def _run(mod, argv):
    buf, old = io.StringIO(), sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(buf):
            try:
                mod.main()
            except SystemExit as e:
                if e.code not in (0, None):
                    sys.stderr.write(buf.getvalue()[-4000:])
                    raise
    finally:
        sys.argv = old
    return buf.getvalue()


def main():
    assert GRID[SPLIT_BAR].strftime("%Y-%m-%dT%H:%M:%SZ") == SPLIT_ISO
    import torch
    import train_m2
    train_m2.table_counts = lambda: {}
    log = _run(train_m2, ["train_m2.py", "--pairs", ",".join(PAIRS), "--epochs", "3", "--seq-len", str(SEQ),
                          "--horizons", "5,10", "--primary", "10", "--device", "cpu"])
    lines = log.splitlines()
    basket_line = [x for x in lines if x.startswith("Basket: ")]
    split_line = [x for x in lines if x.startswith("Split ")]
    assert len(basket_line) == 1 and len(split_line) == 1, log[-3000:]
    val_from = GRID[SPLIT_BAR].strftime("%Y-%m-%d %H:%M UTC")
    assert split_line[0].startswith("Split split_at |") and f"val [{val_from} →" in split_line[0], split_line
    assert "first bar with n members 9: " in basket_line[0] and "12: " in basket_line[0]
    epochs = [x for x in lines if x.startswith("epoch ") and "sel@cov0.05 dir_acc=" in x]
    saved = [i for i, x in enumerate(lines) if "saved → " in x]
    assert len(epochs) == 3 and saved, log[-3000:]
    assert "Pair embedding: ON dim=8 n_pairs=1" in log
    print("ok  trainer lines (Basket:, Split split_at, epochs, saved)")

    ckpt_path = os.path.join(os.environ["MODEL_DIR"], "m2_multi.pt")
    meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)["meta"]
    assert meta["basket"]["members"] == PAIRS and meta["basket"]["min_members"] == 9
    assert set(meta["basket"]["member_norm_stats"]) == set(PAIRS) | {"_global"}
    assert meta["split_at"] == SPLIT_ISO and meta["split_at_ns"] == GRID[SPLIT_BAR].value
    assert meta["pair_vocab"] == ["BASKET"] and "BASKET" in meta["norm_stats"] and meta["split"] == "split_at"
    assert meta["pairs"] == PAIRS and meta["norm"] == "basket_two_stage_train_only"
    import serve
    reason = serve.unservable_reason(meta)
    assert reason and "BASKET" in reason
    print("ok  checkpoint meta; serve refuses it")

    import eval_m2
    elog = _run(eval_m2, ["eval_m2.py", "--checkpoint", ckpt_path, "--dump-preds", "--no-write-gate-meta"])
    assert "Basket checkpoint: members=" in elog and sum(x.startswith("Basket: ") for x in elog.splitlines()) == 1
    dump = pd.read_parquet(os.path.join(os.environ["OUTPUT_DIR"], "eval_preds.parquet"))
    assert set(dump["pair"].astype(str)) == {"BASKET"} and sorted(dump["horizon"].unique()) == [5, 10]
    d10 = dump[dump["horizon"] == 10].sort_values("ts").reset_index(drop=True)

    # the hand series: the members' own 2-bar forward returns, averaged, on bars with every return known
    fwd = pd.DataFrame({p: f["close"].shift(-2) / f["close"] - 1 for p, f in FRAMES.items()})
    fwd1 = pd.DataFrame({p: f["close"].shift(-1) / f["close"] - 1 for p, f in FRAMES.items()})
    member = pd.DataFrame({p: pd.Series(True, index=f.index) for p, f in FRAMES.items()}).reindex(GRID).fillna(False)
    known = (fwd.reindex(GRID).notna() | ~member).all(axis=1) & (fwd1.reindex(GRID).notna() | ~member).all(axis=1)
    hand = fwd.reindex(GRID).mean(axis=1)[known]
    hand = hand[hand.index >= GRID[SPLIT_BAR]]
    hand_ns = np.array([t.value for t in hand.index], dtype=np.int64)     # ns whatever the index unit
    assert np.array_equal(d10["ts"].to_numpy(np.int64), hand_ns), (len(d10), len(hand), d10["ts"].iloc[0], hand_ns[0])
    assert np.allclose(d10["fwd_ret"].to_numpy(np.float64), hand.to_numpy(), atol=2e-7)
    y = np.where(hand.to_numpy() > 0.002, 2, np.where(hand.to_numpy() < -0.002, 0, 1))
    edge = np.abs(np.abs(hand.to_numpy()) - 0.002) < 1e-7
    assert np.array_equal(d10["y3"].to_numpy()[~edge], y[~edge])
    print(f"ok  dump: pair BASKET, {len(d10)} validation bars, fwd_ret = the members' mean")

    # validity check 2: the registered statistic from the dump = the trainer's selected epoch
    from m3 import basket as B
    e = B.parse_epochs(log)
    sel = B.log_numbers(e)
    b = pd.DataFrame({"ts": d10["ts"], "side": d10["side"].astype(int), "conf": d10["conf"].astype(float),
                      "y": d10["y3"].astype(int) - 1})
    stat = B.stat_at(b, 0.05)
    assert abs(stat["dir_acc"] - sel["selected_dir_acc"]) <= 0.001, (stat, sel)
    assert stat["n_dir"] == sel["selected_n_dir"], (stat, sel)
    print(f"ok  dump statistic {stat['dir_acc']:.4f} = the log's selected epoch {sel['selected_dir_acc']:.3f} (n_dir {stat['n_dir']})")
    print("4 passed")


if __name__ == "__main__":
    main()
