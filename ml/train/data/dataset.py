"""Sequence datasets for M1 (single horizon) and M2 (multi-horizon)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import (
    BASKET_MIN_MEMBERS,
    BASKET_NAME,
    CANDLE_INTERVAL,
    FEATURE_DIM,
    FLAT_THRESHOLD,
    FLAT_THRESHOLD_PER_HORIZON,
    HORIZON_MINUTES,
    HORIZONS_MINUTES,
    LABEL_MODE,
    VN_CALIB_END,
    VN_MIN_SIGMA,
    VN_VOL_WINDOW,
    NORM_CLIP,
    NORM_DEGENERATE_MODE,
    NORM_DEGENERATE_STD,
    NORM_LEGACY_BROKEN_STD,
    PAIRS,
    SEQ_LEN,
)
from data.features import (
    BOOK_FEATURES,
    FEATURE_COLS,
    FEATURE_DIM_EFFECTIVE,
    MARKET_CONTEXT_COLS,
    apply_market_context,
    build_feature_frame,
    market_context_inputs,
    make_labels,
    make_labels_and_returns,
    labels_from_return,
    labels_from_z,
    volnorm_z,
)


BAR_MINUTES_BY_INTERVAL = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}


def horizon_bars(candle_interval: str, horizon_minutes: int) -> int:
    """Bars needed to span `horizon_minutes` at `candle_interval`.

    Raises on an unknown interval instead of silently assuming 1m — a silent
    fallback here would scale every horizon (and therefore every label and every
    P&L hold) by the wrong factor. Cf. the R3 silent-primary-fallback lesson.
    """
    bar = BAR_MINUTES_BY_INTERVAL.get(candle_interval)
    if bar is None:
        raise ValueError(
            f"CANDLE_INTERVAL={candle_interval!r} is not a known bar size "
            f"(known: {sorted(BAR_MINUTES_BY_INTERVAL)})."
        )
    if horizon_minutes % bar != 0:
        print(
            f"  WARNING [horizon] {horizon_minutes}m is not a multiple of the "
            f"{candle_interval} bar; truncating to {max(1, horizon_minutes // bar)} bars "
            f"(= {max(1, horizon_minutes // bar) * bar}m)."
        )
    return max(1, horizon_minutes // bar)


def _ts_to_i64(index_val) -> np.int64:
    ts = pd.Timestamp(index_val)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return np.int64(ts.value)


_DEGENERATE_ACTION = (
    "forcing them to 0 (NORM_DEGENERATE_MODE=zero: what the model actually saw in "
    "training)" if NORM_DEGENERATE_MODE == "zero"
    else "passing them through UNSCALED (NORM_DEGENERATE_MODE=passthrough)"
)
_DEGENERATE_HINT = (
    "           These features carry NO training signal (their source has no history\n"
    "           inside the train window), so the model cannot have learned from them.\n"
    "           To actually use them, train on a window where they EXIST "
    "(--require-book)\n"
    "           or drop them from FEATURE_COLS. A normalization setting cannot fix it."
)


def degenerate_std_mask(std: np.ndarray, threshold: float = NORM_DEGENERATE_STD) -> np.ndarray:
    """Bool mask of columns whose std carries no information (see config NORM_*)."""
    return np.asarray(std) <= threshold


def _fix_degenerate_std(
    std: np.ndarray,
    threshold: float,
    label: str,
    feature_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, List[int]]:
    """Rewrite degenerate stds to 1.0 and report which columns were affected.

    A column whose std is <= `threshold` has no variance, so dividing by it is
    meaningless and — with the old additive-epsilon std of 1e-6 — actively
    catastrophic (see the NORM_* block in config.py). std=1.0 removes the blowup;
    the returned index list then drives `zero_degenerate`, which under the default
    NORM_DEGENERATE_MODE=zero pins those columns to 0 so train/val/serve all show
    the model the same (uninformative) value it was trained on.
    """
    std = np.array(std, dtype=np.float32, copy=True)
    bad = degenerate_std_mask(std, threshold)
    idx = [int(i) for i in np.nonzero(bad)[0]]
    if idx:
        std[bad] = 1.0
        names = feature_names if feature_names is not None else FEATURE_COLS
        shown = [
            (names[i] if i < len(names) else f"col{i}") for i in idx
        ]
        print(
            f"  WARNING [norm] {label}: {len(idx)}/{std.shape[0]} features have "
            f"DEGENERATE train variance (std<={threshold:g}) -> {_DEGENERATE_ACTION} "
            f"instead of dividing by ~0. Affected: {', '.join(shown)}"
        )
        print(_DEGENERATE_HINT)
    return std, idx


def finalize_train_std(
    std_raw: np.ndarray,
    label: str,
    feature_names: Sequence[str] | None = None,
    eps: float = 1e-6,
) -> tuple[np.ndarray, List[int]]:
    """Turn a raw train std into the std actually used for normalization.

    Healthy columns keep the legacy `raw + eps` value byte-for-byte, so this is a
    no-op for every feature that was already scaled sanely. Columns whose RAW std
    is <= NORM_DEGENERATE_STD (i.e. constant in train) get std=1.0 instead of the
    old `0 + eps = 1e-6`, which is the whole point of the fix. The threshold is
    checked on the RAW std, before eps is added — checking afterwards would never
    fire, since `0 + 1e-6` sits above any sane degeneracy threshold.
    """
    std_raw = np.asarray(std_raw, dtype=np.float32)
    std = (std_raw + np.float32(eps)).astype(np.float32)
    bad = degenerate_std_mask(std_raw, NORM_DEGENERATE_STD)
    idx = [int(i) for i in np.nonzero(bad)[0]]
    if idx:
        std[bad] = 1.0
        names = feature_names if feature_names is not None else FEATURE_COLS
        shown = [(names[i] if i < len(names) else f"col{i}") for i in idx]
        print(
            f"  WARNING [norm] {label}: {len(idx)}/{std.shape[0]} features are "
            f"CONSTANT in the train window (raw std<={NORM_DEGENERATE_STD:g}) -> "
            f"{_DEGENERATE_ACTION} instead of dividing by ~0. "
            f"Affected: {', '.join(shown)}"
        )
        print(_DEGENERATE_HINT)
    return std, idx


def sanitize_norm_stats(
    norm_stats: Dict[str, dict],
    label: str = "checkpoint",
    feature_names: Sequence[str] | None = None,
) -> Dict[str, dict]:
    """Repair the broken std=1e-6 baked into pre-2026-08-17 checkpoints.

    Every checkpoint trained on a global-time split before the fix stored
    std=1e-6 (=0 + additive epsilon) for each feature that was constant in train,
    so applying those stats multiplied live/val inputs by 1e6. Rewrite any stored
    std at or below NORM_LEGACY_BROKEN_STD to 1.0 so the column passes through
    unscaled. Returns a NEW dict; the input is not mutated.

    Threshold choice: 1.1e-6 is coarser than the 1e-8 used at FIT time (there we see
    the raw std, before the epsilon). It could in principle also catch a column whose
    real std is genuinely below ~1e-6 — `micro_mid` on BTC is the only plausible
    candidate. That mis-fire is benign (the feature passes through at ~1e-6 magnitude,
    i.e. the model ignores it) whereas a missed broken column multiplies inputs by
    1e6, so the asymmetry justifies being aggressive here. It is logged either way,
    and it only applies to checkpoints written before the fix — newly fitted stats
    use the precise raw-std threshold and never reach this path.
    """
    if not norm_stats:
        return norm_stats
    out: Dict[str, dict] = {}
    for key, st in norm_stats.items():
        if not isinstance(st, dict) or "std" not in st:
            out[key] = st
            continue
        std, idx = _fix_degenerate_std(
            np.asarray(st["std"], dtype=np.float32),
            NORM_LEGACY_BROKEN_STD,
            f"{label}[{key}]",
            feature_names,
        )
        new = dict(st)
        new["std"] = std.tolist()
        if idx:
            new["degenerate_cols"] = idx
        out[key] = new
    return out


def clip_norm(arr: np.ndarray, clip: float = NORM_CLIP) -> np.ndarray:
    """Clip normalized features to +/-clip in place (0 disables). See config NORM_CLIP."""
    if clip and clip > 0:
        np.clip(arr, -clip, clip, out=arr)
    return arr


def zero_degenerate(arr: np.ndarray, cols: Sequence[int] | None) -> np.ndarray:
    """Pin train-constant feature columns to 0 (last axis), in place.

    Applied identically in train, eval and serve so the model always sees the same
    value for a feature it could not learn from. See config NORM_DEGENERATE_MODE.
    """
    if not cols or NORM_DEGENERATE_MODE != "zero" or arr.size == 0:
        return arr
    idx = np.asarray(list(cols), dtype=np.intp)
    idx = idx[idx < arr.shape[-1]]
    if idx.size:
        arr[..., idx] = 0.0
    return arr


# Above this, a normalized value cannot be a fat tail — it means the scale itself is
# wrong (the old std=1e-6 bug produced 1e6..1e8). Between NORM_CLIP and this, values are
# plausible heavy-tailed outliers that NORM_CLIP winsorizes; that is expected on crypto
# 1m/15m returns and is not a defect.
_NORM_BROKEN_Z = 1000.0

# C15 (2026-08-22): a max|z| alone cannot tell a genuine fat tail from a degenerate
# column. `hl_range` legitimately reaches 212-364 sigma with HUNDREDS of rows out
# there (real volatility events, spread over whole crash days). `beta_btc_1d` on the
# BTC row reached 590 sigma with about SEVEN rows out there, because the column was
# 1.0 everywhere except a handful of warm-up bars — constant in meaning, but with a
# raw std just above the 1e-8 CONSTANT threshold, so it was never zeroed. The
# distinguishing signal is how POPULATED the tail is, not how far it reaches.
_NORM_SPIKE_TAIL_FRAC = 1e-5


def norm_range_report(
    arr: np.ndarray, label: str, feature_names: Sequence[str] | None = None
) -> float:
    """Print max|z| (and the column responsible) after normalization.

    Streams over row-chunks: `np.abs(arr)` on a full 25M x 19 float32 matrix would
    allocate ~1.9GB, which is exactly the kind of transient that has OOM-killed these
    runs before.
    """
    if arr.size == 0:
        return 0.0
    f = arr.shape[-1]
    limit = NORM_CLIP if NORM_CLIP and NORM_CLIP > 0 else 50.0
    col_max = np.zeros(f, dtype=np.float32)
    col_tail = np.zeros(f, dtype=np.int64)
    flat = arr.reshape(-1, f)
    n_rows = int(flat.shape[0])
    for lo in range(0, flat.shape[0], _NORM_STREAM_ROWS):
        chunk = np.abs(flat[lo : lo + _NORM_STREAM_ROWS])
        np.maximum(col_max, np.nanmax(chunk, axis=0), out=col_max)
        col_tail += (chunk > limit).sum(axis=0)
    j = int(np.argmax(col_max))
    mx = float(col_max[j])
    names = feature_names if feature_names is not None else FEATURE_COLS
    worst = names[j] if j < len(names) else f"col{j}"
    tail_n = int(col_tail[j])
    tail_frac = tail_n / n_rows if n_rows else 0.0
    if mx > _NORM_BROKEN_Z:
        flag = "  <== BROKEN SCALE (not a fat tail — check norm stats)"
    elif mx > limit and tail_frac < _NORM_SPIKE_TAIL_FRAC:
        flag = (
            f"  <== DEGENERATE SPIKE ({tail_n} of {n_rows} rows beyond {limit:g} sd). "
            "A near-constant column whose few odd rows became a huge z. The CONSTANT "
            "detector missed it because its raw std is above NORM_DEGENERATE_STD. "
            "Check whether this column is constant BY CONSTRUCTION for this pair."
        )
    elif mx > limit:
        flag = (
            f"  (heavy tail, winsorized at +/-{limit:g}; "
            f"{tail_n} rows beyond — a populated tail, not a spike)"
        )
    else:
        flag = ""
    print(f"  [norm] {label}: max|z|={mx:.4g} on '{worst}'{flag}")
    return mx


def apply_norm_to_matrix(feats: np.ndarray, stats: dict) -> np.ndarray:
    """In-place-ish z-score of [T, F] using {mean, std} lists."""
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std, degen = _fix_degenerate_std(
        np.asarray(stats["std"], dtype=np.float32), NORM_LEGACY_BROKEN_STD, "matrix"
    )
    out = (feats - mean) / std
    return clip_norm(zero_degenerate(out, stats.get("degenerate_cols") or degen))


def apply_feature_norm(
    X: np.ndarray,
    pair_ids: np.ndarray,
    norm_stats: Dict[str, dict],
) -> np.ndarray:
    """Legacy helper for serve / tests: apply per-pair z-score on [N,T,F].

    Assumes `norm_stats` was already run through `sanitize_norm_stats` (serve.py
    does this at load). Degenerate stds are repaired defensively here too, but
    silently — otherwise every inference request would re-log the same warning.
    """
    if not norm_stats or X.size == 0:
        return X
    out = X.copy()
    global_stats = norm_stats.get("_global")
    for pair in np.unique(pair_ids):
        st = norm_stats.get(str(pair)) or norm_stats.get(pair) or global_stats
        if st is None:
            continue
        mean = np.asarray(st["mean"], dtype=np.float32).reshape(1, 1, -1)
        std = np.asarray(st["std"], dtype=np.float32)
        bad = degenerate_std_mask(std, NORM_LEGACY_BROKEN_STD)
        std = np.where(bad, np.float32(1.0), std).reshape(1, 1, -1)
        mask = pair_ids == pair
        sub = (out[mask] - mean) / std
        cols = st.get("degenerate_cols") or [int(i) for i in np.nonzero(bad)[0]]
        out[mask] = zero_degenerate(sub, cols)
    return clip_norm(out)


def build_arrays(
    pairs: List[str] | None = None,
    seq_len: int = SEQ_LEN,
    horizon_minutes: int = HORIZON_MINUTES,
    candle_interval: str = CANDLE_INTERVAL,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """M1: single-horizon labels. normalize=True keeps legacy full-series z-score."""
    pairs = pairs or PAIRS
    h_bars = horizon_bars(candle_interval, horizon_minutes)

    xs, ys = [], []
    meta = {"pairs": [], "n_per_pair": {}}

    for pair in pairs:
        pair = pair.strip()
        if not pair:
            continue
        frame = build_feature_frame(pair, candle_interval)
        if frame.empty or len(frame) < seq_len + h_bars + 5:
            meta["n_per_pair"][pair] = 0
            continue

        feats = frame.drop(columns=["close"]).values.astype(np.float32)
        labels = make_labels(frame["close"], h_bars, FLAT_THRESHOLD).values

        if normalize:
            mean = feats.mean(axis=0, keepdims=True)
            # Same degenerate-column guard as the M2 path (config NORM_* block):
            # a constant column must not be divided by ~0.
            std_row, degen = finalize_train_std(
                feats.std(axis=0), f"M1 build_arrays[{pair}]"
            )
            feats = (feats - mean) / std_row.reshape(1, -1)
            feats = clip_norm(zero_degenerate(feats, degen))

        count = 0
        for i in range(seq_len, len(feats) - h_bars):
            y = int(labels[i])
            if y < 0:
                continue
            xs.append(feats[i - seq_len : i])
            ys.append(y)
            count += 1

        meta["n_per_pair"][pair] = count
        meta["pairs"].append(pair)

    if not xs:
        return (
            np.zeros((0, seq_len, FEATURE_DIM_EFFECTIVE), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            meta,
        )

    X = np.stack(xs, axis=0)
    y = np.array(ys, dtype=np.int64)
    meta["n_samples"] = len(y)
    meta["horizon_bars"] = h_bars
    return X, y, meta


@dataclass
class PairSeries:
    """One symbol's bar matrix + labels. Windows are sliced lazily."""

    pair: str
    feats: np.ndarray  # [T, F] float32
    labels: Dict[str, np.ndarray]  # key -> [T] int64
    times: np.ndarray  # [T] int64 ns
    returns: Dict[str, np.ndarray]  # key -> [T] float32 raw forward return (quantile target)
    close: np.ndarray = None  # [T] float64 close prices (momentum + buy-hold baselines)
    book_present: np.ndarray = None  # [T] bool raw has_book flag (pre-norm, pre-ablation)
    # X2 (LABEL_MODE=volnorm): the FIXED labels, read by the validation loader and by
    # eval_m2 so selection and every printed metric stay on the control family's
    # definition. None under every other mode (== labels).
    labels_eval: Optional[Dict[str, np.ndarray]] = None


@dataclass
class M2IndexBundle:
    """Memory-light M2 data: per-pair series + sample index arrays."""

    series: List[PairSeries]
    pair_i: np.ndarray  # [N] int32 index into series
    t_i: np.ndarray  # [N] int32 end bar index (label at t_i, window ends at t_i)
    times: np.ndarray  # [N] int64
    horizon_keys: List[str]
    seq_len: int
    meta: dict

    @property
    def n_samples(self) -> int:
        return int(self.pair_i.shape[0])


def build_m2_index_bundle(
    pairs: List[str] | None = None,
    seq_len: int = SEQ_LEN,
    horizons_minutes: List[int] | None = None,
    candle_interval: str = CANDLE_INTERVAL,
    require_book: bool = False,
    ablate_features: List[str] | None = None,
    max_rows: int | None = None,
    feature_cols: List[str] | None = None,
) -> M2IndexBundle:
    """
    Load per-pair feature matrices once; record (pair, t) for each valid sample.
    Does NOT materialize [N, seq, F] (that caused multi-GB OOM).

    max_rows: only the last N candles per pair are loaded (tail window, like
    serve.py). Bounds peak RAM on small hosts (the always-on VM is 2GB and runs
    postgres + app + inference concurrently) — a full 8-12 pair × ~180d bundle
    plus accumulated eval tensors OOMs there. Default None = full history.

    Dense-window ablation support:
      require_book=True     -> a sample is valid only if the whole window
                               (t-seq_len : t) has book data (has_book==1), i.e.
                               restrict training to the live-book window.
      ablate_features=[...] -> zero those feature columns in every pair matrix
                               (book-OFF arm of the ablation). Applied before norm.
    """
    pairs = pairs or PAIRS
    horizons_minutes = horizons_minutes or HORIZONS_MINUTES
    h_bars_map = {h: horizon_bars(candle_interval, h) for h in horizons_minutes}
    max_h = max(h_bars_map.values()) if h_bars_map else 1
    horizon_keys = [str(h) for h in horizons_minutes]

    # A checkpoint records the exact columns it was trained on; re-scoring one must
    # rebuild THOSE columns, not today's list (see features.LEGACY_FEATURE_COLS).
    cols = list(feature_cols) if feature_cols else list(FEATURE_COLS)
    name_to_i = {n: i for i, n in enumerate(cols)}
    ablate_idx = []
    if ablate_features:
        ablate_idx = [name_to_i[n] for n in ablate_features if n in name_to_i]
    has_book_col = name_to_i["has_book"]
    # Only run the cross-pair pass when the requested column set actually contains
    # those columns — a 19-column legacy checkpoint has no market context and the
    # per-pair inputs it would need (ret_1h) are not in its frames either.
    want_market = all(c in name_to_i for c in MARKET_CONTEXT_COLS)
    market_inputs: Dict[str, pd.DataFrame] = {}

    series_list: List[PairSeries] = []
    pair_i_list: List[int] = []
    t_i_list: List[int] = []
    times_list: List[np.int64] = []
    meta = {
        "pairs": [],
        "n_per_pair": {},
        "horizons_minutes": horizons_minutes,
        "horizon_bars": {str(k): int(v) for k, v in h_bars_map.items()},
        "flat_thresholds": {
            str(h): float(FLAT_THRESHOLD_PER_HORIZON.get(h, FLAT_THRESHOLD))
            for h in horizons_minutes
        },
        "candle_interval": candle_interval,
        "layout": "lazy_index",
        "require_book": bool(require_book),
        "ablated_features": list(ablate_features or []),
        "label_mode": LABEL_MODE,
        "feature_cols": cols,
        "market_context": bool(want_market),
    }

    volnorm_z_by_pair: List[Dict[str, np.ndarray]] = []   # X2: aligned with series_list
    for pair in pairs:
        pair = pair.strip().upper()
        if not pair:
            continue
        frame = build_feature_frame(
            pair, candle_interval, max_rows=max_rows, feature_cols=cols
        )
        if frame.empty or len(frame) < seq_len + max_h + 5:
            meta["n_per_pair"][pair] = 0
            continue

        if want_market:
            market_inputs[pair] = market_context_inputs(frame, candle_interval)

        feats = np.ascontiguousarray(
            frame.drop(columns=["close"]).to_numpy(dtype=np.float32)
        )
        # book presence per bar (before any ablation), for require_book masking
        has_book_bar = feats[:, has_book_col] > 0
        # book-OFF arm: zero the ablated feature columns
        for ci in ablate_idx:
            feats[:, ci] = 0.0
        times_bar = np.fromiter(
            (_ts_to_i64(ts) for ts in frame.index),
            dtype=np.int64,
            count=len(frame),
        )
        label_cols: Dict[str, np.ndarray] = {}
        return_cols: Dict[str, np.ndarray] = {}
        z_cols: Dict[str, np.ndarray] = {}
        for h in horizons_minutes:
            th = FLAT_THRESHOLD_PER_HORIZON.get(h, FLAT_THRESHOLD)
            lab, fwd = make_labels_and_returns(frame["close"], h_bars_map[h], th)
            label_cols[str(h)] = lab.to_numpy(dtype=np.int64)
            # NaN tail (unknown forward) -> 0.0; those bars are excluded by the
            # validity mask below anyway (label == -1), so the value is unused.
            return_cols[str(h)] = fwd.to_numpy(dtype=np.float32)
            np.nan_to_num(return_cols[str(h)], copy=False)
            if LABEL_MODE == "volnorm":
                z_cols[str(h)] = volnorm_z(
                    frame["close"], h_bars_map[h], VN_VOL_WINDOW, VN_MIN_SIGMA
                ).to_numpy(dtype=np.float64)
        if LABEL_MODE == "volnorm":
            volnorm_z_by_pair.append(z_cols)

        # Raw close prices (for momentum + buy-and-hold baselines and P&L sim).
        close_arr = frame["close"].to_numpy(dtype=np.float64)
        del frame

        pi = len(series_list)
        series_list.append(
            PairSeries(
                pair=pair,
                feats=feats,
                labels=label_cols,
                times=times_bar,
                returns=return_cols,
                close=close_arr,
                book_present=has_book_bar.copy(),
            )
        )

        # Vectorized validity: all horizons >= 0
        valid = np.ones(len(feats), dtype=bool)
        valid[:seq_len] = False
        valid[len(feats) - max_h :] = False
        for k in horizon_keys:
            valid &= label_cols[k] >= 0
        if require_book:
            # Require the ENTIRE window [t-seq_len, t) to have book data, so the
            # book features are real across the whole sequence the model sees.
            # rolling-all via cumulative count of "book present".
            csum = np.concatenate([[0], np.cumsum(has_book_bar.astype(np.int64))])
            # count of book-present bars in [t-seq_len, t)  == csum[t]-csum[t-seq_len]
            # (off-by-one fix: the window the model sees is [t-seq_len, t), i.e. the
            # slice feats[t-seq_len:t]; the previous (t-seq_len, t] was shifted +1.)
            t_idx = np.arange(len(feats))
            lo = np.clip(t_idx - seq_len, 0, None)
            window_book = csum[t_idx] - csum[lo]
            valid &= window_book >= seq_len

        idx = np.nonzero(valid)[0]
        n = int(idx.shape[0])
        meta["n_per_pair"][pair] = n
        if n == 0:
            continue
        meta["pairs"].append(pair)
        pair_i_list.append(np.full(n, pi, dtype=np.int32))
        t_i_list.append(idx.astype(np.int32))
        times_list.append(times_bar[idx])

    # --- X2: volatility-normalised training labels, band calibrated across pairs -----
    # k_h is the |z| quantile, pooled over every pair's bars before VN_CALIB_END, at the
    # FIXED label's flat share on the same bars: the recipe's average band, reshaped per
    # pair and per time. The fixed labels are kept as `labels_eval` for selection/eval.
    if LABEL_MODE == "volnorm" and series_list:
        calib_ns = (
            np.int64(pd.Timestamp(VN_CALIB_END, tz="UTC").value) if VN_CALIB_END else None
        )
        vn_report = {}
        for k in horizon_keys:
            absz, is_flat = [], []
            for ser, zc in zip(series_list, volnorm_z_by_pair):
                z = zc[k]
                fixed = ser.labels[k]
                m = np.isfinite(z) & (fixed >= 0)
                if calib_ns is not None:
                    m &= ser.times < calib_ns
                absz.append(np.abs(z[m]))
                is_flat.append(fixed[m] == 1)
            absz = np.concatenate(absz) if absz else np.zeros(0)
            is_flat = np.concatenate(is_flat) if is_flat else np.zeros(0, dtype=bool)
            if absz.size == 0:
                raise SystemExit("volnorm: no calibration bars — check VN_CALIB_END")
            flat_share = float(is_flat.mean())
            k_h = float(np.quantile(absz, flat_share))
            vn_report[k] = {"k": k_h, "flat_share_fixed": flat_share,
                            "n_calib": int(absz.size)}
        for ser, zc in zip(series_list, volnorm_z_by_pair):
            ser.labels_eval = dict(ser.labels)
            new_labels = {}
            for k in horizon_keys:
                fb = pd.Series(ser.labels[k])
                new_labels[k] = labels_from_z(
                    pd.Series(zc[k]), vn_report[k]["k"], fb
                ).to_numpy(dtype=np.int64)
            ser.labels = new_labels
        volnorm_z_by_pair.clear()
        # the flat share the new labels realise on the same calibration bars (a check)
        for k in horizon_keys:
            flats, n = 0, 0
            for ser in series_list:
                m = ser.labels_eval[k] >= 0
                if calib_ns is not None:
                    m &= ser.times < calib_ns
                flats += int((ser.labels[k][m] == 1).sum())
                n += int(m.sum())
            vn_report[k]["flat_share_volnorm"] = flats / max(n, 1)
        meta["volnorm"] = {"vol_window": VN_VOL_WINDOW, "min_sigma": VN_MIN_SIGMA,
                           "calib_end": VN_CALIB_END, "per_horizon": vn_report}
        print(
            "Labels: mode=volnorm vol_window=%d calib_end=%s | "
            % (VN_VOL_WINDOW, VN_CALIB_END or "all")
            + " ".join(
                f"{k}m: k={v['k']:.4f} flat fixed={v['flat_share_fixed']:.4f} "
                f"volnorm={v['flat_share_volnorm']:.4f} n_calib={v['n_calib']:,}"
                for k, v in vn_report.items()
            )
        )

    # --- C12 second pass: cross-pair / market-wide columns -----------------------
    # Runs after every pair's matrix exists because these columns are defined ACROSS
    # pairs (BTC-relative return, beta to BTC, cross-sectional rank and dispersion).
    # Patching the existing float32 matrices in place keeps peak memory where it was:
    # only the two-column `market_inputs` frames are held for the whole loop, not the
    # full feature frames.
    if want_market and market_inputs:
        ctx = apply_market_context(market_inputs, candle_interval=candle_interval)
        ctx_idx = [name_to_i[c] for c in MARKET_CONTEXT_COLS]
        n_filled = 0
        for ser in series_list:
            block = ctx.get(ser.pair)
            if block is None or len(block) != ser.feats.shape[0]:
                # Length mismatch would mean the context was built on a different bar
                # grid than the matrix; writing it would misalign every row. Leave the
                # columns zero (has_market stays 0, so the model reads "missing").
                if block is not None:
                    print(
                        f"  WARNING [market] {ser.pair}: context has {len(block)} rows "
                        f"vs {ser.feats.shape[0]} bars — leaving market columns zeroed."
                    )
                continue
            ser.feats[:, ctx_idx] = block.to_numpy(dtype=np.float32)
            # Re-apply the ablation: it ran inside the per-pair loop, before these
            # columns had values, so an ablated market column would otherwise come
            # back to life here and quietly void the ablation arm.
            for ci in ablate_idx:
                if ci in ctx_idx:
                    ser.feats[:, ci] = 0.0
            n_filled += 1
        live = float(
            np.mean([ser.feats[:, name_to_i["has_market"]].mean() for ser in series_list])
        ) if series_list else 0.0
        print(
            f"  [market] cross-pair context filled for {n_filled}/{len(series_list)} "
            f"pairs; mean has_market={live:.3f} "
            f"(cols: {', '.join(MARKET_CONTEXT_COLS)})"
        )
        market_inputs.clear()

    if not pair_i_list:
        meta["n_samples"] = 0
        return M2IndexBundle(
            series=series_list,
            pair_i=np.zeros((0,), dtype=np.int32),
            t_i=np.zeros((0,), dtype=np.int32),
            times=np.zeros((0,), dtype=np.int64),
            horizon_keys=horizon_keys,
            seq_len=seq_len,
            meta=meta,
        )

    pair_i = np.concatenate(pair_i_list)
    t_i = np.concatenate(t_i_list)
    times = np.concatenate(times_list)
    meta["n_samples"] = int(pair_i.shape[0])
    meta["time_min_ns"] = int(times.min())
    meta["time_max_ns"] = int(times.max())
    return M2IndexBundle(
        series=series_list,
        pair_i=pair_i,
        t_i=t_i,
        times=times,
        horizon_keys=horizon_keys,
        seq_len=seq_len,
        meta=meta,
    )


def time_split_indices(
    times: np.ndarray,
    val_fraction: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return index arrays into the sample list for train / val (global time)."""
    n = times.shape[0]
    if n == 0:
        empty = np.zeros((0,), dtype=np.int64)
        return empty, empty
    order = np.argsort(times, kind="mergesort")
    cut = int(n * (1.0 - val_fraction))
    cut = max(1, min(cut, n - 1)) if n > 1 else n
    return order[:cut].astype(np.int64), order[cut:].astype(np.int64)


def time_split_indices_window(
    times: np.ndarray,
    val_fraction: float = 0.2,
    val_offset: float = 0.0,
    train_fraction: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rolling-origin walk-forward split (global time).

    Carve a contiguous val window of size ``val_fraction`` of the time-ordered
    samples, ending ``val_offset`` (as a fraction of the sample count) from the
    latest sample. Train = samples strictly BEFORE the val window (no leakage;
    future is never used to predict the past). Stepping ``val_offset`` by
    ``val_fraction`` yields non-overlapping trailing folds:

        offset=0.0 -> newest window      (train = all earlier)
        offset=val_fraction -> next older window
        ...

    ``train_fraction`` > 0 makes the train window a FIXED WIDTH — the
    ``train_fraction`` of samples immediately before the val window — so every
    fold trains on the same number of samples ("rolling fixed-width",
    WALKFORWARD_PROTOCOL §1). 0.0 keeps the anchored behaviour (train = all
    earlier samples), under which older folds train on progressively less data
    and a fold score mixes boundary age with training-set size.

    Any samples AFTER the val window (i.e. within ``val_offset`` of the end) are
    dropped for that fold — they are the future relative to this val block.
    """
    n = times.shape[0]
    if n == 0:
        empty = np.zeros((0,), dtype=np.int64)
        return empty, empty
    order = np.argsort(times, kind="mergesort")
    val_hi = int(round(n * (1.0 - val_offset)))
    val_lo = int(round(n * (1.0 - val_offset - val_fraction)))
    val_lo = max(0, min(val_lo, n - 1))
    val_hi = max(val_lo + 1, min(val_hi, n))
    tr_lo = 0
    if train_fraction > 0.0:
        tr_lo = max(0, val_lo - int(round(n * train_fraction)))
    tr_idx = order[tr_lo:val_lo].astype(np.int64)
    va_idx = order[val_lo:val_hi].astype(np.int64)
    return tr_idx, va_idx


def embargo_train_indices(
    times: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    embargo_ns: int,
) -> np.ndarray:
    """Drop train samples whose label window reaches the val window (X5).

    Both splits put train strictly before val, so the only overlap is one-sided: a
    train sample at t is labelled from the close at t + h, which is a val-period price
    when t + h >= the first val time. Keep train samples with t < val_start - embargo_ns,
    embargo_ns being the longest horizon. Val is returned unchanged by the caller.
    """
    if embargo_ns <= 0 or tr_idx.size == 0 or va_idx.size == 0:
        return tr_idx
    val_start = int(times[va_idx].min())
    return tr_idx[times[tr_idx] < val_start - int(embargo_ns)]


def split_at_ns(split_at: str) -> int:
    """SPLIT_AT (ISO-8601; a naive stamp is UTC) -> epoch nanoseconds."""
    ts = pd.Timestamp(split_at)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return int(ts.value)


def split_at_indices(times: np.ndarray, at_ns: int) -> Tuple[np.ndarray, np.ndarray]:
    """Train = samples strictly before `at_ns`, validation = samples at or after it (X28).

    A split by timestamp: unlike the sample-count fraction it cannot cut inside one
    timestamp, and it puts the boundary at the same bar on series with different counts."""
    order = np.argsort(times, kind="mergesort")
    t_sorted = times[order]
    return (
        order[t_sorted < at_ns].astype(np.int64),
        order[t_sorted >= at_ns].astype(np.int64),
    )


def train_window_at_indices(
    times: np.ndarray,
    split_ns: int,
    train_end_ns: int,
    match_ns: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """X29: a split by three timestamps (config.py). Validation = samples at or after
    `split_ns`. Train = samples strictly before `train_end_ns`; with `match_ns`, only the
    newest N of them, N = the number of samples strictly before `match_ns`, the window's
    start rounded DOWN to a whole timestamp — every sample of the start bar is kept, so the
    count is at least N and exceeds it by fewer than one timestamp's samples. Never cuts
    inside a timestamp. Returns (train_idx, val_idx, info); info carries N and the start."""
    if not (train_end_ns <= split_ns):
        raise ValueError("TRAIN_END_AT must be at or before SPLIT_AT")
    if match_ns is not None and not (match_ns < train_end_ns):
        raise ValueError("TRAIN_MATCH_AT must be before TRAIN_END_AT")
    order = np.argsort(times, kind="mergesort")
    t = times[order]
    va = order[t >= split_ns].astype(np.int64)
    n_end = int(np.searchsorted(t, train_end_ns, side="left"))
    lo, n_match = 0, None
    if match_ns is not None:
        n_match = int(np.searchsorted(t, match_ns, side="left"))
        if n_match == 0:
            n_end = 0  # nothing to match: an empty train side, refused by the caller
        elif n_end > n_match:
            lo = int(np.searchsorted(t[:n_end], t[n_end - n_match], side="left"))
    tr = order[lo:n_end].astype(np.int64)
    info = {
        "match_n": n_match,
        "train_start_ns": int(t[lo]) if n_end > lo else None,
        "gap_samples": int(np.searchsorted(t, split_ns, side="left")) - n_end,
    }
    return tr, va, info


def _fmt_ns(ns: int) -> str:
    return pd.Timestamp(int(ns), tz="UTC").strftime("%Y-%m-%d %H:%M")


def build_basket_bundle(
    bundle: M2IndexBundle,
    split_ns: Optional[int] = None,
    min_members: int = BASKET_MIN_MEMBERS,
    name: str = BASKET_NAME,
) -> M2IndexBundle:
    """X28 (NEXT_TRAINING_PLAN §2): the per-pair bundle -> ONE series, the equal-weight basket.

    Call AFTER the per-pair train-only normalisation has been applied to `bundle` in place:
    the basket's value of a column at a bar is the mean of the members' z-scored values.
    The caller then z-scores the basket once more (fit_norm_from_bundle /
    apply_norm_to_bundle on the returned bundle with the basket's own train samples).

    - Member at bar t: a pair with a feature row at t. Fewer than `min_members` members ->
      t is not a basket bar (dropped from the series; counted).
    - Inputs: for every column the same rule, the mean over the members.
    - Forward return per horizon: the mean of the members' own forward returns; the label
      is the unchanged fixed band on it (`labels_from_return`, the per-pair rule). A bar
      where any member lacks a forward return at any horizon is not a sample.
    - A sample is `seq_len` consecutive basket bars before row t, labelled at t — the
      per-pair convention (feats[t - seq_len : t], label at t), so the lazy dataset is reused.
    - `close` is a rebalanced equal-weight index (the cumulated mean of the members' one-bar
      log returns): read by eval's momentum baseline only, in no label and no verdict.

    Prints the one `Basket:` line (members, bars dropped, train / val counts, class shares).
    """
    series = bundle.series
    keys = list(bundle.horizon_keys)
    if not series:
        raise SystemExit("BASKET: no pair series to average")
    if LABEL_MODE != "fixed":
        raise SystemExit(f"BASKET needs LABEL_MODE=fixed (the unchanged band), got {LABEL_MODE!r}")
    if bundle.meta.get("require_book") or bundle.meta.get("ablated_features"):
        raise SystemExit("BASKET is not defined with require_book / ablate_book")
    for ser in series:
        if ser.times.size > 1 and not np.all(np.diff(ser.times) > 0):
            raise SystemExit(f"BASKET: {ser.pair} bar times are not strictly increasing")

    grid = np.unique(np.concatenate([ser.times for ser in series]))
    g, f_dim = int(grid.shape[0]), int(series[0].feats.shape[1])
    fsum = np.zeros((g, f_dim), dtype=np.float64)
    n_mem = np.zeros(g, dtype=np.int32)
    rsum = {k: np.zeros(g, dtype=np.float64) for k in keys}
    lacks = np.zeros(g, dtype=bool)
    lr_sum = np.zeros(g, dtype=np.float64)
    book_sum = np.zeros(g, dtype=np.int32)
    for ser in series:
        pos = np.searchsorted(grid, ser.times)          # exact: grid is the union of the times
        fsum[pos] += ser.feats
        n_mem[pos] += 1
        has_all = np.ones(ser.times.shape[0], dtype=bool)
        for k in keys:
            has_all &= ser.labels[k] >= 0               # -1 <=> no forward return (fixed mode)
            rsum[k][pos] += ser.returns[k].astype(np.float64)
        lacks[pos] |= ~has_all
        if ser.close is not None and ser.close.shape[0] > 1:
            lr = np.zeros(ser.close.shape[0], dtype=np.float64)
            lr[1:] = np.diff(np.log(np.maximum(ser.close, 1e-300)))
            lr_sum[pos] += lr
        if ser.book_present is not None:
            book_sum[pos] += ser.book_present.astype(np.int32)

    keep = n_mem >= int(min_members)
    n_kept = n_mem[keep].astype(np.float64)
    times = grid[keep]
    t_len = int(times.shape[0])
    feats = np.ascontiguousarray((fsum[keep] / n_kept[:, None]).astype(np.float32))
    del fsum
    lacks_k = lacks[keep]
    thresholds = bundle.meta.get("flat_thresholds") or {}
    labels: Dict[str, np.ndarray] = {}
    returns: Dict[str, np.ndarray] = {}
    for k in keys:
        r = rsum[k][keep] / n_kept
        r[lacks_k] = np.nan
        th = float(thresholds.get(k, FLAT_THRESHOLD_PER_HORIZON.get(int(k), FLAT_THRESHOLD)))
        labels[k] = labels_from_return(pd.Series(r), th).to_numpy(dtype=np.int64)
        returns[k] = np.nan_to_num(r).astype(np.float32)
    close = 100.0 * np.exp(np.cumsum(lr_sum[keep] / n_kept))
    basket = PairSeries(
        pair=name,
        feats=feats,
        labels=labels,
        times=times,
        returns=returns,
        close=close,
        book_present=book_sum[keep] == n_mem[keep],
    )

    valid = ~lacks_k
    valid[: bundle.seq_len] = False
    idx = np.nonzero(valid)[0]
    n = int(idx.shape[0])
    s_times = times[idx]
    s_mem = n_mem[keep][idx]

    def _count(m: np.ndarray) -> Dict[int, int]:
        u, c = np.unique(s_mem[m], return_counts=True)
        return {int(a): int(b) for a, b in zip(u, c)}

    first_at = {}
    for level in np.unique(n_mem[keep]):
        first_at[int(level)] = _fmt_ns(times[np.argmax(n_mem[keep] == level)])
    tr_m = s_times < split_ns if split_ns is not None else np.ones(n, dtype=bool)
    va_m = ~tr_m

    def _shares(m: np.ndarray) -> str:
        out = []
        for k in keys:
            y = labels[k][idx[m]]
            c = np.bincount(y, minlength=3).astype(np.float64)
            c = c / max(c.sum(), 1.0)
            out.append(f"{k}m {c[0]:.3f}/{c[1]:.3f}/{c[2]:.3f}")
        return " ".join(out)

    info = {
        "name": name,
        "members": [ser.pair for ser in series],
        "min_members": int(min_members),
        "weighting": "equal",
        "n_bars": t_len,
        "bars_dropped_under_min": int((~keep).sum()),
        "first_bar_with_n_members": first_at,
        "train_samples": int(tr_m.sum()),
        "val_samples": int(va_m.sum()),
        "train_members_per_sample": _count(tr_m),
        "val_members_per_sample": _count(va_m),
        "member_n_per_pair": dict(bundle.meta.get("n_per_pair") or {}),
    }
    print(
        f"Basket: {name} = equal-weight mean of {len(series)} pairs' z-scored columns "
        f"(members >= {min_members}) | bars {t_len:,}, dropped under {min_members}: "
        f"{info['bars_dropped_under_min']:,} | first bar with n members "
        + ", ".join(f"{k}: {v}" for k, v in first_at.items())
        + f" | train samples {info['train_samples']:,} members {info['train_members_per_sample']} "
        f"| val samples {info['val_samples']:,} members {info['val_members_per_sample']} "
        f"| class shares down/flat/up train [{_shares(tr_m)}] val [{_shares(va_m)}]"
    )

    meta = dict(bundle.meta)
    meta["basket"] = info
    meta["n_per_pair"] = {name: n}
    meta["n_samples"] = n
    if n:
        meta["time_min_ns"] = int(s_times.min())
        meta["time_max_ns"] = int(s_times.max())
    return M2IndexBundle(
        series=[basket],
        pair_i=np.zeros(n, dtype=np.int32),
        t_i=idx.astype(np.int32),
        times=s_times.copy(),
        horizon_keys=keys,
        seq_len=bundle.seq_len,
        meta=meta,
    )


# Row-chunk size for streaming norm stats / normalization. Keeps transient
# float64 working memory bounded (~16MB/row at 19 features) instead of
# materializing per-pair or global float64 copies of the whole matrix.
_NORM_STREAM_ROWS = 1_000_000


def fit_norm_from_bundle(
    bundle: M2IndexBundle,
    train_sample_idx: np.ndarray,
) -> Dict[str, dict]:
    """
    Per-pair mean/std from bars that appear in train windows
    (approx: all bars up to last train end-index per pair — cheap and stable).

    Streams in float64 accumulators over row-chunks of the float32 feature
    matrix: O(FEATURE_DIM) working set plus one bounded transient chunk instead
    of float64 copies of every pair plus a concatenated global matrix (which
    OOM'd 16GB train VMs on ~25M bars).
    """
    f_dim = bundle.series[0].feats.shape[1] if bundle.series else 0
    if f_dim == 0:
        return {}

    stats: Dict[str, dict] = {}
    blocks: List[Tuple[str, np.ndarray, int]] = []  # (pair, block, n_rows)
    g_sum = np.zeros(f_dim, dtype=np.float64)
    g_n = 0

    for pi, ser in enumerate(bundle.series):
        mask = bundle.pair_i[train_sample_idx] == pi
        if not np.any(mask):
            continue
        t_ends = bundle.t_i[train_sample_idx[mask]]
        # Include full windows: [min(t_end-seq+1), max(t_end)]
        t_hi = int(t_ends.max()) + 1
        t_lo = max(0, int(t_ends.min()) - bundle.seq_len)
        block = ser.feats[t_lo:t_hi]
        if block.size == 0:
            continue
        n = block.shape[0]
        blocks.append((ser.pair, block, n))

        # Pass 1: per-pair + global mean (float64 accumulation, chunked)
        s = np.zeros(f_dim, dtype=np.float64)
        for lo in range(0, n, _NORM_STREAM_ROWS):
            s += block[lo : lo + _NORM_STREAM_ROWS].sum(axis=0, dtype=np.float64)
        mean = s / n
        stats[ser.pair] = {"mean": mean.astype(np.float32).tolist()}
        g_sum += s
        g_n += n

    if g_n == 0:
        return stats
    g_mean = g_sum / g_n

    # Pass 2: per-pair + global std (mean of squared deviations, ddof=0)
    g_var_sum = np.zeros(f_dim, dtype=np.float64)
    for pair, block, n in blocks:
        mean = np.asarray(stats[pair]["mean"], dtype=np.float64)
        dev_sum = np.zeros(f_dim, dtype=np.float64)
        for lo in range(0, n, _NORM_STREAM_ROWS):
            chunk = block[lo : lo + _NORM_STREAM_ROWS]
            dev = chunk.astype(np.float64) - mean
            dev_sum += (dev * dev).sum(axis=0)
            dg = chunk.astype(np.float64) - g_mean
            g_var_sum += (dg * dg).sum(axis=0)
        std, degen = finalize_train_std(np.sqrt(dev_sum / n), f"train fit[{pair}]")
        stats[pair]["std"] = std.astype(np.float32).tolist()
        if degen:
            stats[pair]["degenerate_cols"] = degen

    g_std, g_degen = finalize_train_std(np.sqrt(g_var_sum / g_n), "train fit[_global]")
    stats["_global"] = {
        "mean": g_mean.astype(np.float32).tolist(),
        "std": g_std.astype(np.float32).tolist(),
    }
    if g_degen:
        stats["_global"]["degenerate_cols"] = g_degen
    return stats


def apply_norm_to_bundle(
    bundle: M2IndexBundle,
    norm_stats: Dict[str, dict],
    report: bool = True,
) -> None:
    """Normalize each pair matrix in-place using checkpoint-style stats.

    `norm_stats` coming from a pre-2026-08-17 checkpoint is sanitized first, so
    loading an old checkpoint for eval no longer multiplies book/trade/OI features
    by 1e6. Values are clipped to +/-NORM_CLIP and the realized max|z| is printed
    per pair — a healthy feature set stays far below the clip.
    """
    norm_stats = sanitize_norm_stats(norm_stats, "loaded norm_stats")
    global_stats = norm_stats.get("_global")
    for ser in bundle.series:
        st = norm_stats.get(ser.pair) or global_stats
        if st is None:
            continue
        mean = np.asarray(st["mean"], dtype=np.float32)
        std = np.asarray(st["std"], dtype=np.float32)
        np.subtract(ser.feats, mean, out=ser.feats)
        np.divide(ser.feats, std, out=ser.feats)
        zero_degenerate(ser.feats, st.get("degenerate_cols"))
        # Report BEFORE clipping — afterwards max|z| can never exceed the clip, so
        # the whole point (surfacing a scaling blowup) would be hidden.
        if report:
            norm_range_report(ser.feats, f"normalized[{ser.pair}]")
        clip_norm(ser.feats)


def labels_for_indices(
    bundle: M2IndexBundle,
    sample_idx: np.ndarray,
    horizon_key: str,
) -> np.ndarray:
    """Gather labels for a set of sample indices (for class weights / balance)."""
    if sample_idx.size == 0:
        return np.zeros((0,), dtype=np.int64)
    out = np.empty(sample_idx.shape[0], dtype=np.int64)
    # group by pair for fewer python loops
    pi_all = bundle.pair_i[sample_idx]
    t_all = bundle.t_i[sample_idx]
    for pi in np.unique(pi_all):
        m = pi_all == pi
        out[m] = bundle.series[int(pi)].labels[horizon_key][t_all[m]]
    return out


def returns_for_indices(
    bundle: M2IndexBundle,
    sample_idx: np.ndarray,
    horizon_key: str,
) -> np.ndarray:
    """
    Gather realized forward returns for a set of sample indices.

    Mirrors labels_for_indices exactly (same grouping, same ordering), but reads
    ser.returns instead of ser.labels. Used by the magnitude-weighted directional
    loss (C3) to compute the per-pair mean |r| it normalizes against, which has to
    be measured on the TRAIN window only.
    """
    if sample_idx.size == 0:
        return np.zeros((0,), dtype=np.float64)
    out = np.empty(sample_idx.shape[0], dtype=np.float64)
    pi_all = bundle.pair_i[sample_idx]
    t_all = bundle.t_i[sample_idx]
    for pi in np.unique(pi_all):
        m = pi_all == pi
        out[m] = bundle.series[int(pi)].returns[horizon_key][t_all[m]]
    return out


def pair_ids_for_indices(bundle: M2IndexBundle, sample_idx: np.ndarray) -> np.ndarray:
    names = np.array([s.pair for s in bundle.series], dtype=object)
    return names[bundle.pair_i[sample_idx]]


def class_balance(y: np.ndarray) -> Dict[str, float]:
    counts = np.bincount(y, minlength=3).astype(np.float64)
    total = max(counts.sum(), 1.0)
    return {
        "down": float(counts[0] / total),
        "flat": float(counts[1] / total),
        "up": float(counts[2] / total),
        "n": int(counts.sum()),
    }


def time_split(X, y, val_fraction: float = 0.2):
    """Legacy sequential cut (assumes X already time-ordered as stored)."""
    n = len(y) if not isinstance(y, dict) else X.shape[0]
    if n == 0:
        if isinstance(y, dict):
            return X, y, X, y
        return X, y, X, y
    cut = int(n * (1.0 - val_fraction))
    cut = max(1, min(cut, n - 1)) if n > 1 else n
    if isinstance(y, dict):
        return (
            X[:cut],
            {k: v[:cut] for k, v in y.items()},
            X[cut:],
            {k: v[cut:] for k, v in y.items()},
        )
    return X[:cut], y[:cut], X[cut:], y[cut:]


# Back-compat aliases used by older imports
def build_multi_horizon_arrays(*args, **kwargs):
    """Deprecated heavy path — builds full X (OOM risk). Prefer build_m2_index_bundle."""
    bundle = build_m2_index_bundle(*args, **kwargs)
    n = bundle.n_samples
    if n == 0:
        empty_y = {k: np.zeros((0,), dtype=np.int64) for k in bundle.horizon_keys}
        return (
            np.zeros((0, bundle.seq_len, FEATURE_DIM_EFFECTIVE), dtype=np.float32),
            empty_y,
            bundle.times,
            np.zeros((0,), dtype=object),
            bundle.meta,
        )
    # Only for small debug sets
    if n > 100_000:
        raise MemoryError(
            f"build_multi_horizon_arrays refused N={n}; use build_m2_index_bundle / LazyMultiHorizonDataset"
        )
    xs = []
    ys = {k: [] for k in bundle.horizon_keys}
    pairs = []
    for i in range(n):
        pi = int(bundle.pair_i[i])
        t = int(bundle.t_i[i])
        ser = bundle.series[pi]
        xs.append(ser.feats[t - bundle.seq_len : t])
        for k in bundle.horizon_keys:
            ys[k].append(int(ser.labels[k][t]))
        pairs.append(ser.pair)
    X = np.stack(xs, axis=0)
    y_dict = {k: np.asarray(v, dtype=np.int64) for k, v in ys.items()}
    return X, y_dict, bundle.times.copy(), np.asarray(pairs, dtype=object), bundle.meta


def time_split_global(X, y_dict, times, pair_ids, val_fraction: float = 0.2):
    """Legacy full-array split."""
    n = X.shape[0]
    if n == 0:
        empty_y = {k: v[:0] for k, v in y_dict.items()}
        empty_t = times[:0]
        empty_p = pair_ids[:0]
        return X, empty_y, empty_t, empty_p, X, empty_y, empty_t, empty_p
    order = np.argsort(times, kind="mergesort")
    X = X[order]
    times = times[order]
    pair_ids = pair_ids[order]
    y_dict = {k: v[order] for k, v in y_dict.items()}
    cut = int(n * (1.0 - val_fraction))
    cut = max(1, min(cut, n - 1)) if n > 1 else n
    return (
        X[:cut],
        {k: v[:cut] for k, v in y_dict.items()},
        times[:cut],
        pair_ids[:cut],
        X[cut:],
        {k: v[cut:] for k, v in y_dict.items()},
        times[cut:],
        pair_ids[cut:],
    )


def fit_feature_norm(X, pair_ids, pairs):
    """Legacy fit on materialized X."""
    stats: Dict[str, dict] = {}
    flat_all = []
    for pair in pairs:
        mask = pair_ids == pair
        if not np.any(mask):
            continue
        flat = X[mask].reshape(-1, X.shape[-1]).astype(np.float64)
        flat_all.append(flat)
        mean = flat.mean(axis=0)
        std = flat.std(axis=0) + 1e-6
        stats[pair] = {
            "mean": mean.astype(np.float32).tolist(),
            "std": std.astype(np.float32).tolist(),
        }
    if flat_all:
        g = np.concatenate(flat_all, axis=0)
        stats["_global"] = {
            "mean": g.mean(axis=0).astype(np.float32).tolist(),
            "std": (g.std(axis=0) + 1e-6).astype(np.float32).tolist(),
        }
    return stats


class SequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class MultiHorizonDataset(Dataset):
    """Materialized windows (small sets / tests only)."""

    def __init__(
        self,
        X: np.ndarray,
        y_dict: Dict[str, np.ndarray],
        horizon_keys: List[str],
        pair_ids: Optional[np.ndarray] = None,
    ):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.horizon_keys = horizon_keys
        self.y = {k: torch.from_numpy(y_dict[k]) for k in horizon_keys}
        self.pair_ids = pair_ids

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], {k: self.y[k][idx] for k in self.horizon_keys}


class LazyMultiHorizonDataset(Dataset):
    """
    Windows sliced from per-pair matrices at __getitem__ time.
    Peak RAM ≈ sum(T_pair * F) + index arrays (~tens of MB for months of 1m data).
    """

    def __init__(
        self,
        bundle: M2IndexBundle,
        sample_idx: np.ndarray,
        horizon_keys: Optional[Sequence[str]] = None,
        label_set: str = "train",
    ):
        self.bundle = bundle
        self.sample_idx = np.asarray(sample_idx, dtype=np.int64)
        self.horizon_keys = list(horizon_keys or bundle.horizon_keys)
        self.seq_len = bundle.seq_len
        # "train" -> PairSeries.labels (the training target); "eval" -> labels_eval, the
        # fixed labels under LABEL_MODE=volnorm (X2), identical to labels otherwise.
        if label_set not in ("train", "eval"):
            raise ValueError(f"label_set must be 'train' or 'eval', got {label_set!r}")
        self.label_set = label_set

    def __len__(self):
        return int(self.sample_idx.shape[0])

    def __getitem__(self, i: int):
        j = int(self.sample_idx[i])
        pi = int(self.bundle.pair_i[j])
        t = int(self.bundle.t_i[j])
        ser = self.bundle.series[pi]
        # copy so DataLoader collation owns the buffer
        x = np.array(ser.feats[t - self.seq_len : t], dtype=np.float32, copy=True)
        labels = (
            ser.labels_eval
            if self.label_set == "eval" and ser.labels_eval is not None
            else ser.labels
        )
        y = {
            k: torch.tensor(int(labels[k][t]), dtype=torch.long)
            for k in self.horizon_keys
        }
        # Raw forward-return target for the quantile head, under reserved "ret_<h>"
        # keys. Loss/acc code iterates the bare horizon keys and ignores these; the
        # quantile loss reads them explicitly. collate stacks them generically.
        for k in self.horizon_keys:
            y[f"ret_{k}"] = torch.tensor(float(ser.returns[k][t]), dtype=torch.float32)
        # Pair index (into bundle.series order) under the reserved "__pair_idx" key,
        # so the optional per-pair embedding can look it up. Loss/acc code iterates
        # the bare horizon keys and ignores it; collate stacks it generically.
        y["__pair_idx"] = torch.tensor(pi, dtype=torch.long)
        return torch.from_numpy(x), y
