#!/usr/bin/env python3
"""M2 training: shared encoder + multi-horizon heads + gated checkpoint."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as torch_mp
import torch.nn as nn
from torch.utils.data import DataLoader

# DataLoader workers share sampled tensors with the main process. PyTorch's
# default 'file_descriptor' strategy consumes one FD per shared tensor; with a
# large val set (100k+ windows) and persistent_workers, this exhausts the
# process FD limit ("RuntimeError: Too many open files"). 'file_system' uses
# named shm files instead of per-tensor FDs, so it does not scale with N.
try:
    torch_mp.set_sharing_strategy("file_system")
except (RuntimeError, ValueError):  # e.g. platform without file_system strategy
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    AVG_WEIGHTS,
    BATCH_SIZE,
    CAL_PENALTY_WEIGHT,
    CAL_TARGET,
    CAL_TOL,
    CKPT_GATE_THRESHOLD,
    CLS_LABEL_SMOOTHING,
    CLS_WEIGHT_CLIP,
    CLS_WEIGHT_MODE,
    BASKET,
    BASKET_MIN_MEMBERS,
    BASKET_NAME,
    COL_DROPOUT_P,
    DIR_LOSS_WEIGHT,
    DIR_MAG_WEIGHT,
    DIR_MAG_WEIGHT_CLIP,
    DIR_MAG_WEIGHT_POWER,
    DIRECTIONAL_HEAD,
    EARLY_STOP_PATIENCE,
    EPOCHS,
    FEATURE_DIM,
    HIDDEN_SIZE,
    DROPOUT,
    NUM_LAYERS,
    NUM_WORKERS,
    PAIR_EMBED_DIM,
    PREFETCH_FACTOR,
    HORIZONS_MINUTES,
    LR,
    MIN_GATED_FOR_CKPT,
    MODEL_DIR,
    OUTPUT_DIR,
    PAIRS,
    PRIMARY_HORIZON,
    QUANTILE_HEAD,
    QUANTILE_LEVELS,
    QUANTILE_LOSS_WEIGHT,
    SEL_COVERAGE,
    SEL_COST_BPS,
    SEL_NET_SCALE,
    SEL_NET_WEIGHT,
    SEED,
    SEQ_LEN,
    SPLIT_AT,
    SPLIT_EMBARGO,
    TRAIN_END_AT,
    TRAIN_MATCH_AT,
    TRAIN_FRACTION,
    VAL_FRACTION,
    VAL_OFFSET,
    WEIGHT_DECAY,
)
from data.dataset import BAR_MINUTES_BY_INTERVAL, embargo_train_indices
from data.dataset import build_basket_bundle, split_at_indices, split_at_ns, train_window_at_indices
from data.dataset import (
    LazyMultiHorizonDataset,
    apply_norm_to_bundle,
    build_m2_index_bundle,
    class_balance,
    fit_norm_from_bundle,
    labels_for_indices,
    pair_ids_for_indices,
    returns_for_indices,
    time_split_indices,
    time_split_indices_window,
)
from data.db import load_whitelist_pairs, table_counts
from data.features import (
    ACTIVE_FEATURE_GROUPS,
    BOOK_FEATURES,
    FEATURE_COLS,
    FEATURE_DIM_EFFECTIVE,
)
from gate import (
    dir_logits_to_three_class,
    fixed_coverage_metrics,
    fixed_coverage_net_return,
    gate_metrics,
)
from models.multi_horizon import SharedEncoderMultiHead, StepMean, column_dropout


def parse_args():
    p = argparse.ArgumentParser(description="FluxTrader M2 multi-horizon train")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--seq-len", type=int, default=SEQ_LEN)
    p.add_argument(
        "--pairs",
        type=str,
        default="",
        help="Comma-separated pairs. Default: UI whitelist from DB, else config majors.",
    )
    p.add_argument(
        "--horizons",
        type=str,
        default=",".join(str(h) for h in HORIZONS_MINUTES),
        help="Comma-separated horizon minutes, e.g. 5,30,60",
    )
    p.add_argument(
        "--primary",
        type=int,
        default=PRIMARY_HORIZON,
        help="Horizon used for best-ckpt selection",
    )
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    p.add_argument("--patience", type=int, default=EARLY_STOP_PATIENCE)
    p.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="RNG seed for init/dropout/shuffle (config.SEED). Sweep it for error bars.",
    )
    p.add_argument(
        "--ckpt-gate",
        type=float,
        default=CKPT_GATE_THRESHOLD,
        help="Directional gate threshold for checkpoint score",
    )
    p.add_argument(
        "--num-workers",
        type=int,
        default=NUM_WORKERS,
        help="DataLoader workers (0 = main process only, lowest RAM; >1 parallelizes window slicing)",
    )
    p.add_argument(
        "--prefetch-factor",
        type=int,
        default=PREFETCH_FACTOR,
        help="Batches prefetched ahead per DataLoader worker",
    )
    p.add_argument(
        "--require-book",
        action="store_true",
        help="Dense-window run: only use samples whose full window has book data (has_book==1).",
    )
    p.add_argument(
        "--ablate-book",
        action="store_true",
        help="Zero all microstructure (book/trade/OI) features — the book-OFF arm of the ablation.",
    )
    p.add_argument(
        "--val-frac",
        type=float,
        default=None,
        help="Val window size as a fraction of time-ordered samples (default: VAL_FRACTION).",
    )
    p.add_argument(
        "--val-offset",
        type=float,
        default=None,
        help=(
            "Walk-forward: end the val window this fraction of samples from the "
            "latest sample; train = samples strictly before the val window. "
            "0.0 = newest window (== trailing split). Step by --val-frac for "
            "non-overlapping rolling-origin folds. Default: VAL_OFFSET."
        ),
    )
    p.add_argument(
        "--train-frac",
        type=float,
        default=None,
        help=(
            "Walk-forward: a FIXED-WIDTH train window, this fraction of samples "
            "immediately before the val window (rolling fixed-width folds). "
            "0.0 = anchored (train on everything earlier). Default: TRAIN_FRACTION."
        ),
    )
    return p.parse_args()


def seed_everything(seed: int) -> None:
    """
    Seed every RNG the training path draws from: python `random`, numpy, torch CPU
    and all CUDA devices. DataLoader workers derive their seeds from the torch base
    seed, so shuffle order is fixed too. See config.SEED for why this exists.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def multi_loss(logits_dict, y_dict, crits, horizon_keys):
    loss = 0.0
    for h in horizon_keys:
        loss = loss + crits[h](logits_dict[h], y_dict[h])
    return loss / len(horizon_keys)


class DirMagWeighter:
    """
    C3 — per-sample magnitude weights for the auxiliary directional loss.

    w_i = clip( (|r_i| / mean_train|r| for this (pair, horizon))^POWER, 0, CLIP ) / scale_h

    Two normalizations, both load-bearing:

    * **Per (pair, horizon) mean.** 1000PEPE's typical 4h move is several times
      BTC's, and a 24h move is an order of magnitude larger than a 1h one. Dividing
      by the cell's own train-window mean makes the weight a statement about "big
      FOR THIS pair at THIS horizon" instead of silently reweighting the pair mix
      and the horizon mix (trap §0.5.8).
    * **scale_h.** After the power and the clip, the mean weight is no longer 1, so
      the effective DIR_LOSS_WEIGHT would drift and the printed loss would not be
      comparable to an unweighted run. scale_h is the train-set mean of the clipped
      weight, so E[w] == 1 exactly on the training distribution.

    Both are measured on the TRAIN indices only and on directional bars only
    (label != flat), because those are the only bars the directional loss sees.
    """

    def __init__(self, bundle, tr_idx, horizon_keys, dir_class_w, device):
        self.crits_none = {}
        self.class_w = {}
        self.pair_mean = {}
        self.scale = {}
        self.clip = float(DIR_MAG_WEIGHT_CLIP)
        self.power = float(DIR_MAG_WEIGHT_POWER)
        self.summary = {}

        n_pairs = len(bundle.series)
        for h in horizon_keys:
            w_t = torch.tensor(dir_class_w[h], dtype=torch.float32, device=device)
            self.class_w[h] = w_t
            self.crits_none[h] = nn.CrossEntropyLoss(weight=w_t, reduction="none")

            y_tr = labels_for_indices(bundle, tr_idx, h)
            r_tr = np.abs(returns_for_indices(bundle, tr_idx, h))
            pi_tr = bundle.pair_i[tr_idx]
            moved = y_tr != 1
            r_m, pi_m = r_tr[moved], pi_tr[moved]

            # Per-pair mean |r| on moved train bars. A pair with no moved bars (or
            # a degenerate all-zero return column) falls back to the global mean so
            # it cannot divide by ~0 and manufacture a huge weight — §0.5.5, the
            # "additive epsilons are not floors" lesson, applied to a divisor.
            global_mean = float(r_m.mean()) if r_m.size else 0.0
            means = np.full(n_pairs, global_mean, dtype=np.float64)
            if r_m.size:
                sums = np.bincount(pi_m, weights=r_m, minlength=n_pairs)
                cnts = np.bincount(pi_m, minlength=n_pairs)
                ok = cnts > 0
                means[ok] = sums[ok] / cnts[ok]
            floor = max(global_mean * 1e-3, 1e-12)
            means = np.maximum(means, floor)
            self.pair_mean[h] = torch.tensor(means, dtype=torch.float32, device=device)

            # scale_h: mean of the clipped weight over the train moved bars.
            if r_m.size:
                w_raw = np.clip((r_m / means[pi_m]) ** self.power, 0.0, self.clip)
                scale = float(w_raw.mean())
                frac_clipped = float((w_raw >= self.clip - 1e-9).mean())
            else:
                scale, frac_clipped = 1.0, 0.0
            self.scale[h] = max(scale, 1e-9)
            self.summary[h] = {
                "n_moved": int(r_m.size),
                "mean_abs_ret_bps": global_mean * 1e4,
                "scale": self.scale[h],
                "frac_at_clip": frac_clipped,
            }

    def weights(self, h, ret, pair_idx):
        m = self.pair_mean[h][pair_idx]
        w = (ret.abs() / m).pow(self.power).clamp(max=self.clip)
        return w / self.scale[h]


def directional_loss(
    dir_logits_dict,
    y_dict,
    dir_crits,
    horizon_keys,
    mag=None,
    pair_idx=None,
):
    """
    Binary up/down CE per horizon, computed ONLY on bars that actually moved
    (true label != flat). Bars where nothing moved contribute no gradient, so
    this head learns a clean up-vs-down boundary undiluted by the flat mass.
    Averaged over horizons.

    `mag` (C3, optional) is a DirMagWeighter. When supplied, each moved bar's CE
    is additionally weighted by its normalized |forward return|, so being right on
    a large move counts for more than being right on a small one — the failure the
    cost arithmetic in the plan's §7 describes. `pair_idx` is required with it,
    because the normalization is per (pair, horizon).

    With `mag=None` this is byte-identical to the pre-C3 path: the weighted-mean
    reduction below reduces exactly to nn.CrossEntropyLoss(weight=dw)'s default
    `sum(w_y * ce) / sum(w_y)` when every sample weight is 1.
    """
    total = 0.0
    n_h = 0
    for h in horizon_keys:
        y = y_dict[h]
        move = y != 1  # directional bars only
        if move.sum() == 0:
            continue
        # map 3-class {0=down,2=up} -> 2-class {0=down,1=up}
        y_dir = (y[move] == 2).long()
        if mag is None:
            total = total + dir_crits[h](dir_logits_dict[h][move], y_dir)
        else:
            # dir_crits_none[h] already returns cw[y_i] * ce_i (PyTorch applies the
            # class weight inside reduction='none'), so the denominator needs the
            # same class weights to keep the reduction a weighted MEAN.
            per = mag.crits_none[h](dir_logits_dict[h][move], y_dir)
            cw = mag.class_w[h][y_dir]
            w = mag.weights(h, y_dict[f"ret_{h}"][move], pair_idx[move])
            denom = (cw * w).sum().clamp_min(1e-12)
            total = total + (per * w).sum() / denom
        n_h += 1
    if n_h == 0:
        return None
    return total / n_h


def quantile_loss(quant_dict, y_dict, horizon_keys, levels):
    """
    Pinball (quantile) loss on the raw forward return per horizon.

    quant_dict[h]: [B, n_q] predicted quantiles (sorted).
    y_dict["ret_<h>"]: [B] realized forward return.
    Averaged over horizons and quantile levels. All bars contribute (unlike the
    directional head) since a forward return exists for every valid sample.
    """
    lv = torch.tensor(levels, dtype=torch.float32, device=quant_dict[horizon_keys[0]].device)
    total = 0.0
    for h in horizon_keys:
        target = y_dict[f"ret_{h}"].unsqueeze(1)  # [B, 1]
        pred = quant_dict[h]  # [B, n_q]
        err = target - pred  # [B, n_q]
        # pinball: max(q*err, (q-1)*err)
        loss_h = torch.maximum(lv * err, (lv - 1.0) * err)
        total = total + loss_h.mean()
    return total / len(horizon_keys)


def multi_acc(logits_dict, y_dict, horizon_keys):
    accs = {}
    for h in horizon_keys:
        pred = logits_dict[h].argmax(dim=1)
        accs[h] = (pred == y_dict[h]).float().mean().item()
    return accs


def collate_mh(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    keys = batch[0][1].keys()
    ys = {k: torch.stack([b[1][k] for b in batch], dim=0) for k in keys}
    return xs, ys


def _ns_to_iso(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def collect_primary_logits(model, loader, primary_key, device):
    logits_all, y_all = [], []
    model.eval()
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            pair_idx = yb.get("__pair_idx")
            if pair_idx is not None:
                pair_idx = pair_idx.to(device)
            out = model(xb, pair_idx)
            logits_all.append(out[primary_key].cpu())
            y_all.append(yb[primary_key].cpu())
    if not logits_all:
        return None, None
    return torch.cat(logits_all, dim=0), torch.cat(y_all, dim=0)


def checkpoint_score(
    logits: torch.Tensor,
    y: torch.Tensor,
    gate: float,
    min_gated: int,
    sel_coverage: float = SEL_COVERAGE,
    fwd_ret: torch.Tensor | None = None,
    net_weight: float = 0.0,
    cost: float = 0.0,
    net_scale: float = SEL_NET_SCALE,
) -> tuple[float, dict]:
    """
    Rank checkpoints by directional edge at a FIXED coverage (top-`sel_coverage`
    fraction of bars by confidence), using the Wilson lower bound of dir_acc so a
    lucky tiny sample cannot win. This replaces the old raw-dir_acc-at-threshold
    score, which selected on ~200 noisy samples.

    Cost-aware blend (when `net_weight`>0 and `fwd_ret` is given): mix in the mean
    NET return per gated trade at the same coverage, after a round-trip `cost`,
    squashed to a comparable [0,1] scale. This makes selection prefer models whose
    confident trades actually pay after cost — not just high hit-rate on tiny
    moves (see docs/NEXT_TRAINING_PLAN.md "cost-aware selection").
        sel = (1 - net_weight) * edge_lb_score + net_weight * net_score
    net_weight=0 → identical to the legacy hit-rate-only behavior.

    The threshold-based gate_metrics are still computed and returned for logging /
    checkpoint meta, but no longer drive selection.
    """
    fc = fixed_coverage_metrics(logits, y, sel_coverage)
    m = gate_metrics(logits, y, gate, mode="directional")
    m["fixed_coverage"] = fc

    n_dir = int(fc.get("n_true_directional_gated") or 0)
    lb = float(fc.get("dir_acc_wilson_lb") or 0.0)
    if n_dir < min_gated:
        # Not enough directional trades at target coverage to trust the edge.
        edge_score = lb * (n_dir / max(min_gated, 1))
    else:
        edge_score = lb

    if net_weight > 0.0 and fwd_ret is not None:
        nr = fixed_coverage_net_return(logits, fwd_ret, sel_coverage, cost)
        m["fixed_coverage_net"] = nr
        net_per_trade = float(nr.get("net_per_trade") or 0.0)
        # Map net-return-per-trade into a (0,1) score comparable with edge_lb.
        #
        # The old mapping was `clip(0.5 + net/scale, 0, 1)`. On this task NO model
        # clears the 14bps cost at cov0.05, so net_per_trade is ~-14bps every epoch
        # and the clip pinned net_score at 0.0 for the whole run (see R1: net_sc=0.000
        # every epoch). A dead floor carries no ranking signal — cost-aware selection
        # silently degenerated to `0.5*edge_lb`.
        #
        # Use a smooth logistic squash centered at 0 instead: it stays strictly
        # monotonic in net_per_trade across the entire negative region, so the LESS
        # unprofitable epoch always scores higher. `scale` is the return width (in
        # fraction) that spans most of the (0,1) range. net=0 → 0.5; net=+scale →
        # ~0.88; net=-scale → ~0.12. Never saturates to exactly 0/1, so gradient in
        # the ranking is preserved even when every epoch loses to cost.
        scale = net_scale if net_scale > 0 else 0.002
        net_score = 1.0 / (1.0 + math.exp(-2.0 * net_per_trade / scale))
        # Same small-sample down-weight as the edge term.
        if n_dir < min_gated:
            net_score = net_score * (n_dir / max(min_gated, 1))
        score = (1.0 - net_weight) * edge_score + net_weight * net_score
        m["edge_score"] = edge_score
        m["net_score"] = net_score
    else:
        score = edge_score
    return score, m


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    # On CPU, pin BLAS/intra-op threads to all vCPUs (env OMP_NUM_THREADS if set).
    if device.type == "cpu":
        n_threads = int(os.environ.get("OMP_NUM_THREADS", "0") or 0)
        if n_threads > 0:
            torch.set_num_threads(n_threads)
        print(f"torch CPU threads: {torch.get_num_threads()}")
    horizons = [int(x) for x in args.horizons.split(",") if x.strip()]
    horizon_keys = [str(h) for h in horizons]
    primary_key = str(args.primary)
    if primary_key not in horizon_keys:
        fallback = horizon_keys[min(1, len(horizon_keys) - 1)]
        print(
            f"WARNING: requested primary={args.primary} not in horizons "
            f"{horizon_keys} → falling back to {fallback}. "
            f"(If you passed TRAIN_PRIMARY, add the horizon to --horizons.)"
        )
        primary_key = fallback

    print("FluxTrader M2 Training (shared encoder + multi-head, lazy windows)")
    print("=" * 50)
    print(f"PyTorch {torch.__version__} | device={device}")
    print(f"Horizons (min): {horizons} | primary={primary_key}m | seq_len={args.seq_len}")
    print(f"lr={args.lr} wd={args.weight_decay} patience={args.patience} ckpt_gate={args.ckpt_gate}")
    print(f"seed={args.seed} (init/dropout/shuffle; sweep SEED for run-to-run error bars)")
    print(f"hidden_size={HIDDEN_SIZE} num_layers={NUM_LAYERS} dropout={DROPOUT}")
    if SEL_NET_WEIGHT > 0:
        print(
            f"Cost-aware selection: net_weight={SEL_NET_WEIGHT} "
            f"cost={SEL_COST_BPS}bps scale={SEL_NET_SCALE} (sel_cov={SEL_COVERAGE})"
        )
    else:
        print("Cost-aware selection: off (hit-rate-only edge_lb score)")

    print("\nDB table counts:")
    try:
        for k, v in table_counts().items():
            print(f"  {k}: {v}")
    except Exception as e:
        print(f"  DB error: {e}")
        sys.exit(1)

    if args.pairs.strip():
        pairs = [p.strip().upper() for p in args.pairs.split(",") if p.strip()]
    else:
        pairs = load_whitelist_pairs(fallback=PAIRS)
        if not pairs:
            pairs = list(PAIRS)
    print(f"Training pairs: {pairs}")
    print(
        f"Feature groups: {','.join(ACTIVE_FEATURE_GROUPS)} "
        f"-> {FEATURE_DIM_EFFECTIVE} columns ({', '.join(FEATURE_COLS)})"
    )

    ablate = list(BOOK_FEATURES) if args.ablate_book else None
    if args.require_book or args.ablate_book:
        print(
            f"Dense-window ablation: require_book={args.require_book} "
            f"ablate_book={args.ablate_book}"
            + (f" (zeroing {len(ablate)} book features)" if ablate else "")
        )
    bundle = build_m2_index_bundle(
        pairs=pairs,
        seq_len=args.seq_len,
        horizons_minutes=horizons,
        require_book=args.require_book,
        ablate_features=ablate,
    )
    meta = bundle.meta
    print(f"\nSamples: {meta.get('n_samples', 0)} | per pair: {meta.get('n_per_pair')}")
    print(f"Flat thresholds: {meta.get('flat_thresholds')}")
    feat_mb = sum(s.feats.nbytes for s in bundle.series) / (1024 * 1024)
    print(f"Feature matrices in RAM: {feat_mb:.1f} MiB (lazy windows — not full N×seq×F)")

    # X28 (NEXT_TRAINING_PLAN §2): the market-level series. The per-pair matrices are
    # z-scored with their own train-only statistics (train = bars before SPLIT_AT), then
    # averaged across the members into ONE series; from here on `bundle` is that series and
    # the code below (split, class balance, norm fit, loaders) runs on it unchanged — the
    # basket's own train-only z-score is the ordinary fit/apply further down.
    basket_split_ns = None
    member_norm_stats = None
    if BASKET:
        if not SPLIT_AT:
            sys.exit("BASKET=1 needs SPLIT_AT (ISO-8601 UTC): the 80/20 sample-count split "
                     "would move the boundary off the control's (NEXT_TRAINING_PLAN §2 X28).")
        if args.require_book or args.ablate_book or SPLIT_EMBARGO or VAL_OFFSET or TRAIN_FRACTION \
                or args.val_offset or args.train_frac:
            sys.exit("BASKET=1 is registered without require_book / ablate_book / SPLIT_EMBARGO / "
                     "fold variables (NEXT_TRAINING_PLAN §2 X28).")
        basket_split_ns = split_at_ns(SPLIT_AT)
        pp_tr_idx, _pp_va_idx = split_at_indices(bundle.times, basket_split_ns)
        if pp_tr_idx.shape[0] == 0 or _pp_va_idx.shape[0] == 0:
            sys.exit(f"SPLIT_AT={SPLIT_AT} leaves an empty side on the per-pair samples.")
        print(f"Basket members: per-pair train-only z-score on bars before SPLIT_AT={SPLIT_AT} "
              f"(per-pair train={pp_tr_idx.shape[0]} val={_pp_va_idx.shape[0]})")
        member_norm_stats = fit_norm_from_bundle(bundle, pp_tr_idx)
        apply_norm_to_bundle(bundle, member_norm_stats)
        bundle = build_basket_bundle(bundle, basket_split_ns, BASKET_MIN_MEMBERS, BASKET_NAME)
        meta = bundle.meta
        meta["basket"]["member_norm_stats"] = member_norm_stats
        meta["split_at"] = SPLIT_AT
        meta["split_at_ns"] = int(basket_split_ns)
    elif SPLIT_AT and not TRAIN_END_AT:
        sys.exit("SPLIT_AT is honoured only with BASKET=1 (X28) or with TRAIN_END_AT (X29); "
                 "unset it or set one of them.")
    else:
        meta["basket"] = None
        meta["split_at"] = SPLIT_AT or None
    # X29 (NEXT_TRAINING_PLAN §2): the three-timestamp split. Refusals first, before any
    # index is built — a half-set or mixed configuration must not train.
    window_at = bool(TRAIN_END_AT or TRAIN_MATCH_AT)
    if window_at:
        if BASKET:
            sys.exit("TRAIN_END_AT / TRAIN_MATCH_AT are not registered with BASKET=1 "
                     "(NEXT_TRAINING_PLAN §2 X29).")
        if not SPLIT_AT or not TRAIN_END_AT:
            sys.exit("the train_window_at split needs SPLIT_AT and TRAIN_END_AT "
                     "(TRAIN_MATCH_AT is optional) — NEXT_TRAINING_PLAN §2 X29.")
        if SPLIT_EMBARGO or VAL_OFFSET or TRAIN_FRACTION or args.val_offset or args.train_frac:
            sys.exit("the train_window_at split is registered without SPLIT_EMBARGO or fold "
                     "variables (NEXT_TRAINING_PLAN §2 X29).")

    n = bundle.n_samples
    if n < 50:
        print("Not enough samples (need ~50+). Collect more data, then re-run.")
        if n < 10:
            sys.exit(2)

    val_frac = args.val_frac if args.val_frac is not None else VAL_FRACTION
    val_offset = args.val_offset if args.val_offset is not None else VAL_OFFSET
    train_frac = args.train_frac if args.train_frac is not None else TRAIN_FRACTION
    if val_offset < 0.0 or val_offset + val_frac > 1.0:
        # time_split_indices_window clamps silently, which would train on an
        # empty or truncated set without failing. Refuse instead.
        sys.exit(
            f"val_offset={val_offset} + val_frac={val_frac} must lie in [0, 1]; "
            "the fold would leave no training samples."
        )
    if train_frac < 0.0 or (train_frac > 0.0 and val_offset + val_frac + train_frac > 1.0 + 1e-9):
        # A fixed-width window that runs off the start of history would be silently
        # shorter than every other fold — the confound the window exists to remove.
        sys.exit(
            f"train_frac={train_frac} + val_frac={val_frac} + val_offset={val_offset} "
            "exceeds 1; this fold's train window would be truncated by the start of history."
        )
    if BASKET:
        tr_idx, va_idx = split_at_indices(bundle.times, basket_split_ns)
        split_kind = "split_at"
        if tr_idx.shape[0] == 0 or va_idx.shape[0] == 0:
            sys.exit(f"SPLIT_AT={SPLIT_AT} leaves an empty side on the basket samples.")
    elif window_at:
        try:
            tr_idx, va_idx, window_info = train_window_at_indices(
                bundle.times, split_at_ns(SPLIT_AT), split_at_ns(TRAIN_END_AT),
                split_at_ns(TRAIN_MATCH_AT) if TRAIN_MATCH_AT else None,
            )
        except ValueError as e:
            sys.exit(f"{e} (SPLIT_AT={SPLIT_AT} TRAIN_END_AT={TRAIN_END_AT} "
                     f"TRAIN_MATCH_AT={TRAIN_MATCH_AT or '-'}).")
        split_kind = "train_window_at"
        if tr_idx.shape[0] == 0 or va_idx.shape[0] == 0:
            sys.exit(f"SPLIT_AT={SPLIT_AT} TRAIN_END_AT={TRAIN_END_AT} "
                     f"TRAIN_MATCH_AT={TRAIN_MATCH_AT or '-'} leaves an empty side.")
    elif val_offset > 0.0 or train_frac > 0.0:
        tr_idx, va_idx = time_split_indices_window(
            bundle.times, val_frac, val_offset, train_frac
        )
        split_kind = "walkforward_window"
    else:
        tr_idx, va_idx = time_split_indices(bundle.times, val_frac)
        split_kind = "global_time"
    embargo_bars = 0
    if SPLIT_EMBARGO:
        embargo_bars = max(int(v) for v in meta["horizon_bars"].values())
        bar_min = BAR_MINUTES_BY_INTERVAL[meta["candle_interval"]]
        n_before = int(tr_idx.shape[0])
        tr_idx = embargo_train_indices(
            bundle.times, tr_idx, va_idx, embargo_bars * bar_min * 60 * 1_000_000_000
        )
        print(
            f"Embargo: SPLIT_EMBARGO=1 dropped {n_before - int(tr_idx.shape[0])} train "
            f"samples within {embargo_bars} bars ({embargo_bars * bar_min} min) of val start"
        )
    meta["split_embargo_bars"] = embargo_bars
    from data.db import archive_oi_sha, ARCHIVE_OI_SHIFT_MIN, ARCHIVE_FLOW_ACCOUNT_SHIFT_MIN
    meta["archive_oi"] = archive_oi_sha()
    meta["archive_oi_shift_min"] = float(ARCHIVE_OI_SHIFT_MIN)
    meta["archive_flow_account_shift_min"] = float(ARCHIVE_FLOW_ACCOUNT_SHIFT_MIN)
    # X27: a checkpoint trained with Bybit's open interest summed in is NOT servable (the
    # collector has no Bybit poll); serve.py refuses any checkpoint whose meta carries this.
    from data.db import bybit_oi_sha, BYBIT_OI_SHIFT_MIN
    meta["bybit_oi"] = bybit_oi_sha()
    meta["bybit_oi_shift_min"] = float(BYBIT_OI_SHIFT_MIN) if bybit_oi_sha() else None
    from data.db import archive_depth_sha, archive_prem_sha
    meta["archive_depth"] = archive_depth_sha()
    meta["archive_prem"] = archive_prem_sha()
    from config import ALIGN_AGE_FIX
    import pandas as _pd
    meta["align_age_fix"] = bool(ALIGN_AGE_FIX)
    print(f"Align age: ALIGN_AGE_FIX={'1' if ALIGN_AGE_FIX else '0'} "
          f"({'unit-aware' if ALIGN_AGE_FIX else 'legacy ns arithmetic — staleness caps do not fire'}; "
          f"pandas {_pd.__version__})")
    from config import OI_JOIN_AT_CLOSE
    meta["oi_join_at_close"] = bool(OI_JOIN_AT_CLOSE)
    # X21: input-column dropout, training loop only (config.py; models.column_dropout).
    if not (0.0 <= COL_DROPOUT_P < 1.0):
        raise SystemExit(f"COL_DROPOUT_P must be in [0, 1), got {COL_DROPOUT_P}")
    meta["col_dropout_p"] = float(COL_DROPOUT_P)
    if COL_DROPOUT_P > 0:
        print(f"Col dropout: COL_DROPOUT_P={COL_DROPOUT_P:g} (per-sample, whole-column, no rescale)")
    else:
        print("Col dropout: COL_DROPOUT_P=0 (off)")
    # X32: two passive averaged copies of the weights (config.py; models.StepMean).
    if AVG_WEIGHTS not in (0, 1):
        raise SystemExit(f"AVG_WEIGHTS must be 0 or 1, got {AVG_WEIGHTS}")
    if AVG_WEIGHTS and (BASKET or COL_DROPOUT_P > 0):
        raise SystemExit("AVG_WEIGHTS=1 is registered on X8″'s recipe only — not with BASKET "
                         "or COL_DROPOUT_P (NEXT_TRAINING_PLAN §2 X32)")
    if AVG_WEIGHTS and abs(SEL_COVERAGE - 0.05) > 1e-12:
        raise SystemExit(f"AVG_WEIGHTS=1 prints the cov-0.05 bound; SEL_COVERAGE is {SEL_COVERAGE}")
    meta["avg_weights"] = bool(AVG_WEIGHTS)
    if AVG_WEIGHTS:
        print("Avg weights: AVG_WEIGHTS=1 (passive; avg1 = the epoch's step mean, avgc = the "
              "running step mean from epoch 2; the raw weights train, select, save and stop)")
    else:
        print("Avg weights: AVG_WEIGHTS=0 (off)")
    print(f"OI join: OI_JOIN_AT_CLOSE={'1' if OI_JOIN_AT_CLOSE else '0'} "
          f"({'open interest as of the bar close' if OI_JOIN_AT_CLOSE else 'open interest as of the bar open — legacy'})")
    t_tr = bundle.times[tr_idx]
    t_va = bundle.times[va_idx]
    if split_kind == "train_window_at":
        # one line, so an acceptance diff reads the whole split: the three stamps, N, both
        # counts, the gap, both ranges (NEXT_TRAINING_PLAN §2 X29, prerequisite 2)
        _split_knobs = (
            f"split_at={SPLIT_AT} train_end_at={TRAIN_END_AT} "
            f"train_match_at={TRAIN_MATCH_AT or '-'} "
            f"match_n={window_info['match_n'] if window_info['match_n'] is not None else '-'} "
            f"gap_samples={window_info['gap_samples']}"
        )
    else:
        _split_knobs = f"val_frac={val_frac} val_offset={val_offset} train_frac={train_frac}"
    print(
        f"Split {split_kind} | {_split_knobs} | "
        f"train={tr_idx.shape[0]} val={va_idx.shape[0]} | "
        f"train [{_ns_to_iso(int(t_tr.min()))} → {_ns_to_iso(int(t_tr.max()))}] | "
        f"val [{_ns_to_iso(int(t_va.min()))} → {_ns_to_iso(int(t_va.max()))}]"
    )
    for h in horizon_keys:
        y_tr_h = labels_for_indices(bundle, tr_idx, h)
        bal = class_balance(y_tr_h)
        print(
            f"  train class bal {h}m: down={bal['down']:.2f} flat={bal['flat']:.2f} "
            f"up={bal['up']:.2f} (n={bal['n']})"
        )

    norm_stats = fit_norm_from_bundle(bundle, tr_idx)
    apply_norm_to_bundle(bundle, norm_stats)
    meta["norm_stats"] = norm_stats
    meta["norm"] = "basket_two_stage_train_only" if BASKET else "train_only_per_pair"
    meta["val_fraction"] = val_frac
    meta["val_offset"] = val_offset
    meta["train_fraction"] = train_frac
    meta["split"] = split_kind
    meta["train_end_at"] = TRAIN_END_AT or None
    meta["train_match_at"] = TRAIN_MATCH_AT or None
    meta["train_match_n"] = window_info["match_n"] if split_kind == "train_window_at" else None
    # The launcher's run id, so a checkpoint carries the identity its serving constants
    # are later bound to (M3_PROTOCOL §9.5). Absent on a local run.
    meta["run_id"] = os.environ.get("RUN_ID")
    meta["train_start"] = _ns_to_iso(int(t_tr.min()))
    meta["train_end"] = _ns_to_iso(int(t_tr.max()))
    meta["val_start"] = _ns_to_iso(int(t_va.min()))
    meta["val_end"] = _ns_to_iso(int(t_va.max()))

    p_va = pair_ids_for_indices(bundle, va_idx)
    val_pair_counts = {p: int(np.sum(p_va == p)) for p in ([BASKET_NAME] if BASKET else pairs)}
    print(f"Val samples per pair: {val_pair_counts}")

    loader_kw = dict(
        batch_size=args.batch_size,
        # Train is shuffled: windows are independent samples (each holds its own
        # 128-bar history), so batch order is arbitrary. Unshuffled, the per-pair
        # time-ordered index put ~32 overlapping windows from ONE pair at ONE
        # moment in every batch — biased gradients, slower progress per epoch.
        # Val stays ordered (aggregate metrics don't care).
        shuffle=False,
        collate_fn=collate_mh,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    if args.num_workers > 0:
        # keep workers alive between epochs so per-pair matrices aren't re-forked each epoch
        loader_kw["persistent_workers"] = True
        # prefetch deeper than the torch default so workers stay ahead of the GPU
        loader_kw["prefetch_factor"] = args.prefetch_factor
    train_loader = DataLoader(
        LazyMultiHorizonDataset(bundle, tr_idx, horizon_keys),
        **{**loader_kw, "shuffle": True},
    )
    # Validation reads the FIXED labels (label_set="eval") so selection and every printed
    # metric stay on the control family's definition under LABEL_MODE=volnorm (X2).
    val_loader = DataLoader(
        LazyMultiHorizonDataset(bundle, va_idx, horizon_keys, label_set="eval"), **loader_kw
    )

    # Pair vocab = bundle.series order; the dataset's "__pair_idx" indexes into it.
    # Recorded in the checkpoint so eval/serve rebuild the same symbol→index map.
    pair_vocab = [s.pair for s in bundle.series]
    n_pairs = len(pair_vocab) if PAIR_EMBED_DIM > 0 else 0
    if PAIR_EMBED_DIM > 0:
        print(f"Pair embedding: ON dim={PAIR_EMBED_DIM} n_pairs={n_pairs} (+1 OOV bucket)")
    else:
        print("Pair embedding: off (pair-agnostic encoder)")

    model = SharedEncoderMultiHead(
        input_size=FEATURE_DIM_EFFECTIVE,
        hidden_size=HIDDEN_SIZE,
        horizons_minutes=horizons,
        directional_head=DIRECTIONAL_HEAD,
        quantile_head=QUANTILE_HEAD,
        quantile_levels=QUANTILE_LEVELS,
        dropout=DROPOUT,
        num_layers=NUM_LAYERS,
        n_pairs=n_pairs,
        pair_embed_dim=PAIR_EMBED_DIM,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # X32: the two accumulators and the two scoring models. Built after the optimiser and
    # touching no random stream (deepcopy and zeros draw nothing), so the raw run is the
    # run the same seed gives with the knob off.
    avg1 = avgc = avg1_model = avgc_model = None
    if AVG_WEIGHTS:
        if any(True for _ in model.buffers()):
            raise SystemExit("AVG_WEIGHTS=1: the model has buffers (batch statistics?) — an "
                             "averaged copy would need recalibrating; not registered")
        avg1, avgc = StepMean(model), StepMean(model)
        avg1_model, avgc_model = copy.deepcopy(model), copy.deepcopy(model)
        for _m in (avg1_model, avgc_model):
            _m.requires_grad_(False)
            _m.eval()
            for _sub in _m.modules():
                if isinstance(_sub, nn.RNNBase):
                    _sub.flatten_parameters()
    print(
        f"Directional head: {'ON' if DIRECTIONAL_HEAD else 'off'} "
        f"(aux up/down loss weight={DIR_LOSS_WEIGHT})"
    )
    print(
        f"Quantile head: {'ON' if QUANTILE_HEAD else 'off'} "
        f"(levels={QUANTILE_LEVELS} loss weight={QUANTILE_LOSS_WEIGHT})"
    )

    print(
        f"3-class weighting: mode={CLS_WEIGHT_MODE} clip={CLS_WEIGHT_CLIP} "
        f"label_smoothing={CLS_LABEL_SMOOTHING} (directional head unaffected)"
    )
    crits = {}
    dir_crits = {}
    dir_class_w = {}
    for h in horizon_keys:
        y_tr_h = labels_for_indices(bundle, tr_idx, h)
        counts = np.bincount(y_tr_h, minlength=3).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        # 3-class weights: gentler than raw inverse-frequency so the flat mass does
        # not over-inflate down/up weights and collapse the argmax. Clamp so no
        # single class dominates the CE.
        if CLS_WEIGHT_MODE == "inv_freq":
            w = counts.sum() / (3.0 * counts)
        else:  # sqrt_inv_freq (default)
            w = 1.0 / np.sqrt(counts)
        w = w / w.mean()
        if CLS_WEIGHT_CLIP and CLS_WEIGHT_CLIP > 1.0:
            w = np.clip(w, 1.0 / CLS_WEIGHT_CLIP, CLS_WEIGHT_CLIP)
            w = w / w.mean()
        crits[h] = nn.CrossEntropyLoss(
            weight=torch.tensor(w, dtype=torch.float32, device=device),
            label_smoothing=CLS_LABEL_SMOOTHING,
        )
        print(f"  class weights {h}m: down={w[0]:.2f} flat={w[1]:.2f} up={w[2]:.2f}")
        # Directional-head class balance (down vs up only)
        n_down, n_up = float(counts[0]), float(counts[2])
        dw = np.array([(n_down + n_up) / (2 * n_down), (n_down + n_up) / (2 * n_up)])
        dw = dw / dw.mean()
        dir_crits[h] = nn.CrossEntropyLoss(
            weight=torch.tensor(dw, dtype=torch.float32, device=device)
        )
        dir_class_w[h] = dw

    # C3 — magnitude-weighted directional loss. Built AFTER dir_class_w so it can
    # reuse the exact class weights (its weighted-mean reduction must reduce to the
    # unweighted path when every sample weight is 1). Off by default; when off,
    # `dir_mag` stays None and the loss call is the pre-C3 one.
    dir_mag = None
    if DIRECTIONAL_HEAD and DIR_MAG_WEIGHT:
        dir_mag = DirMagWeighter(bundle, tr_idx, horizon_keys, dir_class_w, device)
        print(
            f"Magnitude-weighted directional loss: ON "
            f"(power={DIR_MAG_WEIGHT_POWER} clip={DIR_MAG_WEIGHT_CLIP}) "
            f"— weight = clip((|r| / per-pair train mean |r|)^power) / scale"
        )
        for h in horizon_keys:
            sm = dir_mag.summary[h]
            print(
                f"  dir-mag {h}m: n_moved={sm['n_moved']} "
                f"mean|r|={sm['mean_abs_ret_bps']:.1f}bps "
                f"scale={sm['scale']:.4f} at_clip={sm['frac_at_clip'] * 100:.2f}%"
            )
        print(
            "  (scale normalizes E[w] to 1.0 on the train window, so DIR_LOSS_WEIGHT "
            "and the printed loss stay comparable to an unweighted run)"
        )
    elif DIRECTIONAL_HEAD:
        print("Magnitude-weighted directional loss: off (DIR_MAG_WEIGHT=0)")

    best_score = -1.0
    best_early_score = -1.0
    bad_epochs = 0
    history = []
    # Per-epoch fixed-coverage Wilson-LB series, summarized at the end of the run.
    # The SELECTED checkpoint is the max of this series, i.e. an order statistic —
    # so it is biased upward by roughly the series' own spread even when no epoch is
    # genuinely better. Keeping the series lets every log state that bias directly.
    lb_series = []
    best_epoch = 0
    best_epoch_lb = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        if avg1 is not None:
            avg1.reset()  # X32: avg1 is this epoch's own step mean
        tr_loss, tr_n = 0.0, 0
        tr_acc_sum = {h: 0.0 for h in horizon_keys}

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = {k: v.to(device) for k, v in yb.items()}
            pair_idx = yb.get("__pair_idx")
            if COL_DROPOUT_P > 0:
                xb = column_dropout(xb, COL_DROPOUT_P)  # X21: training loop only
            opt.zero_grad()
            logits, dir_logits, quant = model.forward_all(xb, pair_idx)
            loss = multi_loss(logits, yb, crits, horizon_keys)
            if dir_logits is not None:
                dloss = directional_loss(
                    dir_logits,
                    yb,
                    dir_crits,
                    horizon_keys,
                    mag=dir_mag,
                    pair_idx=pair_idx,
                )
                if dloss is not None:
                    loss = loss + DIR_LOSS_WEIGHT * dloss
            if quant is not None:
                loss = loss + QUANTILE_LOSS_WEIGHT * quantile_loss(
                    quant, yb, horizon_keys, QUANTILE_LEVELS
                )
            loss.backward()
            opt.step()
            if avg1 is not None:  # X32: read-only on the raw weights
                avg1.update(model)
                if epoch >= 2:
                    avgc.update(model)
            bs = xb.size(0)
            tr_loss += loss.item() * bs
            accs = multi_acc(logits, yb, horizon_keys)
            for h in horizon_keys:
                tr_acc_sum[h] += accs[h] * bs
            tr_n += bs

        tr_loss /= max(tr_n, 1)
        tr_acc = {h: tr_acc_sum[h] / max(tr_n, 1) for h in horizon_keys}

        model.eval()
        va_loss, va_n = 0.0, 0
        va_acc_sum = {h: 0.0 for h in horizon_keys}
        # Collect primary logits during val pass (avoid second full epoch)
        plogits_chunks, py_chunks = [], []
        pdir_chunks = []
        pfwd_chunks = []  # primary-horizon realized forward return (cost-aware sel)
        pquant_chunks, pret_chunks = [], []  # primary-horizon quantiles + realized ret
        # X32: the averaged copies are scored in THIS pass, batch by batch, beside the raw
        # model — never in a pass of their own (a second iterator over a loader would draw
        # from the random stream the next epoch's shuffle uses).
        x32_arms = []
        if avg1 is not None:
            avg1.copy_to(avg1_model)
            x32_arms.append({"tag": "avg1", "model": avg1_model, "steps": avg1.n,
                             "loss": 0.0, "logits": [], "dir": []})
            if epoch >= 2:
                avgc.copy_to(avgc_model)
                x32_arms.append({"tag": "avgc", "model": avgc_model, "steps": avgc.n,
                                 "loss": 0.0, "logits": [], "dir": []})
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = {k: v.to(device) for k, v in yb.items()}
                pair_idx = yb.get("__pair_idx")
                logits, dir_logits, quant = model.forward_all(xb, pair_idx)
                loss = multi_loss(logits, yb, crits, horizon_keys)
                bs = xb.size(0)
                va_loss += loss.item() * bs
                accs = multi_acc(logits, yb, horizon_keys)
                for h in horizon_keys:
                    va_acc_sum[h] += accs[h] * bs
                va_n += bs
                plogits_chunks.append(logits[primary_key].cpu())
                py_chunks.append(yb[primary_key].cpu())
                pfwd_chunks.append(yb[f"ret_{primary_key}"].cpu())
                if dir_logits is not None:
                    pdir_chunks.append(dir_logits[primary_key].cpu())
                if quant is not None:
                    pquant_chunks.append(quant[primary_key].cpu())
                    pret_chunks.append(yb[f"ret_{primary_key}"].cpu())
                for _arm in x32_arms:
                    _al, _ad, _ = _arm["model"].forward_all(xb, pair_idx)
                    _arm["loss"] += multi_loss(_al, yb, crits, horizon_keys).item() * bs
                    _arm["logits"].append(_al[primary_key].cpu())
                    if _ad is not None:
                        _arm["dir"].append(_ad[primary_key].cpu())

        va_loss /= max(va_n, 1)
        va_acc = {h: va_acc_sum[h] / max(va_n, 1) for h in horizon_keys}

        # Quantile calibration on the primary horizon: what fraction of realized
        # returns fall within the predicted [p_low, p_high] band. Well-calibrated
        # p10/p90 → coverage ≈ 0.80. Diagnostic only; does not drive selection.
        q_cov = None
        if pquant_chunks:
            q_all = torch.cat(pquant_chunks, dim=0)  # [N, n_q]
            r_all = torch.cat(pret_chunks, dim=0)  # [N]
            lo, hi = q_all[:, 0], q_all[:, -1]
            q_cov = float(((r_all >= lo) & (r_all <= hi)).float().mean().item())

        # Collapse guard: 3-class argmax prediction rates on the primary horizon.
        # R2/R2.1 (h=128) silently collapsed to all-flat for the entire run (val_acc
        # frozen at the base rate every epoch). Logging the per-class predict-rate
        # each epoch makes that failure visible on line 1 instead of at eval. A
        # healthy head keeps all three rates well off 0/1; pred_up≈0 or pred_flat≈1
        # is the collapse signature. Also report the directional head's predicted-up
        # rate (the head that actually gates) so we can tell WHICH head collapsed.
        cls_rate_str = ""
        if plogits_chunks:
            _pl = torch.cat(plogits_chunks, dim=0)
            _pred = _pl.argmax(dim=1)
            _n = max(int(_pred.numel()), 1)
            _rd = float((_pred == 0).sum().item()) / _n
            _rf = float((_pred == 1).sum().item()) / _n
            _ru = float((_pred == 2).sum().item()) / _n
            cls_rate_str = f" 3cls_pred[d={_rd:.2f} f={_rf:.2f} u={_ru:.2f}]"
            if pdir_chunks:
                _dl = torch.cat(pdir_chunks, dim=0)
                _dir_up = float((_dl[:, 1] >= _dl[:, 0]).float().mean().item())
                cls_rate_str += f" dir_pred_up={_dir_up:.2f}"

        if plogits_chunks:
            py = torch.cat(py_chunks, dim=0)
            pfwd = torch.cat(pfwd_chunks, dim=0) if pfwd_chunks else None
            if pdir_chunks:
                # Score on the clean directional-head signal when available.
                score_logits = dir_logits_to_three_class(torch.cat(pdir_chunks, dim=0))
            else:
                score_logits = torch.cat(plogits_chunks, dim=0)
            score, gate_m = checkpoint_score(
                score_logits,
                py,
                args.ckpt_gate,
                MIN_GATED_FOR_CKPT,
                fwd_ret=pfwd,
                net_weight=SEL_NET_WEIGHT,
                cost=SEL_COST_BPS / 1e4,
                net_scale=SEL_NET_SCALE,
            )
        else:
            score, gate_m = -1.0, {}

        # Calibration-aware selection: when the quantile head is on, penalize the
        # selection score as the primary-horizon band coverage drifts from target,
        # so the saved/early-stop epoch is directionally good AND calibrated. When
        # the head is off (q_cov is None) sel_score == score (no behavior change).
        cal_pen = 1.0
        if q_cov is not None:
            target = CAL_TARGET if CAL_TARGET > 0 else float(
                QUANTILE_LEVELS[-1] - QUANTILE_LEVELS[0]
            )
            tol = CAL_TOL if CAL_TOL > 0 else 1.0
            cal_pen = 1.0 - CAL_PENALTY_WEIGHT * min(1.0, abs(q_cov - target) / tol)
            cal_pen = max(0.0, cal_pen)
        sel_score = score * cal_pen

        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "train_acc": tr_acc,
                "val_acc": va_acc,
                "ckpt_score": score,
                "sel_score": sel_score,
                "cal_pen": cal_pen,
                "quantile_cov": q_cov,
                "gate": gate_m,
            }
        )

        acc_str = " ".join(f"{h}m={va_acc[h]:.3f}" for h in horizon_keys)
        fc = gate_m.get("fixed_coverage") or {}
        fc_dir = float(fc.get("dir_acc") or 0.0)
        fc_lb = float(fc.get("dir_acc_wilson_lb") or 0.0)
        fc_n = int(fc.get("n_true_directional_gated") or 0)
        lb_series.append(fc_lb)
        if SEL_NET_WEIGHT > 0.0:
            fcn = gate_m.get("fixed_coverage_net") or {}
            net_pt_bps = float(fcn.get("net_per_trade") or 0.0) * 1e4
            net_str = (
                f" net/trade={net_pt_bps:+.1f}bps "
                f"net_sc={float(gate_m.get('net_score') or 0.0):.3f}"
            )
        else:
            net_str = ""
        if q_cov is not None:
            q_str = (
                f" q[p{int(QUANTILE_LEVELS[0]*100)}-p{int(QUANTILE_LEVELS[-1]*100)}]"
                f"cov={q_cov:.3f} cal_pen={cal_pen:.3f} sel={sel_score:.4f}"
            )
        else:
            q_str = ""
        print(
            f"epoch {epoch:02d}  loss_tr={tr_loss:.4f} loss_va={va_loss:.4f}  "
            f"val_acc [{acc_str}]  "
            f"sel@cov{SEL_COVERAGE:.2f} dir_acc={fc_dir:.3f} lb={fc_lb:.3f} "
            f"n_dir={fc_n} score={score:.4f}{net_str}{q_str}{cls_rate_str}"
        )
        # X32: the raw weights and the averaged copies on the identical validation rows —
        # the cov-0.05 Wilson lower bound to five decimals (the line above prints three)
        # and the mean signed forward return of the top 2 % of bars, gross, in bps.
        if avg1 is not None and plogits_chunks:
            def _x32_line(tag, s_logits, extra=""):
                _fc = fixed_coverage_metrics(s_logits, py, 0.05)
                _g = fixed_coverage_net_return(s_logits, pfwd, 0.02, 0.0)
                print(
                    f"X32 {tag:<4} ep={epoch:02d}{extra} "
                    f"wlb05={float(_fc.get('dir_acc_wilson_lb') or 0.0):.5f} "
                    f"acc05={float(_fc.get('dir_acc') or 0.0):.5f} "
                    f"n05={int(_fc.get('n_true_directional_gated') or 0)} "
                    f"g02={float(_g.get('gross_per_trade') or 0.0) * 1e4:+.3f} "
                    f"n02={int(_g.get('n_gated') or 0)}"
                )
            _x32_line("raw", score_logits)
            for _arm in x32_arms:
                if _arm["dir"]:
                    _s = dir_logits_to_three_class(torch.cat(_arm["dir"], dim=0))
                else:
                    _s = torch.cat(_arm["logits"], dim=0)
                _x32_line(_arm["tag"], _s,
                          extra=f" steps={_arm['steps']} va={_arm['loss'] / max(va_n, 1):.4f}")

        if sel_score > best_score + 1e-6:
            best_score = sel_score
            best_epoch = epoch
            best_epoch_lb = fc_lb
            Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)
            Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
            ckpt = {
                "model_state": model.state_dict(),
                "meta": {
                    **meta,
                    "horizons_minutes": horizons,
                    "horizon_keys": horizon_keys,
                    "primary_horizon": int(primary_key),
                    "seq_len": args.seq_len,
                    "feature_dim": FEATURE_DIM_EFFECTIVE,
                    # The exact column list, in order. eval/serve rebuild features
                    # from THIS, so re-scoring or serving a checkpoint always feeds
                    # it the columns it was trained on even after FEATURE_COLS grows.
                    "feature_cols": list(FEATURE_COLS),
                    "hidden_size": HIDDEN_SIZE,
                    "num_layers": NUM_LAYERS,
                    "dropout": DROPOUT,
                    "pair_embed_dim": PAIR_EMBED_DIM,
                    "pair_vocab": pair_vocab,
                    "directional_head": DIRECTIONAL_HEAD,
                    "dir_loss_weight": DIR_LOSS_WEIGHT,
                    "dir_mag_weight": bool(DIR_MAG_WEIGHT),
                    "dir_mag_weight_power": DIR_MAG_WEIGHT_POWER,
                    "dir_mag_weight_clip": DIR_MAG_WEIGHT_CLIP,
                    "cls_weight_mode": CLS_WEIGHT_MODE,
                    "cls_weight_clip": CLS_WEIGHT_CLIP,
                    "cls_label_smoothing": CLS_LABEL_SMOOTHING,
                    "quantile_head": QUANTILE_HEAD,
                    "quantile_levels": QUANTILE_LEVELS,
                    "quantile_loss_weight": QUANTILE_LOSS_WEIGHT,
                    "quantile_cov_primary": q_cov,
                    "cal_penalty_weight": CAL_PENALTY_WEIGHT,
                    "cal_target": (CAL_TARGET if CAL_TARGET > 0 else float(QUANTILE_LEVELS[-1] - QUANTILE_LEVELS[0])),
                    "cal_tol": CAL_TOL,
                    "sel_score": best_score,
                    "sel_coverage": SEL_COVERAGE,
                    "git_sha": os.environ.get("FLUX_GIT_SHA", ""),
                    "best_ckpt_score": best_score,
                    "best_gate_metrics": gate_m,
                    "ckpt_gate_threshold": args.ckpt_gate,
                    "val_acc": va_acc,
                    "val_loss": va_loss,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "version": "m2",
                    "norm_stats": norm_stats,
                },
            }
            path = os.path.join(MODEL_DIR, "m2_multi.pt")
            torch.save(ckpt, path)
            torch.save(ckpt, os.path.join(OUTPUT_DIR, "m2_multi.pt"))
            print(
                f"  saved → {path} (primary {primary_key}m sel_score={best_score:.4f} "
                f"dir_acc={fc_dir:.3f} lb={fc_lb:.3f} n_dir={fc_n})"
            )

        # Early stop on the SELECTION score (edge), not val_loss. Val loss barely
        # moves on this near-random task, so it stopped runs before the model
        # developed confident directional mass. We give up only when the edge has
        # not improved for `patience` epochs.
        if sel_score > best_early_score + 1e-5:
            best_early_score = sel_score
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(
                    f"Early stop at epoch {epoch} "
                    f"(no sel-score improve for {args.patience} epochs)"
                )
                break

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "history_m2.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Order-statistic summary of the epoch LB series. `selected` is the MAXIMUM of
    # `n` draws, so it sits above `mean` by construction; `sd` is the scale of the
    # noise that maximum was picked out of. If selected - mean is within about one
    # sd, this run produced no evidence of a real improvement over its own baseline
    # (docs/NEXT_TRAINING_PLAN.md §0.3). Printed every run so the bias never has to
    # be reconstructed by grepping epoch lines.
    if lb_series:
        _lb = np.asarray(lb_series, dtype=np.float64)
        _sd = float(_lb.std(ddof=1)) if _lb.size > 1 else 0.0
        print(
            f"\nepoch LB series @cov{SEL_COVERAGE:.2f}: n={_lb.size} "
            f"mean={_lb.mean():.4f} sd={_sd:.4f} max={_lb.max():.4f} "
            f"selected=epoch {best_epoch} (lb={best_epoch_lb:.4f})"
        )
        _gap = best_epoch_lb - float(_lb.mean())
        if _sd > 0:
            print(
                f"  selected - mean = {_gap:+.4f} ({_gap / _sd:.2f} sd) — max-over-epochs "
                "is an order statistic; treat a gap within ~1 sd as noise, not a result"
            )
        else:
            print("  (single epoch — no spread to compare the selection against)")

    print(f"\nDone. Best primary ({primary_key}m) gate score={best_score:.4f}")
    print(f"Checkpoint: {MODEL_DIR}/m2_multi.pt")
    print("Next: python eval_m2.py --checkpoint /models/m2_multi.pt")


if __name__ == "__main__":
    main()
