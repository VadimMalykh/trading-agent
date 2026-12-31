#!/usr/bin/env bash
# V2 STEP 1/3 — one command: create train VM, run a self-contained job, self-clean.
#
# The train VM job (in remote tmux 'fluxtrain'):
#   1. git clone GIT_REMOTE @ GIT_REF     (reproducible code)
#   2. pull fresh DB dump from the bucket (produced here from always-on)
#   3. restore Postgres on the train VM
#   4. train_m2.py + eval_m2.py
#   5. push checkpoint + full log + status marker to the bucket
#   6. self-DELETE on success / self-STOP on failure   (never left billing)
#
# Returns immediately. Watch:   ./scripts/gcp_status.sh
# Promote when DONE:            ./scripts/gcp_promote.sh
#
#   ./scripts/gcp_train.sh [epochs] [seq_len]
#   TRAIN_PAIRS=BTCUSDT,ETHUSDT ./scripts/gcp_train.sh 60 128
#   KEEP_VM=1 ./scripts/gcp_train.sh          # debug: don't auto delete/stop VM
#   ./scripts/gcp_train.sh --cpu              # CPU mode (default is GPU)
#   ./scripts/gcp_train.sh --gpu 120 256      # GPU (default) + custom epochs/seq-len
#   ./scripts/gcp_train.sh --ref my-branch    # train an arbitrary branch/commit
#   ./scripts/gcp_train.sh --quantile-head 1 --quantile-weight 0.2   # quant A/B
#   ./scripts/gcp_train.sh --eval-only checkpoints/m2_multi_<run>_<sha>.pt   # re-score
#
# Flags (order-independent; the first two bare numbers are epochs then seq_len):
#   --cpu                     CPU mode (overrides GPU default)
#   --gpu                     GPU mode (default)
#   --ref|--branch <name>     git ref to train (default: $GIT_REF, usually main)
#   --quantile-head <0|1>     override TRAIN_QUANTILE_HEAD
#   --quantile-weight <f>     override TRAIN_QUANTILE_LOSS_WEIGHT
#   --eval-only <ckpt-key>    re-score an EXISTING checkpoint on today's eval code:
#                             no training, and checkpoints/latest.pt is NOT touched,
#                             so a re-score can never be mistaken for a new model by
#                             gcp_promote.sh. Accepts a bare filename, a
#                             checkpoints/<name>.pt key, or a full gs:// URL, and
#                             implies --cpu unless --gpu is passed explicitly (eval
#                             is a single forward pass; a GPU buys little).
#                             eval_m2.py takes seq_len/horizons/candle interval from
#                             the checkpoint's own meta, so an old checkpoint is
#                             re-scored on its trained recipe, not today's defaults.
#                             SEVERAL comma-separated keys = an ENSEMBLE eval: the
#                             members' per-bar probabilities are averaged before any
#                             gate or table (C14). Members must agree on candle
#                             interval, seq_len, feature_dim, horizons and primary,
#                             or eval_m2.py refuses rather than averaging two
#                             different experiments.
# Unknown --flags are rejected (previously they were silently misread as epochs).
#
# RECIPE GUARD (see section 0a below). scripts/gcp_env is GITIGNORED and still holds
# M2-era defaults (8 pairs, 1m candles, seq 128, horizons 5/30/60), so a command that
# sets only the variables its experiment changes inherits a recipe nobody chose — that
# is how walk-forward fold WF-F2-s1 was voided on 2026-09-04. Every run now prints how
# its resolved recipe differs from the incumbent T1, and a run that moves the split
# (VAL_OFFSET / TRAIN_FRACTION set) is REFUSED unless it matches T1 exactly:
#   ALLOW_RECIPE_DRIFT=1     a fold that deliberately changes the recipe; needs a
#                            fresh pre-registration (docs/M3_PROTOCOL.md 0) first.
#
# One-time bucket setup (run once):
#   gcloud storage buckets create "$GCS_BUCKET" --location="$GCP_REGION" \
#     --uniform-bucket-level-access
#   # let the train VM's service account read/write the bucket AND delete itself:
#   SA=$(gcloud compute instances describe "$GCP_TRAIN_INSTANCE" --zone="$GCP_ZONE" \
#        --format='get(serviceAccounts[0].email)')   # or the default compute SA
#   gcloud storage buckets add-iam-policy-binding "$GCS_BUCKET" \
#     --member="serviceAccount:$SA" --role=roles/storage.objectAdmin
#   gcloud projects add-iam-policy-binding "$GCP_PROJECT" \
#     --member="serviceAccount:$SA" --role=roles/compute.instanceAdmin.v1
set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/gcp_common.sh"
require_gcloud

# --- parse flags -------------------------------------------------------------
# while/case parser: supports --cpu/--gpu, --ref/--branch, --quantile-head,
# --quantile-weight, and the two bare positionals (epochs, seq_len). Unknown
# --flags are a hard error so a typo can no longer be misread as a positional.
# GPU is the default; --cpu opts out.
_GPU_MODE=1
_GPU_EXPLICIT=0
_REF_OVERRIDE=""
_QHEAD_OVERRIDE=""
_QWEIGHT_OVERRIDE=""
_EVAL_ONLY_ARG=""
_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      _GPU_MODE=1; _GPU_EXPLICIT=1; shift ;;
    --cpu)
      _GPU_MODE=0; _GPU_EXPLICIT=1; shift ;;
    --eval-only)
      [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a checkpoint key"; exit 1; }
      _EVAL_ONLY_ARG="$2"; shift 2 ;;
    --ref|--branch)
      [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value"; exit 1; }
      _REF_OVERRIDE="$2"; shift 2 ;;
    --quantile-head)
      [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value (0|1)"; exit 1; }
      _QHEAD_OVERRIDE="$2"; shift 2 ;;
    --quantile-weight)
      [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value"; exit 1; }
      _QWEIGHT_OVERRIDE="$2"; shift 2 ;;
    --*)
      echo "ERROR: unknown flag '$1'"; exit 1 ;;
    *)
      _ARGS+=("$1"); shift ;;
  esac
done
set -- "${_ARGS[@]+"${_ARGS[@]}"}"

# --ref/--branch overrides GIT_REF (default from gcp_common.sh, usually main).
if [[ -n "$_REF_OVERRIDE" ]]; then
  GIT_REF="$_REF_OVERRIDE"
fi

# --- eval-only: resolve the checkpoint key to a full bucket URL ------------------
# Accept the three spellings a checkpoint gets referred to in the plan and in
# gcp_status.sh output, so no one has to remember which one this script wants.
# Several comma-separated keys request an ENSEMBLE eval (C14): eval_m2.py loads all
# of them and averages their per-bar probabilities before any gate or table. That is
# the cheap way to spend seed-to-seed disagreement on a better estimate instead of
# fighting it — see docs/NEXT_TRAINING_PLAN.md 0.3.
EVAL_ONLY_CKPT=""
EVAL_ONLY_N=0
if [[ -n "$_EVAL_ONLY_ARG" ]]; then
  _IFS_SAVE="$IFS"; IFS=','
  # shellcheck disable=SC2206
  _EVAL_KEYS=($_EVAL_ONLY_ARG)
  IFS="$_IFS_SAVE"
  for _k in "${_EVAL_KEYS[@]}"; do
    _k="${_k// /}"
    [[ -z "$_k" ]] && continue
    case "$_k" in
      gs://*)         _u="$_k" ;;
      checkpoints/*)  _u="$GCS_BUCKET/$_k" ;;
      *)              _u="$GCS_BUCKET/checkpoints/$_k" ;;
    esac
    EVAL_ONLY_CKPT="${EVAL_ONLY_CKPT:+$EVAL_ONLY_CKPT,}$_u"
    EVAL_ONLY_N=$((EVAL_ONLY_N + 1))
  done
  # Eval is one forward pass over the val window per member; a GPU VM would spend
  # more time installing drivers than evaluating. Default to CPU, honor --gpu.
  if [[ "$_GPU_EXPLICIT" != "1" ]]; then _GPU_MODE=0; fi
fi

_GCP_ZONE_ORIGINAL="$GCP_ZONE"
if [[ "$_GPU_MODE" == "1" ]]; then
  TRAIN_DEVICE=cuda
  GCP_TRAIN_MACHINE="$GCP_TRAIN_MACHINE_GPU"
  GCP_ZONE="$GCP_TRAIN_ZONE"
  GCP_REGION="${GCP_ZONE%-*}"
  export GCP_REGION
else
  # A CPU VM must run the CPU path. TRAIN_DEVICE can be preset to cuda in
  # scripts/gcp_env, and the remote job branches on TRAIN_DEVICE, not on the
  # machine type — so without this, --cpu would build a CPU VM and then try the
  # GPU docker runner on it.
  TRAIN_DEVICE=cpu
fi
echo_cfg

# NOTE: TRAIN_PRIMARY / TRAIN_HORIZONS / TRAIN_PAIRS are consumed HERE on the
# launcher (not via FLUX_TRAIN_ENV_KEYS) and forwarded as CLI flags in the remote
# PRELUDE below (PRIMARY→--primary, HORIZONS→--horizons, PAIRS→--pairs). If you set
# TRAIN_PRIMARY=60 but --horizons does not include 60, train_m2.py falls back to a
# valid horizon and prints a WARNING (that silent fallback voided R3). Keep primary
# ∈ horizons. The remote log now echoes the resolved PRIMARY (see "resolved knobs").
EPOCHS="${1:-$TRAIN_EPOCHS}"
SEQ_LEN="${2:-$TRAIN_SEQ_LEN}"
PAIRS_ARG="${TRAIN_PAIRS:-}"
HORIZONS="${TRAIN_HORIZONS:-5,30,60}"
PRIMARY="${TRAIN_PRIMARY:-30}"
QUANTILE_HEAD="${_QHEAD_OVERRIDE:-${TRAIN_QUANTILE_HEAD:-0}}"
QUANTILE_LEVELS="${TRAIN_QUANTILE_LEVELS:-0.1,0.5,0.9}"
QUANTILE_LOSS_WEIGHT="${_QWEIGHT_OVERRIDE:-${TRAIN_QUANTILE_LOSS_WEIGHT:-0.2}}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"

PAIRS_FLAG=""
if [[ -n "$PAIRS_ARG" ]]; then PAIRS_FLAG="--pairs ${PAIRS_ARG}"; fi

# --- tuning-knob passthrough --------------------------------------------------
# Any of these env vars set on the LAUNCHER (your Mac) are forwarded into the
# train/eval container so config.py picks them up. Unset → config.py default.
# Extend this list when you add a new config knob you want to sweep from the CLI.
#   e.g. SEL_NET_WEIGHT=0.5 NUM_LAYERS=3 ./scripts/gcp_train.sh --gpu 60 128
FLUX_TRAIN_ENV_KEYS="${FLUX_TRAIN_ENV_KEYS:-\
SEL_NET_WEIGHT SEL_COST_BPS SEL_NET_SCALE SEL_COVERAGE \
NUM_LAYERS HIDDEN_SIZE DROPOUT LR WEIGHT_DECAY BATCH_SIZE \
EARLY_STOP_PATIENCE SEED \
VAL_FRACTION VAL_OFFSET TRAIN_FRACTION SPLIT_EMBARGO ALIGN_AGE_FIX COL_DROPOUT_P AVG_WEIGHTS \
PAIR_EMBED_DIM \
NUM_WORKERS PREFETCH_FACTOR \
CLS_WEIGHT_MODE CLS_WEIGHT_CLIP CLS_LABEL_SMOOTHING DIR_LOSS_WEIGHT \
DIR_MAG_WEIGHT DIR_MAG_WEIGHT_CLIP DIR_MAG_WEIGHT_POWER \
LABEL_MODE TB_TP_MULT TB_SL_MULT TB_VOL_WINDOW TB_MIN_BARRIER \
VN_VOL_WINDOW VN_MIN_SIGMA VN_CALIB_END \
CANDLE_INTERVAL FEATURE_GROUPS ARCHIVE_OI ARCHIVE_OI_SHIFT_MIN OI_JOIN_AT_CLOSE ARCHIVE_DEPTH ARCHIVE_PREM \
BYBIT_OI BYBIT_OI_SHIFT_MIN \
BASKET SPLIT_AT TRAIN_END_AT TRAIN_MATCH_AT \
NORM_DEGENERATE_STD NORM_CLIP NORM_LEGACY_BROKEN_STD \
BOOK_MAX_AGE_MIN TRADES_MAX_AGE_MIN FUNDING_OI_MAX_AGE_MIN \
GATE_THRESHOLD SERVE_TARGET_COVERAGE \
FEE_RATE_BPS SLIPPAGE_BPS MAKER_FEE_RATE_BPS MAKER_SLIPPAGE_BPS}"
# Build literal `export K='v'` lines for the keys that are actually set, so the
# remote prelude re-exports them verbatim (survives the quoted-heredoc boundary).
FLUX_TRAIN_ENV_EXPORTS=""
for _k in $FLUX_TRAIN_ENV_KEYS; do
  _v="${!_k:-}"          # bash indirect expansion (script shebang is bash)
  if [[ -n "$_v" ]]; then
    FLUX_TRAIN_ENV_EXPORTS+="export ${_k}='${_v}'"$'\n'
  fi
done

echo ""
if [[ -n "$EVAL_ONLY_CKPT" ]]; then
  echo "==> run_id=$RUN_ID  EVAL-ONLY ref=$GIT_REF device=$TRAIN_DEVICE ckpt=$EVAL_ONLY_CKPT"
  echo "    (no training; seq_len/horizons/candles come from the checkpoint meta; latest.pt untouched)"
else
  echo "==> run_id=$RUN_ID  ref=$GIT_REF epochs=$EPOCHS seq=$SEQ_LEN horizons=$HORIZONS primary=${PRIMARY}m pairs=${PAIRS_ARG:-DB-whitelist} device=$TRAIN_DEVICE quantile_head=$QUANTILE_HEAD quantile_weight=$QUANTILE_LOSS_WEIGHT"
fi

# --- 0a. RECIPE GUARD ------------------------------------------------------------
# WHY THIS EXISTS. On 2026-09-04 the first walk-forward fold (WF-F2-s1,
# run 20260904T172905Z) was launched with the command WALKFORWARD_PROTOCOL.md §5
# printed at the time, which set only VAL_FRACTION/VAL_OFFSET/TRAIN_FRACTION/SEED.
# Every OTHER knob then fell back to scripts/gcp_env — a machine-local, GITIGNORED
# file still carrying the M2-era defaults — so the run trained 8 pairs on 1m candles
# at seq 128 with horizons 5,30,60 and primary 30m. The fold variables arrived
# correctly; the recipe did not. The run was void and had to be thrown away.
#
# The lesson is that an untracked file must never be what decides a recipe. The
# incumbent recipe is therefore pinned HERE, in tracked code, and a run that says it
# is a walk-forward fold is REFUSED unless every knob matches. This does not set
# anything — a silent default is what caused the defect — it only refuses.
#
# The incumbent: T1 (logs/T1.log:1160), the checkpoint every M3 number is measured on.
FLUX_INCUMBENT_PAIRS="BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT,WLDUSDT,HYPEUSDT,ZECUSDT,1000PEPEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,XRPUSDT"
FLUX_INCUMBENT_SEQ_LEN=384
FLUX_INCUMBENT_EPOCHS=60
FLUX_INCUMBENT_HORIZONS="60,240,1440"
FLUX_INCUMBENT_PRIMARY=240
FLUX_INCUMBENT_CANDLE_INTERVAL=5m
FLUX_INCUMBENT_FEATURE_GROUPS=legacy
FLUX_INCUMBENT_PAIR_EMBED_DIM=8
FLUX_INCUMBENT_EARLY_STOP_PATIENCE=20

# Compare pair lists as SETS: order is irrelevant to the trained model, and a
# reordered-but-identical list must not be reported as drift.
_flux_sorted_pairs() { tr ',' '\n' <<<"${1:-}" | tr -d ' ' | tr '[:lower:]' '[:upper:]' | sed '/^$/d' | sort | paste -sd, -; }

_RECIPE_DRIFT=""
_recipe_cmp() {   # <label> <expected> <actual-or-empty>
  local label="$1" want="$2" got="${3:-}"
  [[ "$label" == "pairs" ]] && { want="$(_flux_sorted_pairs "$want")"; got="$(_flux_sorted_pairs "$got")"; }
  if [[ "$got" != "$want" ]]; then
    _RECIPE_DRIFT+="    ${label}: incumbent='${want}'  this run='${got:-<unset -> falls back>}'"$'\n'
  fi
}

if [[ -z "$EVAL_ONLY_CKPT" ]]; then
  _recipe_cmp pairs               "$FLUX_INCUMBENT_PAIRS"               "$PAIRS_ARG"
  _recipe_cmp seq_len             "$FLUX_INCUMBENT_SEQ_LEN"             "$SEQ_LEN"
  _recipe_cmp epochs              "$FLUX_INCUMBENT_EPOCHS"              "$EPOCHS"
  _recipe_cmp horizons            "$FLUX_INCUMBENT_HORIZONS"            "$HORIZONS"
  _recipe_cmp primary             "$FLUX_INCUMBENT_PRIMARY"             "$PRIMARY"
  _recipe_cmp CANDLE_INTERVAL     "$FLUX_INCUMBENT_CANDLE_INTERVAL"     "${CANDLE_INTERVAL:-}"
  _recipe_cmp FEATURE_GROUPS      "$FLUX_INCUMBENT_FEATURE_GROUPS"      "${FEATURE_GROUPS:-}"
  _recipe_cmp PAIR_EMBED_DIM      "$FLUX_INCUMBENT_PAIR_EMBED_DIM"      "${PAIR_EMBED_DIM:-}"
  _recipe_cmp EARLY_STOP_PATIENCE "$FLUX_INCUMBENT_EARLY_STOP_PATIENCE" "${EARLY_STOP_PATIENCE:-}"
  # Data-side recipe knobs the incumbent leaves unset/off. Compared here so that a run that
  # sets one prints the drift in its launcher log (X8's ARCHIVE_OI fill, the 2026-09-24
  # staleness-age fix) and so that a FOLD with one set is refused unless the drift is
  # registered and ALLOW_RECIPE_DRIFT=1 is given (WALKFORWARD_PROTOCOL §10).
  _recipe_cmp ARCHIVE_OI          ""                                    "${ARCHIVE_OI:-}"
  _recipe_cmp ARCHIVE_OI_SHIFT_MIN "0"                                  "${ARCHIVE_OI_SHIFT_MIN:-0}"
  _recipe_cmp ALIGN_AGE_FIX       "0"                                   "${ALIGN_AGE_FIX:-0}"
  _recipe_cmp SPLIT_EMBARGO       "0"                                   "${SPLIT_EMBARGO:-0}"
  _recipe_cmp COL_DROPOUT_P       "0"                                   "${COL_DROPOUT_P:-0}"
  _recipe_cmp AVG_WEIGHTS         "0"                                   "${AVG_WEIGHTS:-0}"
  _recipe_cmp OI_JOIN_AT_CLOSE    "0"                                   "${OI_JOIN_AT_CLOSE:-0}"
  _recipe_cmp ARCHIVE_DEPTH       ""                                    "${ARCHIVE_DEPTH:-}"
  _recipe_cmp ARCHIVE_PREM        ""                                    "${ARCHIVE_PREM:-}"
  _recipe_cmp BYBIT_OI            ""                                    "${BYBIT_OI:-}"
  _recipe_cmp BASKET              "0"                                   "${BASKET:-0}"
  _recipe_cmp SPLIT_AT            ""                                    "${SPLIT_AT:-}"
  _recipe_cmp TRAIN_END_AT        ""                                    "${TRAIN_END_AT:-}"
  _recipe_cmp TRAIN_MATCH_AT      ""                                    "${TRAIN_MATCH_AT:-}"

  # X28: the market-level series is split by timestamp (its sample count differs from the
  # per-pair one, so the 80/20 fraction would move the boundary off the control's), and
  # SPLIT_AT means nothing without it. Refused here, before a VM exists.
  if [[ "${BASKET:-0}" != "0" && -z "${SPLIT_AT:-}" ]]; then
    echo ""
    echo "ERROR: BASKET=${BASKET} needs SPLIT_AT=<ISO-8601 UTC> (NEXT_TRAINING_PLAN.md §2 X28)."
    exit 1
  fi
  if [[ "${BASKET:-0}" == "0" && -n "${SPLIT_AT:-}" && -z "${TRAIN_END_AT:-}" ]]; then
    echo ""
    echo "ERROR: SPLIT_AT is honoured only with BASKET=1 (NEXT_TRAINING_PLAN.md §2 X28) or with"
    echo "       TRAIN_END_AT (§2 X29)."
    exit 1
  fi
  # X29: the three-timestamp split (validation from SPLIT_AT; train before TRAIN_END_AT, the
  # newest N samples when TRAIN_MATCH_AT is set). A half-set or mixed configuration is
  # refused here, before a VM exists; the trainer refuses the same and checks the order.
  if [[ -n "${TRAIN_END_AT:-}" || -n "${TRAIN_MATCH_AT:-}" ]]; then
    if [[ -z "${SPLIT_AT:-}" || -z "${TRAIN_END_AT:-}" ]]; then
      echo ""
      echo "ERROR: TRAIN_END_AT / TRAIN_MATCH_AT need SPLIT_AT and TRAIN_END_AT both set"
      echo "       (NEXT_TRAINING_PLAN.md §2 X29)."
      exit 1
    fi
    if [[ "${BASKET:-0}" != "0" || -n "${VAL_OFFSET:-}" || -n "${TRAIN_FRACTION:-}" || "${SPLIT_EMBARGO:-0}" != "0" ]]; then
      echo ""
      echo "ERROR: TRAIN_END_AT is registered without BASKET, fold variables or SPLIT_EMBARGO"
      echo "       (NEXT_TRAINING_PLAN.md §2 X29)."
      exit 1
    fi
  fi
  if [[ "${BASKET:-0}" != "0" && ( -n "${VAL_OFFSET:-}" || -n "${TRAIN_FRACTION:-}" || "${SPLIT_EMBARGO:-0}" != "0" ) ]]; then
    echo ""
    echo "ERROR: BASKET is registered without fold variables or SPLIT_EMBARGO"
    echo "       (NEXT_TRAINING_PLAN.md §2 X28)."
    exit 1
  fi

  # X27: Bybit's open interest is summed into the archive-filled series at the bar's close,
  # known 5 minutes after its stamp. Any other combination is refused before a VM exists.
  if [[ -n "${BYBIT_OI:-}" ]]; then
    if [[ -z "${ARCHIVE_OI:-}" || "${ARCHIVE_OI_SHIFT_MIN:-0}" != "5" || "${OI_JOIN_AT_CLOSE:-0}" != "1" \
          || "${BYBIT_OI_SHIFT_MIN:-5}" != "5" ]]; then
      echo ""
      echo "ERROR: BYBIT_OI needs ARCHIVE_OI set, ARCHIVE_OI_SHIFT_MIN=5, OI_JOIN_AT_CLOSE=1 and"
      echo "       BYBIT_OI_SHIFT_MIN unset or 5 (NEXT_TRAINING_PLAN.md §2 X27)."
      exit 1
    fi
  fi

  # OI_JOIN_AT_CLOSE reads the archive one bucket past the close unless the archive rows
  # are re-labelled (config.py; features.build_feature_frame refuses it too, but only after
  # the VM exists and the dump is restored). Refuse here, before anything is created.
  if [[ "${OI_JOIN_AT_CLOSE:-0}" == "1" && -n "${ARCHIVE_OI:-}" && "${ARCHIVE_OI_SHIFT_MIN:-0}" != "5" ]]; then
    echo ""
    echo "ERROR: OI_JOIN_AT_CLOSE=1 with ARCHIVE_OI set needs ARCHIVE_OI_SHIFT_MIN=5"
    echo "       (got '${ARCHIVE_OI_SHIFT_MIN:-0}'): unshifted archive rows joined at the bar's"
    echo "       close are a lookahead. WALKFORWARD_PROTOCOL.md §10.1."
    exit 1
  fi

  # A walk-forward fold is any run that moves the split (WALKFORWARD_PROTOCOL §1).
  # Such a run exists to be compared with the incumbent, so drift is fatal, not a note.
  _IS_FOLD=0
  [[ -n "${VAL_OFFSET:-}" || -n "${TRAIN_FRACTION:-}" ]] && _IS_FOLD=1

  # The list above pins the knobs the incumbent SET. A fold can also be voided by a
  # knob it sets that the incumbent left at its config.py default (HIDDEN_SIZE,
  # LABEL_MODE, LR, FEE_RATE_BPS, ...), and enumerating those one by one would rot.
  # So for a fold, invert it: anything forwarded that is not on this allowlist is
  # refused. The allowlist is the split itself, the seed, the recipe knobs checked
  # above, and two knobs that affect only throughput.
  if [[ "$_IS_FOLD" == "1" && "${ALLOW_RECIPE_DRIFT:-0}" != "1" ]]; then
    _FOLD_ALLOWED=" VAL_FRACTION VAL_OFFSET TRAIN_FRACTION SEED CANDLE_INTERVAL \
FEATURE_GROUPS PAIR_EMBED_DIM EARLY_STOP_PATIENCE NUM_WORKERS PREFETCH_FACTOR "
    _FOLD_EXTRA=""
    for _k in $FLUX_TRAIN_ENV_KEYS; do
      if [[ -n "${!_k:-}" && "$_FOLD_ALLOWED" != *" $_k "* ]]; then
        _FOLD_EXTRA+="    $_k=${!_k}"$'\n'
      fi
    done
    if [[ -n "$_FOLD_EXTRA" ]]; then
      echo ""
      echo "ERROR: this is a WALK-FORWARD FOLD, but knobs outside the incumbent recipe are"
      echo "       set on the launcher. WALKFORWARD_PROTOCOL.md §1: the split is the ONLY"
      echo "       thing a fold changes, so this run would not be comparable."
      echo ""
      printf '%s' "$_FOLD_EXTRA"
      echo ""
      echo "  Unset them, or — if the change is deliberate and pre-registered"
      echo "  (M3_PROTOCOL.md §0) — relaunch with ALLOW_RECIPE_DRIFT=1."
      exit 1
    fi
  fi

  if [[ -n "$_RECIPE_DRIFT" ]]; then
    if [[ "$_IS_FOLD" == "1" && "${ALLOW_RECIPE_DRIFT:-0}" != "1" ]]; then
      echo ""
      echo "ERROR: this is a WALK-FORWARD FOLD (VAL_OFFSET/TRAIN_FRACTION set) but the"
      echo "       recipe is NOT the incumbent's. WALKFORWARD_PROTOCOL.md §1 requires the"
      echo "       fold to change the split and NOTHING else, so this run would be void."
      echo ""
      printf '%s' "$_RECIPE_DRIFT"
      echo ""
      echo "  Fix — the full §5 command (VAL_OFFSET/SEED are the only parts that vary):"
      echo ""
      echo "    FEATURE_GROUPS=$FLUX_INCUMBENT_FEATURE_GROUPS CANDLE_INTERVAL=$FLUX_INCUMBENT_CANDLE_INTERVAL PAIR_EMBED_DIM=$FLUX_INCUMBENT_PAIR_EMBED_DIM EARLY_STOP_PATIENCE=$FLUX_INCUMBENT_EARLY_STOP_PATIENCE \\"
      echo "      TRAIN_HORIZONS=$FLUX_INCUMBENT_HORIZONS TRAIN_PRIMARY=$FLUX_INCUMBENT_PRIMARY \\"
      echo "      TRAIN_PAIRS=$FLUX_INCUMBENT_PAIRS \\"
      echo "      VAL_FRACTION=0.125 VAL_OFFSET=${VAL_OFFSET:-0.250} TRAIN_FRACTION=0.5 SEED=${SEED:-1} \\"
      echo "      ./scripts/gcp_train.sh --gpu $FLUX_INCUMBENT_EPOCHS $FLUX_INCUMBENT_SEQ_LEN"
      echo ""
      echo "  A fold that DELIBERATELY changes the recipe needs a fresh pre-registration"
      echo "  (M3_PROTOCOL.md §0); launch it with ALLOW_RECIPE_DRIFT=1 once that is written."
      exit 1
    fi
    # Not a fold: an experiment is SUPPOSED to differ. Say how, so the difference is
    # in the log and never has to be reconstructed from a checkpoint's meta later.
    echo "    recipe differs from the incumbent (T1) in:"
    printf '%s' "$_RECIPE_DRIFT"
    if [[ "$_IS_FOLD" == "1" ]]; then
      echo "    ALLOW_RECIPE_DRIFT=1 — fold drift accepted on the launcher's say-so."
    fi
  else
    echo "    recipe: incumbent (T1) exactly — 12 pairs, 5m, seq $FLUX_INCUMBENT_SEQ_LEN, horizons $FLUX_INCUMBENT_HORIZONS, primary ${FLUX_INCUMBENT_PRIMARY}m."
  fi
fi

# --- 0. sanity: bucket reachable -------------------------------------------------
if ! gcloud storage ls "$GCS_BUCKET" >/dev/null 2>&1; then
  echo "ERROR: bucket $GCS_BUCKET not accessible."
  echo "Create it once (same region as VMs):"
  echo "  gcloud storage buckets create $GCS_BUCKET --location=$GCP_REGION --uniform-bucket-level-access"
  exit 1
fi

# Resolve the eval-only checkpoint BEFORE spending a VM on it: a typo'd key would
# otherwise fail 15 minutes in, after the VM, the dump and the DB restore.
if [[ -n "$EVAL_ONLY_CKPT" ]]; then
  _MISSING=""
  _IFS_SAVE="$IFS"; IFS=','
  # shellcheck disable=SC2206
  _EVAL_URLS=($EVAL_ONLY_CKPT)
  IFS="$_IFS_SAVE"
  for _u in "${_EVAL_URLS[@]}"; do
    gcloud storage ls "$_u" >/dev/null 2>&1 || _MISSING="${_MISSING:+$_MISSING }$_u"
  done
  if [[ -n "$_MISSING" ]]; then
    echo "ERROR: --eval-only checkpoint(s) not found: $_MISSING"
    echo "Available checkpoints:"
    gcloud storage ls "$GCS_BUCKET/checkpoints/" 2>/dev/null | tail -20 || true
    exit 1
  fi
  echo "==> eval-only checkpoint OK: $EVAL_ONLY_CKPT"
fi

# --- 1. ensure train VM exists (create w/ cloud-platform scope) ------------------
echo ""
echo "==> ensure train VM $GCP_TRAIN_INSTANCE"
if gcloud compute instances describe "$GCP_TRAIN_INSTANCE" \
     --project="$GCP_PROJECT" --zone="$GCP_ZONE" >/dev/null 2>&1; then
  STATUS=$(gcloud compute instances describe "$GCP_TRAIN_INSTANCE" \
    --project="$GCP_PROJECT" --zone="$GCP_ZONE" --format='get(status)')
  # Check machine type matches (handles CPU↔GPU switch without manual delete)
  EXISTING_MACHINE=$(gcloud compute instances describe "$GCP_TRAIN_INSTANCE" \
    --project="$GCP_PROJECT" --zone="$GCP_ZONE" \
    --format='value(machineType)' | awk -F/ '{print $NF}')
  # GCE field is guestAccelerators (not "accelerators"). Wrong name → empty →
  # g2+L4 looked like a CPU VM and triggered false "machine mismatch" deletes.
  EXISTING_ACCEL=$(gcloud compute instances describe "$GCP_TRAIN_INSTANCE" \
    --project="$GCP_PROJECT" --zone="$GCP_ZONE" \
    --format='value(guestAccelerators[0].acceleratorType.basename())' 2>/dev/null || true)
  # g2 machine types always include an L4 even when guestAccelerators is sparse.
  if [[ -z "$EXISTING_ACCEL" && "$EXISTING_MACHINE" == g2-* ]]; then
    EXISTING_ACCEL="nvidia-l4"
  fi
  # Recreate only on CPU↔GPU switch, not GPU↔GPU (T4 n1 vs L4 g2 fallback).
  _MISMATCH=0
  if [[ "$EXISTING_MACHINE" != "$GCP_TRAIN_MACHINE" ]]; then
    if [[ "$_GPU_MODE" == "1" && -n "$EXISTING_ACCEL" ]]; then
      echo "    exists as GPU VM ($EXISTING_MACHINE + $EXISTING_ACCEL, status=$STATUS) → reuse"
    elif [[ "$_GPU_MODE" != "1" && -z "$EXISTING_ACCEL" ]]; then
      echo "    exists as CPU VM ($EXISTING_MACHINE, status=$STATUS) → reuse"
    else
      _MISMATCH=1
    fi
  fi
  if [[ "$_MISMATCH" == "1" ]]; then
    echo "    machine mismatch ($EXISTING_MACHINE ≠ $GCP_TRAIN_MACHINE) → deleting + recreating"
    gcloud compute instances delete "$GCP_TRAIN_INSTANCE" \
      --project="$GCP_PROJECT" --zone="$GCP_ZONE" --quiet
    # fall through to create below
  else
    # "exists as GPU/CPU VM" was already printed above if machine type differed
    if [[ "$EXISTING_MACHINE" == "$GCP_TRAIN_MACHINE" ]]; then
      echo "    exists (status=$STATUS)"
    fi
    if [[ "$STATUS" != "RUNNING" ]]; then
      if ! gcloud compute instances start "$GCP_TRAIN_INSTANCE" \
            --project="$GCP_PROJECT" --zone="$GCP_ZONE"; then
        echo "    start failed (likely GPU stockout) → delete + recreate in another zone"
        gcloud compute instances delete "$GCP_TRAIN_INSTANCE" \
          --project="$GCP_PROJECT" --zone="$GCP_ZONE" --quiet
        _VM_CREATED=0
      else
        _VM_CREATED=1
      fi
    else
      _VM_CREATED=1
    fi
  fi
else
  _VM_CREATED=0
fi

# If VM wasn't found in GCP_ZONE, search all zones in the region.
# Previous L4 fallback may have placed it in a different zone.
if [[ "${_VM_CREATED:-0}" == "0" && "$_GPU_MODE" == "1" ]]; then
  _FOUND_ZONE=$(gcloud compute instances list \
    --project="$GCP_PROJECT" \
    --filter="name=$GCP_TRAIN_INSTANCE" \
    --format="value(zone)" 2>/dev/null | head -1 || true)
  if [[ -n "$_FOUND_ZONE" ]]; then
    _FOUND_ZONE=$(basename "$_FOUND_ZONE")
    echo "    found $GCP_TRAIN_INSTANCE in $_FOUND_ZONE (not $GCP_ZONE) → adopting"
    GCP_ZONE="$_FOUND_ZONE"
    export GCP_ZONE
    STATUS=$(gcloud compute instances describe "$GCP_TRAIN_INSTANCE" \
      --project="$GCP_PROJECT" --zone="$GCP_ZONE" --format='get(status)')
    EXISTING_MACHINE=$(gcloud compute instances describe "$GCP_TRAIN_INSTANCE" \
      --project="$GCP_PROJECT" --zone="$GCP_ZONE" \
      --format='value(machineType)' | awk -F/ '{print $NF}')
    EXISTING_ACCEL=$(gcloud compute instances describe "$GCP_TRAIN_INSTANCE" \
      --project="$GCP_PROJECT" --zone="$GCP_ZONE" \
      --format='value(guestAccelerators[0].acceleratorType.basename())' 2>/dev/null || true)
    if [[ -z "$EXISTING_ACCEL" && "$EXISTING_MACHINE" == g2-* ]]; then
      EXISTING_ACCEL="nvidia-l4"
    fi
    echo "    exists ($EXISTING_MACHINE + ${EXISTING_ACCEL:-none}, status=$STATUS) → reuse"
    if [[ -n "$EXISTING_ACCEL" ]]; then
      GCP_TRAIN_MACHINE="$EXISTING_MACHINE"
      GCP_TRAIN_ACCELERATOR="type=${EXISTING_ACCEL},count=1"
    fi
    if [[ "$STATUS" != "RUNNING" ]]; then
      if ! gcloud compute instances start "$GCP_TRAIN_INSTANCE" \
            --project="$GCP_PROJECT" --zone="$GCP_ZONE"; then
        echo "    start failed (likely GPU stockout) → delete + recreate"
        gcloud compute instances delete "$GCP_TRAIN_INSTANCE" \
          --project="$GCP_PROJECT" --zone="$GCP_ZONE" --quiet
        _VM_CREATED=0
      else
        _VM_CREATED=1
      fi
    else
      _VM_CREATED=1
    fi
  fi
fi

if [[ "${_VM_CREATED:-0}" == "0" ]]; then
  # --- startup script (CPU or GPU) ---
  _STARTUP_CPU='#!/bin/bash
set -e
export DEBIAN_FRONTEND=noninteractive
rm -f /var/tmp/fluxtrader-docker-ready
apt-get -o DPkg::Lock::Timeout=300 update -y
apt-get -o DPkg::Lock::Timeout=300 install -y ca-certificates curl git tmux
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
. /etc/os-release
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
  > /etc/apt/sources.list.d/docker.list
apt-get -o DPkg::Lock::Timeout=300 update -y
apt-get -o DPkg::Lock::Timeout=300 install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
for u in $(ls /home 2>/dev/null); do usermod -aG docker "$u" || true; done
touch /var/tmp/fluxtrader-docker-ready
'

  _STARTUP_GPU='#!/bin/bash
set -e
export DEBIAN_FRONTEND=noninteractive
rm -f /var/tmp/fluxtrader-docker-ready

# --- Phase 1: Docker (runs every boot) ---
if ! command -v docker &>/dev/null; then
  apt-get -o DPkg::Lock::Timeout=300 update -y
  apt-get -o DPkg::Lock::Timeout=300 install -y ca-certificates curl git tmux
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  . /etc/os-release
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
    > /etc/apt/sources.list.d/docker.list
  apt-get -o DPkg::Lock::Timeout=300 update -y
  apt-get -o DPkg::Lock::Timeout=300 install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
fi

# --- Phase 2: NVIDIA driver (skip if already working) ---
if command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null; then
  touch /var/tmp/nvidia-driver-installed
elif [ ! -f /var/tmp/nvidia-driver-installed ]; then
  apt-get -o DPkg::Lock::Timeout=300 update -y
  apt-get -o DPkg::Lock::Timeout=300 install -y ubuntu-drivers-common
  DEBIAN_FRONTEND=noninteractive ubuntu-drivers install --no-oem
  touch /var/tmp/nvidia-driver-installed
  reboot
fi

# --- Phase 3: nvidia-container-toolkit + Docker GPU runtime ---
if ! nvidia-container-toolkit --version &>/dev/null 2>&1; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --batch --yes --no-tty --dearmor \
      -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL "https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list" \
    | sed "s#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g" \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get -o DPkg::Lock::Timeout=300 update -y
  apt-get -o DPkg::Lock::Timeout=300 install -y nvidia-container-toolkit
fi
# Reconfigure every boot once the driver is up. Docker 25+ --gpus uses CDI;
# missing /etc/cdi/nvidia.yaml → "no known GPU vendor found".
if command -v nvidia-smi &>/dev/null && nvidia-smi &>/dev/null \
    && command -v nvidia-ctk &>/dev/null; then
  mkdir -p /etc/cdi /var/run/cdi
  nvidia-ctk runtime configure --runtime=docker
  nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
  systemctl restart docker
fi

for u in $(ls /home 2>/dev/null); do usermod -aG docker "$u" || true; done
touch /var/tmp/fluxtrader-docker-ready
'

  # GPU mode: try multiple zones in the region for resource availability
  _GPU_ZONES=()
  if [[ "$_GPU_MODE" == "1" ]]; then
    _GPU_ZONES=($(gcloud compute zones list --project="$GCP_PROJECT" --filter="region=$GCP_REGION" --format="value(name)" 2>/dev/null | sort))
    # Move the preferred zone to the front
    _PREFERRED_ZONE="$GCP_ZONE"
    _GPU_ZONES=("$_PREFERRED_ZONE" "${_GPU_ZONES[@]/$_PREFERRED_ZONE/}")
    # Remove duplicates while preserving order
    _GPU_ZONES=($(echo "${_GPU_ZONES[@]}" | tr ' ' '\n' | awk '!seen[$0]++'))
  fi

  _create_vm() {
    local zone="$1"
    if [[ "$_GPU_MODE" == "1" ]]; then
      echo "    creating $GCP_TRAIN_MACHINE + $GCP_TRAIN_ACCELERATOR in $zone ..."
      gcloud compute instances create "$GCP_TRAIN_INSTANCE" \
        --project="$GCP_PROJECT" \
        --zone="$zone" \
        --machine-type="$GCP_TRAIN_MACHINE" \
        --accelerator="$GCP_TRAIN_ACCELERATOR" \
        --maintenance-policy=TERMINATE \
        --image-family=ubuntu-2204-lts \
        --image-project=ubuntu-os-cloud \
        --boot-disk-size=50GB \
        --boot-disk-type=pd-balanced \
        --scopes=cloud-platform \
        --tags=fluxtrader-train \
        --metadata=startup-script="$_STARTUP_GPU"
    else
      echo "    creating $GCP_TRAIN_MACHINE in $zone ..."
      gcloud compute instances create "$GCP_TRAIN_INSTANCE" \
        --project="$GCP_PROJECT" \
        --zone="$zone" \
        --machine-type="$GCP_TRAIN_MACHINE" \
        --image-family=ubuntu-2204-lts \
        --image-project=ubuntu-os-cloud \
        --boot-disk-size=50GB \
        --boot-disk-type=pd-balanced \
        --scopes=cloud-platform \
        --tags=fluxtrader-train \
        --metadata=startup-script="$_STARTUP_CPU"
    fi
  }

  if [[ "$_GPU_MODE" == "1" && ${#_GPU_ZONES[@]} -gt 0 ]]; then
    # Retry the full T4→L4 sweep across all zones; GPUs are often briefly
    # unavailable while other preemptible/spot VMs churn.
    _GPU_MAX_RETRIES="${GPU_MAX_RETRIES:-5}"
    _GPU_RETRY_DELAY="${GPU_RETRY_DELAY:-30}"
    _VM_CREATED=0
    for _attempt in $(seq 1 $_GPU_MAX_RETRIES); do
      if [[ "$_attempt" -gt 1 ]]; then
        echo ""
        echo "==> retry $_attempt/$_GPU_MAX_RETRIES (waiting ${_GPU_RETRY_DELAY}s) ..."
        sleep "$_GPU_RETRY_DELAY"
      fi

      echo "==> trying T4 across ${#_GPU_ZONES[@]} zones ..."
      for _zone in "${_GPU_ZONES[@]}"; do
        if _create_vm "$_zone"; then
          GCP_ZONE="$_zone"
          export GCP_ZONE
          _VM_CREATED=1
          break 2
        fi
        echo "    → zone $_zone unavailable"
      done

      echo "==> T4 exhausted, trying L4 (g2-standard-4) ..."
      _L4_MACHINE="g2-standard-4"
      _L4_ACCELERATOR="type=nvidia-l4,count=1"
      # g2 machine types are NOT available in every zone of a region (e.g.
      # us-central1 only in a/b/c, not f). Build the L4 zone list from zones
      # that actually offer g2-standard-4, so we don't burn create attempts on
      # "machine type does not exist" errors.
      # Keep the preferred zone first; drop zones that don't offer g2-standard-4.
      _L4_ZONES=()
      for _zone in "${_GPU_ZONES[@]}"; do
        if gcloud compute machine-types list \
             --project="$GCP_PROJECT" \
             --filter="name=$_L4_MACHINE AND zone=$_zone" \
             --format="value(name)" 2>/dev/null | grep -q "$_L4_MACHINE"; then
          _L4_ZONES+=("$_zone")
        else
          echo "    skip $_zone (no $_L4_MACHINE)"
        fi
      done
      for _zone in "${_L4_ZONES[@]}"; do
        [[ -n "$_zone" ]] || continue
        echo "    creating $_L4_MACHINE + $_L4_ACCELERATOR in $_zone ..."
        if gcloud compute instances create "$GCP_TRAIN_INSTANCE" \
            --project="$GCP_PROJECT" \
            --zone="$_zone" \
            --machine-type="$_L4_MACHINE" \
            --accelerator="$_L4_ACCELERATOR" \
            --maintenance-policy=TERMINATE \
            --image-family=ubuntu-2204-lts \
            --image-project=ubuntu-os-cloud \
            --boot-disk-size=50GB \
            --boot-disk-type=pd-balanced \
            --scopes=cloud-platform \
            --tags=fluxtrader-train \
            --metadata=startup-script="$_STARTUP_GPU"; then
          GCP_ZONE="$_zone"
          export GCP_ZONE
          GCP_TRAIN_MACHINE="$_L4_MACHINE"
          GCP_TRAIN_ACCELERATOR="$_L4_ACCELERATOR"
          _VM_CREATED=1
          echo "    → L4 available in $_zone"
          break 2
        fi
        echo "    → zone $_zone unavailable"
      done
    done
    if [[ "$_VM_CREATED" == "0" ]]; then
      echo "ERROR: Could not create GPU VM (T4 or L4) in any zone in $GCP_REGION after $_GPU_MAX_RETRIES attempts."
      echo "Set GPU_MAX_RETRIES=$((_GPU_MAX_RETRIES + 2)) GPU_RETRY_DELAY=60 to keep trying."
      exit 1
    fi
  else
    _create_vm "$GCP_ZONE"
  fi
fi

echo "==> waiting for SSH ..."
# GPU first boot is slower (driver install + reboot): 120 × 5s = 10 min
_SSH_TRIES=40
if [[ "$_GPU_MODE" == "1" ]]; then _SSH_TRIES=120; fi
for _ in $(seq 1 $_SSH_TRIES); do
  if gssh "$GCP_TRAIN_INSTANCE" "echo ok" "$GCP_ZONE" >/dev/null 2>&1; then break; fi
  sleep 5
done
echo "==> waiting for Docker (first boot 1-3 min; GPU first boot 5-10 min) ..."
# GPU: driver install -> reboot -> container toolkit -> docker restart -> up to 10 min
_DOCKER_TRIES=60
if [[ "$_GPU_MODE" == "1" ]]; then _DOCKER_TRIES=120; fi
for i in $(seq 1 $_DOCKER_TRIES); do
  if gssh "$GCP_TRAIN_INSTANCE" "docker compose version" "$GCP_ZONE" >/dev/null 2>&1; then
    echo "    Docker OK"; break
  fi
  if [[ "$i" -eq $_DOCKER_TRIES ]]; then echo "ERROR: Docker not ready."; exit 1; fi
  sleep 5
done
# The first-boot startup script may still be running (driver/toolkit installs
# hold the dpkg lock). Wait for its completion marker before any apt work.
echo "==> waiting for first-boot setup to finish ..."
for i in $(seq 1 120); do
  if gssh "$GCP_TRAIN_INSTANCE" "test -f /var/tmp/fluxtrader-docker-ready" "$GCP_ZONE" >/dev/null 2>&1; then
    echo "    first-boot setup done"; break
  fi
  if [[ "$i" -eq 120 ]]; then echo "    WARN: setup marker missing after 600s; continuing"; fi
  sleep 5
done
gssh "$GCP_TRAIN_INSTANCE" \
  "sudo usermod -aG docker \$USER; sudo chmod 666 /var/run/docker.sock 2>/dev/null || true; command -v git >/dev/null || sudo apt-get -o DPkg::Lock::Timeout=300 install -y git; command -v tmux >/dev/null || sudo apt-get -o DPkg::Lock::Timeout=300 install -y tmux" \
  "$GCP_ZONE"

if [[ "$_GPU_MODE" == "1" ]]; then
  echo "==> waiting for GPU driver (nvidia-smi) ..."
  _GPU_TRIES=120
  for i in $(seq 1 $_GPU_TRIES); do
    if gssh "$GCP_TRAIN_INSTANCE" "nvidia-smi" "$GCP_ZONE" >/dev/null 2>&1; then
      echo "    GPU OK (already installed — skipped driver install)"
      break
    fi
    if [[ "$i" -eq $_GPU_TRIES ]]; then
      echo "ERROR: nvidia-smi not available after $((_GPU_TRIES * 5))s."
      echo "GPU driver may not have installed. Try stopping and starting the VM:"
      echo "  gcloud compute instances stop $GCP_TRAIN_INSTANCE --zone=$GCP_ZONE --project=$GCP_PROJECT"
      echo "  gcloud compute instances start $GCP_TRAIN_INSTANCE --zone=$GCP_ZONE --project=$GCP_PROJECT"
      exit 1
    fi
    sleep 5
  done
  gssh "$GCP_TRAIN_INSTANCE" "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" "$GCP_ZONE"
  # Host driver OK is not enough: Docker must see the GPU. Fix CDI/runtime if needed.
  echo "==> ensuring Docker can access GPU ..."
  gssh "$GCP_TRAIN_INSTANCE" "set -e
    sudo mkdir -p /etc/cdi /var/run/cdi
    if ! command -v nvidia-ctk >/dev/null 2>&1; then
      curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey -o /tmp/nvidia-container-toolkit.asc
      sudo gpg --batch --yes --no-tty --dearmor \
        -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
        /tmp/nvidia-container-toolkit.asc
      curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
        | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
      sudo apt-get -o DPkg::Lock::Timeout=300 update -y
      sudo apt-get -o DPkg::Lock::Timeout=300 install -y nvidia-container-toolkit
    fi
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
    sudo systemctl restart docker
    for i in \$(seq 1 30); do docker info >/dev/null 2>&1 && break; sleep 1; done
    sudo chmod 666 /var/run/docker.sock 2>/dev/null || true
    # Prefer nvidia runtime — Docker 25+ --gpus goes through CDI and fails when
    # specs are missing: 'failed to discover GPU vendor from CDI'.
    if docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
         nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi; then
      echo '    docker GPU OK (runtime=nvidia)'
    elif docker run --rm --gpus all \
         nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi; then
      echo '    docker GPU OK (--gpus all)'
    else
      echo 'ERROR: host nvidia-smi OK but Docker cannot see GPU'
      ls -la /etc/cdi/ 2>/dev/null || true
      exit 1
    fi
  " "$GCP_ZONE"
fi

# --- 2. shared async dump: always-on -> bucket ---------------------------------
# ensure_dump (gcp_common.sh) reuses the always-on VM's cached dump when fresh
# (≤ DUMP_MAX_AGE_MIN) and otherwise regenerates it in a detached tmux session
# 'fluxtdump', so the launcher never blocks on pg_dump+gzip. The remote job
# polls for dumps/latest.sql.gz and snapshots it as dumps/$RUN_ID.sql.gz.
echo ""
ensure_dump

# --- 3. write remote self-cleaning job and launch in tmux ------------------------
# Mac-side values are injected as a small exported prelude; the quoted heredoc
# body then runs verbatim on the VM (so $SELF / metadata stay literal).
echo ""
echo "==> launching self-cleaning train job in remote tmux 'fluxtrain'"
gssh "$GCP_TRAIN_INSTANCE" "cat > \$HOME/run_flux_train.sh <<PRELUDE
#!/bin/bash
export RUN_ID='$RUN_ID'
export GCS_BUCKET='$GCS_BUCKET'
export GIT_REMOTE='$GIT_REMOTE'
export GIT_REF='$GIT_REF'
export REMOTE_REPO_NAME='$REMOTE_REPO_NAME'
export EPOCHS='$EPOCHS'
export SEQ_LEN='$SEQ_LEN'
export HORIZONS='$HORIZONS'
export PRIMARY='$PRIMARY'
export QUANTILE_HEAD='$QUANTILE_HEAD'
export QUANTILE_LEVELS='$QUANTILE_LEVELS'
export QUANTILE_LOSS_WEIGHT='$QUANTILE_LOSS_WEIGHT'
export TRAIN_DEVICE='$TRAIN_DEVICE'
export PAIRS_FLAG='$PAIRS_FLAG'
export KEEP_VM='$KEEP_VM'
export EVAL_ONLY_CKPT='$EVAL_ONLY_CKPT'
export MODEL_VOLUME_NAME='$MODEL_VOLUME_NAME'
export FLUX_SHM_SIZE='$FLUX_SHM_SIZE'
export GCP_ZONE='$GCP_ZONE'
export GCP_TRAIN_ACCELERATOR='$GCP_TRAIN_ACCELERATOR'
export FLUX_TRAIN_ENV_KEYS='$FLUX_TRAIN_ENV_KEYS'
$FLUX_TRAIN_ENV_EXPORTS
PRELUDE
cat >> \$HOME/run_flux_train.sh << 'ENDSCRIPT'
set -Eeuo pipefail
LOG=\$HOME/train_m2.log
: > \"\$LOG\"
exec > >(tee -a \"\$LOG\") 2>&1

meta() { curl -s -H 'Metadata-Flavor: Google' \"http://metadata.google.internal/computeMetadata/v1/instance/\$1\"; }

finish() {
  local status=\"\$1\"
  echo \"=== finish: \$status \$(date -u) ===\"
  gcloud storage cp \"\$LOG\" \"\$GCS_BUCKET/logs/\$RUN_ID.log\" || true
  printf '{\"status\":\"%s\",\"git_sha\":\"%s\",\"run\":\"%s\",\"ended\":\"%s\",\"zone\":\"%s\",\"accelerator\":\"%s\"}\n' \
    \"\$status\" \"\${GIT_SHA:-}\" \"\$RUN_ID\" \"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\" \"\$GCP_ZONE\" \"\$GCP_TRAIN_ACCELERATOR\" > /tmp/status.json
  gcloud storage cp /tmp/status.json \"\$GCS_BUCKET/status/\$RUN_ID.json\" || true
  gcloud storage cp /tmp/status.json \"\$GCS_BUCKET/status/latest.json\" || true

  local self zone
  self=\"\$(meta name)\"
  zone=\"\$(basename \"\$(meta zone)\")\"
  if [[ \"\${KEEP_VM:-0}\" == \"1\" ]]; then
    echo \"KEEP_VM=1 → leaving VM \$self running\"; return 0
  fi
  if [[ \"\$status\" == \"DONE\" ]]; then
    echo \"success → deleting self (\$self)\"
    gcloud compute instances delete \"\$self\" --zone=\"\$zone\" --quiet || true
  else
    echo \"failure → stopping self (\$self) for debugging\"
    gcloud compute instances stop \"\$self\" --zone=\"\$zone\" --quiet || true
  fi
}
trap 'code=\$?; finish \"\$([[ \$code -eq 0 ]] && echo DONE || echo FAILED)\"' EXIT

# Publish a RUNNING marker immediately so gcp_status.sh reflects THIS run while it
# trains, instead of showing the previous run's stale DONE until the finish trap.
printf '{\"status\":\"RUNNING\",\"git_sha\":\"%s\",\"run\":\"%s\",\"started\":\"%s\",\"zone\":\"%s\",\"accelerator\":\"%s\"}\n' \
  \"\${GIT_SHA:-}\" \"\$RUN_ID\" \"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\" \"\$GCP_ZONE\" \"\$GCP_TRAIN_ACCELERATOR\" > /tmp/status.json
gcloud storage cp /tmp/status.json \"\$GCS_BUCKET/status/\$RUN_ID.json\" || true
gcloud storage cp /tmp/status.json \"\$GCS_BUCKET/status/latest.json\" || true

echo \"=== train start \$(date -u) run=\$RUN_ID ===\"

echo \"=== checkout \$GIT_REMOTE @ \$GIT_REF ===\"
# Docker containers run as root and leave root-owned files (e.g. __pycache__
# *.pyc) in the bind-mounted repo. A plain 'rm -rf' as the non-root user then
# fails with 'Permission denied', which aborts the whole job under 'set -e'.
# Use sudo so the stale checkout is always removable.
sudo rm -rf \$HOME/\$REMOTE_REPO_NAME
git clone --branch \"\$GIT_REF\" \"\$GIT_REMOTE\" \$HOME/\$REMOTE_REPO_NAME \
  || git clone \"\$GIT_REMOTE\" \$HOME/\$REMOTE_REPO_NAME
cd \$HOME/\$REMOTE_REPO_NAME
git checkout \"\$GIT_REF\"
GIT_SHA=\"\$(git rev-parse HEAD)\"
echo \"git_sha=\$GIT_SHA\"

echo \"=== wait for dump (async refresh on $GCP_ALWAYS_ON, cache ≤ ${DUMP_MAX_AGE_MIN}m) ===\"
mkdir -p \$HOME/fluxtrader-train-export
for i in \$(seq 1 ${DUMP_POLL_TRIES}); do
  if gcloud storage ls \"\$GCS_BUCKET/dumps/latest.sql.gz\" >/dev/null 2>&1; then break; fi
  if [[ \"\$i\" -eq ${DUMP_POLL_TRIES} ]]; then
    echo 'ERROR: dump not ready after polling — check async job:'
    echo \"  tmux attach -t fluxtdump on $GCP_ALWAYS_ON\"
    exit 1
  fi
  sleep ${DUMP_POLL_SLEEP}
done
gcloud storage cp \"\$GCS_BUCKET/dumps/latest.sql.gz\" \$HOME/fluxtrader-train-export/fluxtrader_train.sql.gz
echo \"    dump ready → \$HOME/fluxtrader-train-export/fluxtrader_train.sql.gz\"
gcloud storage cp \"\$GCS_BUCKET/dumps/latest.sql.gz\" \"\$GCS_BUCKET/dumps/\$RUN_ID.sql.gz\"

echo \"=== reset + restore postgres on TRAIN vm ===\"
docker compose down -v || true
docker compose up -d postgres
for i in \$(seq 1 60); do docker compose exec -T postgres pg_isready -U fluxtrader && break; sleep 2; done
for i in \$(seq 1 30); do docker compose exec -T postgres psql -U fluxtrader -d fluxtrader -c 'SELECT 1' >/dev/null 2>&1 && break; sleep 2; done
sleep 2
gunzip -c \$HOME/fluxtrader-train-export/fluxtrader_train.sql.gz \
  | docker compose exec -T postgres psql -U fluxtrader -d fluxtrader -v ON_ERROR_STOP=0

CANDLES=\$(docker compose exec -T postgres psql -U fluxtrader -d fluxtrader -At -c \"SELECT count(*) FROM candles;\" 2>/dev/null | tr -d '[:space:]' || true)
BOOK=\$(docker compose exec -T postgres psql -U fluxtrader -d fluxtrader -At -c \"SELECT count(*) FROM orderbook_snapshots;\" 2>/dev/null | tr -d '[:space:]' || true)
echo \"candles=\$CANDLES book=\$BOOK\"
if ! [[ \"\$CANDLES\" =~ ^[0-9]+\$ ]] || [[ \"\$CANDLES\" -lt 1000 ]]; then echo \"ERROR: restore failed (candles=\$CANDLES)\"; exit 1; fi
if ! [[ \"\$BOOK\" =~ ^[0-9]+\$ ]] || [[ \"\$BOOK\" -lt 100 ]]; then echo \"ERROR: restore failed (book=\$BOOK)\"; exit 1; fi

docker volume create \$MODEL_VOLUME_NAME >/dev/null 2>&1 || true

# X8: ARCHIVE_OI names the archive open-interest parquet. On the launcher it is a gs://
# path; here it is fetched next to the train code (bind-mounted at /workspace/train) and
# re-pointed at the container path BEFORE the generic passthrough reads it.
if [[ -n \"\${ARCHIVE_OI:-}\" ]]; then
  if [[ \"\$ARCHIVE_OI\" == gs://* ]]; then
    mkdir -p \$HOME/\$REMOTE_REPO_NAME/ml/train/output/archive
    gcloud storage cp \"\$ARCHIVE_OI\" \$HOME/\$REMOTE_REPO_NAME/ml/train/output/archive/
    export ARCHIVE_OI=\"/workspace/train/output/archive/\$(basename \"\$ARCHIVE_OI\")\"
  fi
  echo \"=== ARCHIVE_OI (X8) -> \$ARCHIVE_OI ===\"
fi
# X27: BYBIT_OI names Bybit's open-interest parquet; same handling.
if [[ -n \"\${BYBIT_OI:-}\" ]]; then
  if [[ \"\$BYBIT_OI\" == gs://* ]]; then
    mkdir -p \$HOME/\$REMOTE_REPO_NAME/ml/train/output/archive
    gcloud storage cp \"\$BYBIT_OI\" \$HOME/\$REMOTE_REPO_NAME/ml/train/output/archive/
    export BYBIT_OI=\"/workspace/train/output/archive/\$(basename \"\$BYBIT_OI\")\"
  fi
  echo \"=== BYBIT_OI (X27) -> \$BYBIT_OI ===\"
fi
# X8c: ARCHIVE_DEPTH names the reduced bookDepth parquet; same handling.
if [[ -n \"\${ARCHIVE_DEPTH:-}\" ]]; then
  if [[ \"\$ARCHIVE_DEPTH\" == gs://* ]]; then
    mkdir -p \$HOME/\$REMOTE_REPO_NAME/ml/train/output/archive
    gcloud storage cp \"\$ARCHIVE_DEPTH\" \$HOME/\$REMOTE_REPO_NAME/ml/train/output/archive/
    export ARCHIVE_DEPTH=\"/workspace/train/output/archive/\$(basename \"\$ARCHIVE_DEPTH\")\"
  fi
  echo \"=== ARCHIVE_DEPTH (X8c) -> \$ARCHIVE_DEPTH ===\"
fi
# X14: ARCHIVE_PREM names the reduced mark/index premium parquet; same handling.
if [[ -n \"\${ARCHIVE_PREM:-}\" ]]; then
  if [[ \"\$ARCHIVE_PREM\" == gs://* ]]; then
    mkdir -p \$HOME/\$REMOTE_REPO_NAME/ml/train/output/archive
    gcloud storage cp \"\$ARCHIVE_PREM\" \$HOME/\$REMOTE_REPO_NAME/ml/train/output/archive/
    export ARCHIVE_PREM=\"/workspace/train/output/archive/\$(basename \"\$ARCHIVE_PREM\")\"
  fi
  echo \"=== ARCHIVE_PREM (X14) -> \$ARCHIVE_PREM ===\"
fi

# --- GPU vs CPU docker runner ------------------------------------------------
if [[ \"\$TRAIN_DEVICE\" == \"cuda\" ]]; then
  echo \"=== Docker GPU opts ===\"
  # --gpus all breaks on Docker 25+ when CDI specs are stale/missing.
  # nvidia runtime injects devices without Docker's CDI discovery path.
  _GPU_OPTS=\"--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all\"
  if ! docker run --rm \$_GPU_OPTS nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi >/dev/null 2>&1; then
    echo \"runtime=nvidia failed → refreshing CDI + trying --gpus all\"
    sudo mkdir -p /etc/cdi /var/run/cdi
    sudo nvidia-ctk runtime configure --runtime=docker || true
    sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml || true
    _GPU_OPTS=\"--gpus all\"
    docker run --rm \$_GPU_OPTS nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
  fi

  if docker image inspect ml_trainer_gpu >/dev/null 2>&1; then
    echo \"=== GPU image ml_trainer_gpu already present (skip rebuild) ===\"
  else
    echo \"=== building GPU image (Dockerfile.train.gpu) ===\"
    docker build -t ml_trainer_gpu -f ml/train/Dockerfile.train.gpu ml/train
  fi

  # compose run lacks GPU passthrough — plain docker run + bind-mount train code
  # --shm-size: see FLUX_SHM_SIZE in gcp_common.sh for why this is required and
  # how to size it. Docker's 64MB default kills the DataLoader workers with SIGBUS.
  _DOCKER_GPU_RUN=\"docker run \$_GPU_OPTS --rm --shm-size=\$FLUX_SHM_SIZE --network trading_agent_default\"
  _DOCKER_GPU_RUN=\"\$_DOCKER_GPU_RUN -v \$HOME/\$REMOTE_REPO_NAME/ml/train:/workspace/train\"
  _DOCKER_GPU_RUN=\"\$_DOCKER_GPU_RUN -v \$MODEL_VOLUME_NAME:/models\"
  _DOCKER_GPU_RUN=\"\$_DOCKER_GPU_RUN -e MODEL_DIR=/models\"
  _DOCKER_GPU_RUN=\"\$_DOCKER_GPU_RUN -e OUTPUT_DIR=/workspace/train/output\"
  _DOCKER_GPU_RUN=\"\$_DOCKER_GPU_RUN -e HORIZONS_MINUTES=\$HORIZONS\"
  _DOCKER_GPU_RUN=\"\$_DOCKER_GPU_RUN -e PRIMARY_HORIZON=\$PRIMARY\"
  _DOCKER_GPU_RUN=\"\$_DOCKER_GPU_RUN -e SEQ_LEN=\$SEQ_LEN\"
  _DOCKER_GPU_RUN=\"\$_DOCKER_GPU_RUN -e QUANTILE_HEAD=\$QUANTILE_HEAD\"
  _DOCKER_GPU_RUN=\"\$_DOCKER_GPU_RUN -e QUANTILE_LEVELS=\$QUANTILE_LEVELS\"
  _DOCKER_GPU_RUN=\"\$_DOCKER_GPU_RUN -e QUANTILE_LOSS_WEIGHT=\$QUANTILE_LOSS_WEIGHT\"
  _DOCKER_GPU_RUN=\"\$_DOCKER_GPU_RUN -e FLUX_GIT_SHA=\$GIT_SHA\"
  # Generic passthrough for tuning knobs (cost-aware selection, capacity, class
  # weighting, staleness caps, ...). Only forwarded when set on the launcher env,
  # so unset vars keep their config.py defaults. Add new knobs here when created.
  for _k in \$FLUX_TRAIN_ENV_KEYS; do
    _v=\"\${!_k:-}\"
    if [[ -n \"\$_v\" ]]; then _DOCKER_GPU_RUN=\"\$_DOCKER_GPU_RUN -e \$_k=\$_v\"; fi
  done
fi

# Same tuning-knob passthrough for the CPU (docker compose) path.
_CPU_ENV_OPTS=\"\"
for _k in \$FLUX_TRAIN_ENV_KEYS; do
  _v=\"\${!_k:-}\"
  if [[ -n \"\$_v\" ]]; then _CPU_ENV_OPTS=\"\$_CPU_ENV_OPTS -e \$_k=\$_v\"; fi
done

if [[ -n \"\${EVAL_ONLY_CKPT:-}\" ]]; then
  echo \"=== resolved knobs: EVAL-ONLY ckpt=\$EVAL_ONLY_CKPT device=\$TRAIN_DEVICE (seq_len/horizons/candles come from the checkpoint) ===\"
else
  echo \"=== resolved knobs: EPOCHS=\$EPOCHS SEQ_LEN=\$SEQ_LEN HORIZONS=\$HORIZONS PRIMARY=\$PRIMARY QUANTILE_HEAD=\$QUANTILE_HEAD PAIRS_FLAG='\$PAIRS_FLAG' ===\"
fi
# Echo every forwarded tuning knob so a silently-dropped env var (e.g. the R3
# TRAIN_PRIMARY that never took effect) is visible in the remote log, not just
# the launcher stdout we don't keep.
for _k in \$FLUX_TRAIN_ENV_KEYS; do
  _v=\"\${!_k:-}\"; if [[ -n \"\$_v\" ]]; then echo \"    knob \$_k=\$_v\"; fi
done
if [[ -n \"\${EVAL_ONLY_CKPT:-}\" ]]; then
  # --- EVAL-ONLY: re-score an existing checkpoint on today's eval code ---------
  # No training, and no write to checkpoints/latest.pt, so a re-score can never be
  # promoted by mistake. eval_m2.py reads seq_len / horizons / candle_interval from
  # the checkpoint's own meta, so today's config defaults cannot silently change
  # which experiment is being measured.
  echo \"=== EVAL-ONLY \$EVAL_ONLY_CKPT (skipping train_m2; latest.pt will NOT be touched) ===\"
  # One or more comma-separated keys. Several = ensemble: eval_m2.py averages the
  # members' per-bar probabilities. Each is staged under its own name so the log
  # names which files were combined.
  _IFS_SAVE=\"\$IFS\"; IFS=','
  _EVAL_URLS=(\$EVAL_ONLY_CKPT)
  IFS=\"\$_IFS_SAVE\"
  EVAL_CKPT=\"\"
  _i=0
  for _u in \"\${_EVAL_URLS[@]}\"; do
    _name=\"eval_target_\${_i}.pt\"
    echo \"    member \$_i: \$_u\"
    gcloud storage cp \"\$_u\" \$HOME/\$_name
    docker run --rm -v \$MODEL_VOLUME_NAME:/models -v \$HOME:/in alpine \
      sh -c \"cp /in/\$_name /models/\$_name\"
    EVAL_CKPT=\"\${EVAL_CKPT:+\$EVAL_CKPT,}/models/\$_name\"
    _i=\$((_i + 1))
  done
else
  echo \"=== train_m2 epochs=\$EPOCHS seq=\$SEQ_LEN horizons=\$HORIZONS primary=\$PRIMARY quantile_head=\$QUANTILE_HEAD device=\$TRAIN_DEVICE ===\"
  if [[ \"\$TRAIN_DEVICE\" == \"cuda\" ]]; then
    \$_DOCKER_GPU_RUN ml_trainer_gpu python train_m2.py --device cuda --epochs \$EPOCHS --seq-len \$SEQ_LEN \
      --horizons \$HORIZONS --primary \$PRIMARY \$PAIRS_FLAG
  else
    docker compose --profile ml run --rm \
      -e HORIZONS_MINUTES=\$HORIZONS -e PRIMARY_HORIZON=\$PRIMARY -e SEQ_LEN=\$SEQ_LEN \
      -e QUANTILE_HEAD=\$QUANTILE_HEAD -e QUANTILE_LEVELS=\$QUANTILE_LEVELS -e QUANTILE_LOSS_WEIGHT=\$QUANTILE_LOSS_WEIGHT \
      -e FLUX_GIT_SHA=\$GIT_SHA \$_CPU_ENV_OPTS \
      ml_trainer python train_m2.py --device cpu --epochs \$EPOCHS --seq-len \$SEQ_LEN \
        --horizons \$HORIZONS --primary \$PRIMARY \$PAIRS_FLAG
  fi
  EVAL_CKPT=/models/m2_multi.pt
fi

echo \"=== eval_m2 (\$EVAL_CKPT) ===\"
_EVAL_RC=0
if [[ \"\$TRAIN_DEVICE\" == \"cuda\" ]]; then
  \$_DOCKER_GPU_RUN ml_trainer_gpu python eval_m2.py --checkpoint \$EVAL_CKPT --device cuda \
    --gate 0.50,0.55,0.58,0.62,0.68,0.75 --dump-preds || _EVAL_RC=\$?
else
  docker compose --profile ml run --rm \
    -e HORIZONS_MINUTES=\$HORIZONS -e PRIMARY_HORIZON=\$PRIMARY -e SEQ_LEN=\$SEQ_LEN \$_CPU_ENV_OPTS \
    ml_trainer python eval_m2.py --checkpoint \$EVAL_CKPT --device cpu \
      --gate 0.50,0.55,0.58,0.62,0.68,0.75 --dump-preds || _EVAL_RC=\$?
fi
# A training run tolerates a failed eval (the checkpoint is still worth keeping and
# can be re-scored later). An eval-only run cannot: eval IS the job, so swallowing
# the failure would report DONE and delete the VM with nothing produced.
if [[ \"\$_EVAL_RC\" != \"0\" ]]; then
  if [[ -n \"\${EVAL_ONLY_CKPT:-}\" ]]; then
    echo \"ERROR: eval_m2 failed (rc=\$_EVAL_RC) — eval-only run has no other output\"
    exit 1
  fi
  echo \"WARNING: eval_m2 failed (rc=\$_EVAL_RC); pushing the trained checkpoint anyway\"
fi

# --- push eval artifacts (both modes) ------------------------------------------
# OUTPUT_DIR is /workspace/train/output in the container, which is the bind-mounted
# ml/train/output on the host for BOTH the GPU (docker run -v) and CPU (compose)
# runners. Uploading it means eval_m2.json and the per-bar dump survive the VM's
# self-delete, so offline analysis never needs the run to be re-done.
echo \"=== push eval artifacts to bucket ===\"
_OUT_DIR=\$HOME/\$REMOTE_REPO_NAME/ml/train/output
for _f in eval_m2.json eval_preds.parquet eval_preds.csv.gz history_m2.json; do
  if [[ -f \"\$_OUT_DIR/\$_f\" ]]; then
    if gcloud storage cp \"\$_OUT_DIR/\$_f\" \"\$GCS_BUCKET/eval/\$RUN_ID/\$_f\"; then
      echo \"    eval artifact → \$GCS_BUCKET/eval/\$RUN_ID/\$_f\"
    fi
  fi
done

if [[ -n \"\${EVAL_ONLY_CKPT:-}\" ]]; then
  echo \"=== eval-only: NOT pushing a checkpoint (latest.pt left untouched) ===\"
else
  echo \"=== push checkpoint to bucket ===\"
  docker run --rm -v \$MODEL_VOLUME_NAME:/models -v \$HOME:/out alpine \
    sh -c 'cp /models/m2_multi.pt /out/m2_multi.pt'
  CKPT_KEY=\"checkpoints/m2_multi_\${RUN_ID}_\${GIT_SHA:0:8}.pt\"
  gcloud storage cp \$HOME/m2_multi.pt \"\$GCS_BUCKET/\$CKPT_KEY\"
  gcloud storage cp \"\$GCS_BUCKET/\$CKPT_KEY\" \"\$GCS_BUCKET/checkpoints/latest.pt\"
  echo \"checkpoint → \$GCS_BUCKET/\$CKPT_KEY\"
fi

echo \"=== train finished \$(date -u) ===\"
# trap → finish DONE → uploads log+status, deletes VM
ENDSCRIPT
chmod +x \$HOME/run_flux_train.sh
tmux kill-session -t fluxtrain 2>/dev/null || true
tmux new-session -d -s fluxtrain \"bash \$HOME/run_flux_train.sh\"
echo 'tmux session fluxtrain started'
tmux ls
sleep 8
echo '--- log so far ---'
tail -n 30 \$HOME/train_m2.log 2>/dev/null || echo '(starting...)'
" "$GCP_ZONE"

echo ""
if [[ -n "$EVAL_ONLY_CKPT" ]]; then
  echo "OK — eval-only re-score started on $GCP_TRAIN_INSTANCE (run=$RUN_ID, device=$TRAIN_DEVICE)."
elif [[ "$_GPU_MODE" == "1" ]]; then
  echo "OK — GPU training started on $GCP_TRAIN_INSTANCE ($GCP_TRAIN_MACHINE + $GCP_TRAIN_ACCELERATOR) (run=$RUN_ID, device=cuda)."
else
  echo "OK — training started on $GCP_TRAIN_INSTANCE (run=$RUN_ID)."
fi
echo "The VM will DELETE itself on success, STOP itself on failure (KEEP_VM=$KEEP_VM)."
echo "Mac may sleep now. Monitor:  ./scripts/gcp_status.sh"
if [[ -n "$EVAL_ONLY_CKPT" ]]; then
  echo "When DONE, fetch the log:    ./scripts/gcp_logs.sh $RUN_ID --save"
  echo "Eval artifacts:              $GCS_BUCKET/eval/$RUN_ID/"
  echo "(no checkpoint is produced; checkpoints/latest.pt is untouched, so do NOT promote)"
else
  echo "When DONE:                   ./scripts/gcp_promote.sh"
fi
