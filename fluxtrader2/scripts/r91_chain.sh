#!/usr/bin/env bash
# R91's ONE session on F6 (docs/PLAN.md §8: R91, R93, R98, R99 with R104's rows, R106) — three chains on the work VM, each launched
# IN THE BACKGROUND from the laptop (bgsh blocks until the chain exits) and read before the next one starts:
#   ./fluxtrader2/scripts/vm.sh bgsh f6a 'bash scripts/r91_chain.sh lists'    # the member lists → output/f6/  (then: copy into ft2/, COMMIT, push)
#   ./fluxtrader2/scripts/vm.sh bgsh f6b 'bash scripts/r91_chain.sh data'     # the Data line, the cost rows, the features-only cover — no label
#   ./fluxtrader2/scripts/vm.sh bgsh f6c "FT2_COMMIT=$(git rev-parse --short HEAD) bash scripts/r91_chain.sh read"   # the build, then the reads in their registered order — ONCE (R110 last; it needs the commit's id)
# R108 (II), F6's NEXT SIXTY (ft2/f6next.py) — a fourth chain in two stages, AFTER `read` (its build waits for R106's ledger row):
#   ./fluxtrader2/scripts/vm.sh bgsh f6d 'bash scripts/r91_chain.sh nextlists'   # ranks 61–120 → output/f6/next60/  (then: copy into ft2/, COMMIT, push)
#   ./fluxtrader2/scripts/vm.sh bgsh f6e 'bash scripts/r91_chain.sh next'        # their Data line, cost rows, hourly sources, cover, build, book → described rows, NO gate, NO ledger row
# Logs: output/logs/f6a.log / f6b.log / f6c.log (the job's name differs from the steps'). A step that is done is skipped on a relaunch.
# `ft2 f6 …` refuses before 2027-04-01 10:00 UTC (decision DI1: the archive publishes March's funding file on 04-01, ≈ 08:30 UTC); the
# funding step fails without a funding row in F6's last day. The chain's exit (done or failed) arms a poweroff 30 minutes later; kill the
# `sudo poweroff` wrapper first if another chain follows.
set -euo pipefail
mkdir -p output/logs
trap 'nohup bash -c "sleep 1800; sudo poweroff" > /dev/null 2>&1 &' EXIT
step() {
  local name="$1"; shift
  if [[ -e "output/logs/$name.done" ]]; then echo "$(date -u +%H:%M:%S) skip  $name (done)"; return; fi
  local cmd="$*"
  echo "$(date -u +%H:%M:%S) start $name: ${cmd:0:160}"
  "$@" > "output/logs/$name.log" 2>&1
  touch "output/logs/$name.done"
  echo "$(date -u +%H:%M:%S) done  $name"
}
soft() {   # a registration's SECOND sentence (the maker on its own taker book): a void leaves the first standing and the chain goes on
  local name="$1"; shift
  if [[ -e "output/logs/$name.done" ]]; then echo "$(date -u +%H:%M:%S) skip  $name (done)"; return; fi
  echo "$(date -u +%H:%M:%S) start $name: $*"
  if "$@" > "output/logs/$name.log" 2>&1; then touch "output/logs/$name.done"; echo "$(date -u +%H:%M:%S) done  $name"
  else echo "$(date -u +%H:%M:%S) VOID  $name (exit $?) — see output/logs/$name.log; the chain goes on"; fi
}
ledger() { echo "$(date -u +%H:%M:%S) ledger: $(wc -l < output/backtest/confirmation_reads.csv) lines; F6 rows: $(grep -c ',F6,' output/backtest/confirmation_reads.csv || true)"; }
LISTS="ft2/screen_members_f6.csv ft2/screen_members_f6_coins.csv ft2/f6_contract_types.csv"
FILES="data/candles_5m_archive.parquet data/funding_archive.parquet data/metrics.parquet data/perp_mix_1h.parquet data/cost_daily_wide.parquet"
SRC="data/spot_1h.parquet data/coinbase_1h_members.parquet data/krw_1h_bithumb.parquet data/hl_funding_1h.parquet data/premium_1h.parquet data/wiki_views.parquet"
MODELS="ft2/r89_model.txt ft2/r98_model.txt ft2/r105_model.txt ft2/de3_recipe.json ft2/r103_guard.json ft2/cy1_coef.json"

case "${1:-}" in
  lists)
    step f6_lists python -u -m ft2 f6 lists
    tail -30 output/logs/f6_lists.log
    md5sum output/f6/screen_members_f6.csv output/f6/screen_members_f6_coins.csv output/f6/f6_contract_types.csv ;;
  data)
    echo "$(date -u +%H:%M:%S) lists: $(md5sum $LISTS | cut -c1-32 | tr '\n' ' ')"
    echo "$(date -u +%H:%M:%S) md5 before: $(md5sum $FILES | cut -c1-32 | tr '\n' ' ')"
    df -h --output=avail . | tail -1
    step f6_klines  python -u -m ft2 f6 klines
    step f6_funding python -u -m ft2 f6 funding
    step f6_metrics python -u -m ft2 f6 metrics
    step f6_mix     python -u -m ft2 f6 mix
    echo "$(date -u +%H:%M:%S) md5 after:  $(md5sum $FILES | cut -c1-32 | tr '\n' ' ')"
    # the cost rows: `costwide` writes its parquet whole for the names given — its rows are set aside and the file put back at once, then
    # merged into the table it replaced: overlapping rows identical or VOID (the first end-to-end check of `costwide` against CY1's rows)
    NAMES=$(python -c 'from ft2 import f6; print(" ".join(f6.names()))')
    echo "$(date -u +%H:%M:%S) cost names: $(echo $NAMES | wc -w); cost file before: $(md5sum data/cost_daily_wide.parquet | cut -c1-32)"
    cp -n data/cost_daily_wide.parquet data/cost_daily_wide_before_f6.parquet || true
    costwide_aside() {
      local rc=0
      python -u -m ft2 costwide --symbols $NAMES --start 2026-03-01 || rc=$?
      if [[ $rc -eq 0 ]]; then mv data/cost_daily_wide.parquet data/cost_daily_wide_f6_new.parquet; fi
      cp data/cost_daily_wide_before_f6.parquet data/cost_daily_wide.parquet
      return $rc
    }
    step f6_costwide costwide_aside
    step f6_costmerge python -u -m ft2 f6 costmerge data/cost_daily_wide_before_f6.parquet data/cost_daily_wide_f6_new.parquet data/cost_daily_wide.parquet
    echo "$(date -u +%H:%M:%S) cost file after: $(md5sum data/cost_daily_wide.parquet | cut -c1-32)"
    # the hourly sources, extended in time for the names their frozen lists keep (ft2/f6src.py) — SOFT: a step that fails puts its table
    # back and the source goes absent past its last stamp (R91's Forecast line); the build records each outcome
    echo "$(date -u +%H:%M:%S) md5 before: $(md5sum $SRC | cut -c1-32 | tr '\n' ' ')"
    for s in spot coinbase korea hl wiki; do soft "f6_src_$s" python -u -m ft2 f6 "$s"; done
    echo "$(date -u +%H:%M:%S) md5 after:  $(md5sum $SRC | cut -c1-32 | tr '\n' ' ')"
    python -c 'from ft2 import f6; print("hourly sources extended:", f6.src_line())'
    step f6_cover python -u -m ft2 f6 cover
    tail -40 output/logs/f6_cover.log
    echo "$(date -u +%H:%M:%S) F6_DATA_DONE" ;;
  read)
    echo "$(date -u +%H:%M:%S) md5: $(md5sum $LISTS $MODELS data/cost_daily_wide.parquet | cut -c1-32 | tr '\n' ' ')"
    ledger
    step f6_build python -u -m ft2 f6 build                         # validity (0)–(2), the ONE build, the three forecast files; no statistic
    step f6_r91   python -u -m ft2 f6 r91                           # R91: the gate, (R91, F6)
    soft f6_du1_r91 python -u -m ft2 f6 rowsdu1 r91                 # R118 (registered 2026-12-11): R91's positions against the decision day's own block — DESCRIBED, soft, no ledger row; after each hedged read's own step
    ledger
    step f6_r93_fetch  python -u -m ft2 allbook tapefetch --name r93
    step f6_r93_fetch2 python -u -m ft2 allbook tapefetch --name r93   # a second pass picks up transient errors; verified name-days are skipped
    step f6_r93   python -u -m ft2 allbook tape --name r93          # R93: the gate, (R93, F6)
    soft f6_du1_r93 python -u -m ft2 f6 rowsdu1 r93
    ledger
    step f6_r98   python -u -m ft2 f6 r98                           # R98 (B′)
    soft f6_du1_r98 python -u -m ft2 f6 rowsdu1 r98
    soft f6_r98_fetch  python -u -m ft2 allbook tapefetch --name r98
    soft f6_r98_fetch2 python -u -m ft2 allbook tapefetch --name r98
    soft f6_r98m  python -u -m ft2 allbook tape --name r98          # R98 (C′)
    soft f6_du1_r98m python -u -m ft2 f6 rowsdu1 r98m
    step f6_r99   python -u -m ft2 f6 r99                           # R99 (D)
    soft f6_du1_r99 python -u -m ft2 f6 rowsdu1 r99
    soft f6_r99_fetch  python -u -m ft2 allbook tapefetch --name r99
    soft f6_r99_fetch2 python -u -m ft2 allbook tapefetch --name r99
    soft f6_r99m  python -u -m ft2 allbook tape --name r99          # R99 (E)
    soft f6_du1_r99m python -u -m ft2 f6 rowsdu1 r99m
    soft f6_r104  python -u -m ft2 squeeze forward                  # R104's rows (no gate, no ledger row)
    ledger
    step f6_r106  python -u -m ft2 refit forward --fc89 output/allgbm/r91/forecast.parquet --fc98 output/allgbm/r98/forecast_f6.parquet   # R106: the coins' last read
    ledger
    # R110 (registered 2026-12-04): R109's stock-perpetual book ONCE on F6's 26 weekends — after R106, SOFT: a void leaves R91 … R108 standing.
    # It needs the commit's id (the VM holds no git tree): FT2_COMMIT in the launch line, or output/logs/commit.txt. Exit 3 is not a void:
    # the exchange's FAQ changed since 2026-12-04 and a person reads the diff first (nothing of these names is fetched yet) — then relaunch
    # this chain with FT2_R110_FAQ=none, or =YYYY-MM-DD (the first Saturday that is described only).
    export FT2_COMMIT="${FT2_COMMIT:-$(cat output/logs/commit.txt 2>/dev/null || true)}"
    soft f6_r110 python -u -m ft2 tradfi confirm
    if grep -q "STOPPED before any F6 bar" output/logs/f6_r110.log 2>/dev/null; then
      echo "$(date -u +%H:%M:%S) PAUSED f6_r110 (not a void) — the FAQ changed: read output/logs/f6_r110.log, then relaunch with FT2_R110_FAQ=none|YYYY-MM-DD"
    fi
    if grep -q "STOPPED before M" output/logs/f6_r110.log 2>/dev/null; then
      echo "$(date -u +%H:%M:%S) PAUSED f6_r110 (not a void, nothing spent) — validity (5): a funding hole the exchange's call did not fill; no relaunch word — a question for Vadim (output/logs/f6_r110.log)"
    fi
    ledger
    # R121 (registered 2026-12-22): R109's book on F6's Korean and Hong Kong weeknights — after R110's read, SOFT, two steps inside one
    # command (half E; half C only if E CLEARS). The launch line carries a person's words: FT2_R121_HOLIDAYS_KR and FT2_R121_HOLIDAYS_HK
    # (validity (3): `python scripts/r121_days.py` prints both from two stocks' own daily bar dates; _TW / _CN are optional). Exit 3 is not
    # a void — a word is missing (the holidays; a contract listed after 2026-12-22: FT2_R121_NEW; a changed FAQ: FT2_R121_FAQ) and nothing
    # of these names is fetched yet. Without R110's read it waits; after a VOID of R110, FT2_R121_R110=void is a person's word.
    # Half E was read EARLY (AMENDMENTS 1 and 2, scripts/r121e_chain.sh): its e_read.json is on this disk. CLEARS → this step reads C alone;
    # any other line → the Asian nights were parked then and nothing is run here. No e_read.json (E never read) → the label-free check, then
    # E and C in one step.
    if [[ -e output/tradfi/r121/e_read.json ]] && ! grep -q '"verdict": "CLEARS"' output/tradfi/r121/e_read.json; then
      echo "$(date -u +%H:%M:%S) CLOSED f6_r121 — half E's line is not CLEARS: C's gate is NOT READ"
    elif [[ -e output/tradfi/r110/read.json || "${FT2_R121_R110:-}" == "void" ]]; then
      if [[ ! -e output/tradfi/r121/e_read.json ]]; then soft f6_r121_check python -u -m ft2 tradfi ncheck; fi
      soft f6_r121 python -u -m ft2 tradfi nread
      if grep -q "R121 STOPPED before any bar" output/logs/f6_r121.log 2>/dev/null; then
        echo "$(date -u +%H:%M:%S) PAUSED f6_r121 (not a void) — a person's word is missing: read output/logs/f6_r121.log, then relaunch with it in the launch line"
      fi
    else
      echo "$(date -u +%H:%M:%S) WAITS f6_r121 — R110 has no read (after a void of R110: FT2_R121_R110=void in the launch line)"
    fi
    ledger
    # R110's AMENDMENT (registered 2026-12-22 12:45 UTC): R110's 26 weekends on the US stock perpetuals F6's list does NOT hold —
    # DESCRIBED rows only (no gate, no ledger row), SOFT, after f6_r121 whatever its line. It needs R110's row in the ledger; after a
    # VOID of R110, FT2_R110X_R110=void is a person's word. Its own fetch (≈ 40 minutes) goes to data/raw/external/binance_tradfi_outside/.
    soft f6_r110x python -u -m ft2 tradfi xread
    # R110's AMENDMENT (registered 2026-12-25): the positions that had NO MARKET — a book standing at the exchange's limit on a long
    # closure (decision EK) — from the archive's bookDepth: R110's M again without them. DESCRIBED rows only (no gate, no ledger row), SOFT,
    # after f6_r110x; it needs R110's read.json, cells and ledger row (without them it voids softly) and leaves all three byte for byte.
    # Its fetch (the names' depth files of each weekend's two days) goes to data/raw/external/binance_depth_weekend/.
    soft f6_r110lim python -u -m ft2 tradfi limread
    # The DESCRIBED rows of R91 / R93 / R98 / R99 (ft2/f6rows.py, written 2026-12-06) — after every gated sentence, each SOFT: they decide
    # nothing and write no ledger row; a table that cannot be made is printed VOID inside its file, a step that fails leaves every read
    # standing. rows99 makes R99's Described (c)(D) (R99's rule on R98's forecast → output/allbook/r99c/); its (E) needs the archive's
    # trades for those legs (data/r99c_tape/), then R93's maker on them. Tables: output/f6/rows/{r91,r93,r98,r99,r99e}.md
    soft f6_rows91 python -u -m ft2 f6 rows91
    soft f6_rows93 python -u -m ft2 f6 rows93
    soft f6_rows98 python -u -m ft2 f6 rows98
    soft f6_rows99 python -u -m ft2 f6 rows99
    soft f6_rows99_fetch  python -u -m ft2 f6 rows99fetch
    soft f6_rows99_fetch2 python -u -m ft2 f6 rows99fetch
    soft f6_rows99e python -u -m ft2 f6 rows99e
    ledger
    python -u -m ft2 f6 order
    echo "$(date -u +%H:%M:%S) F6_READ_DONE" ;;
  nextlists)
    echo "$(date -u +%H:%M:%S) member lists: $(md5sum $LISTS | cut -c1-32 | tr '\n' ' ')"
    step f6_n60_lists python -u -m ft2 f6 n60 lists                  # validity (1): its ranks 1–60 are the frozen member list row for row, or nothing is written
    tail -30 output/logs/f6_n60_lists.log
    md5sum output/f6/next60/screen_next60_f6.csv output/f6/next60/screen_next60_f6_coins.csv output/f6/next60/f6_next60_contract_types.csv ;;
  next)
    N60="ft2/screen_next60_f6.csv ft2/screen_next60_f6_coins.csv ft2/f6_next60_contract_types.csv"
    echo "$(date -u +%H:%M:%S) lists: $(md5sum $N60 | cut -c1-32 | tr '\n' ' ')"
    echo "$(date -u +%H:%M:%S) md5 before: $(md5sum $FILES $SRC | cut -c1-32 | tr '\n' ' ')"
    df -h --output=avail . | tail -1
    ledger
    step f6_n60_klines  python -u -m ft2 f6 n60 klines               # R91's Data line on these lists; before-copies tagged f6n (the member tier's new rows are old rows here)
    step f6_n60_funding python -u -m ft2 f6 n60 funding
    step f6_n60_metrics python -u -m ft2 f6 n60 metrics
    step f6_n60_mix     python -u -m ft2 f6 n60 mix
    NAMES=$(python -c 'from ft2 import f6next; print(" ".join(f6next.names()))')
    echo "$(date -u +%H:%M:%S) cost names: $(echo $NAMES | wc -w); cost file before: $(md5sum data/cost_daily_wide.parquet | cut -c1-32)"
    cp -n data/cost_daily_wide.parquet data/cost_daily_wide_before_f6n.parquet || true
    costwide_aside_n60() {
      local rc=0
      python -u -m ft2 costwide --symbols $NAMES --start 2026-03-01 || rc=$?
      if [[ $rc -eq 0 ]]; then mv data/cost_daily_wide.parquet data/cost_daily_wide_f6n_new.parquet; fi
      cp data/cost_daily_wide_before_f6n.parquet data/cost_daily_wide.parquet
      return $rc
    }
    step f6_n60_costwide costwide_aside_n60
    step f6_n60_costmerge python -u -m ft2 f6 n60 costmerge data/cost_daily_wide_before_f6n.parquet data/cost_daily_wide_f6n_new.parquet data/cost_daily_wide.parquet
    echo "$(date -u +%H:%M:%S) cost file after: $(md5sum data/cost_daily_wide.parquet | cut -c1-32)"
    for s in spot coinbase korea hl wiki; do soft "f6_n60_src_$s" python -u -m ft2 f6 n60 "$s"; done   # soft: a failed step puts its table back as THIS chain found it
    echo "$(date -u +%H:%M:%S) md5 after:  $(md5sum $FILES $SRC | cut -c1-32 | tr '\n' ' ')"
    step f6_n60_cover python -u -m ft2 f6 n60 cover
    step f6_n60_build python -u -m ft2 f6 n60 build                  # validity (2), the tier's ONE build, the frozen file's forecast; no statistic
    step f6_n60_book  python -u -m ft2 f6 n60 book                   # R99's rule on it; the tier's row and the 120 names' row for F6 — DESCRIBED, no gate
    soft f6_du1_n60 python -u -m ft2 f6 rowsdu1 n60               # R118: the next sixty's positions against that day's next-sixty block (the sixty's row is f6_du1_r99's)
    ledger
    cat output/f6/next60/rows.md
    echo "$(date -u +%H:%M:%S) F6_NEXT_DONE" ;;
  *) echo "usage: r91_chain.sh lists|data|read|nextlists|next"; exit 2 ;;
esac
