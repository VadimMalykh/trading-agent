defmodule FluxTrader.Trading.PolicyEngine do
  @moduledoc """
  Where the M3 policy is actually connected to something.

  Until this module existed the milestone's output lived only in `ml/train/m3/`: nothing
  called the policy, so M3_PLAN §6's last exit criterion — *the policy never bypasses hard
  `RiskManager` limits* — could not even be tested. This is the loop that closes it.

  ## The path a bar takes

      SignalEngine broadcast
        -> floor to the 5-minute bar grid          (one decision per bar, not one per poll)
        -> record in policy_bars                   (forward evidence + the drift diagnostic)
        -> Policy.decide/3                         (the rule, expressed once)
        -> RiskManager.check/1                     (hard limits — never bypassed)
        -> Executor.open/3                         (crossing; paper in simulation mode)
        ... four hours later ...
        -> Executor.close/2 -> RiskManager.release/0 + record_close/1

  ## The A/B, and why the two arms are not symmetric

  Two ledgers run at once on the same bars (M3_PLAN §2 M3-5 item 4):

    * **`policy`** — the top 2% by confidence rank, regime-sized 1/3..5/3, 4h hold. It goes
      through `RiskManager` on every mode including `simulation`, so the risk path is
      exercised continuously rather than only on the day someone flips to `auto`.
    * **`flat_size`** — **the same bars, at size 1.0**, same 4h hold, same measured crossing
      cost. It is a **measurement arm**: it never produces an order and never consumes risk
      budget, because a control that could be refused for lack of a slot would make the policy
      look better than it is by throttling only its competitor.

  Both are charged the same per-pair cost and both take their entry decision from the *same
  function*, so the only difference between the two ledgers is **the size ladder** — which is
  the thing M3-2 says is worth +8.6 bps on the worst window, and the difference between
  failing Tier 1 and passing it.

  ⚠️ The control was `signal_only` — every bar M2's own gate approves — until 2026-08-31. It
  was re-registered because it could not produce data: no bar had been gated since
  2026-06-29, so it stood at 0 trades against the policy arm's 12 with no end in sight. The
  full reasoning, and why this is a recorded re-registration rather than a quiet edit, is on
  `Policy.decide_flat/3`.

  ## The cut and the ladder are constants — read this before touching either

  🔴 Since **2026-08-31** this engine decides against `Policy.frozen_threshold/0` and
  `Policy.frozen_regime_edges/0`, both derived offline over the SERVED CHECKPOINT's whole
  evaluation split. It previously re-derived both live, over a trailing 14-day rank and a
  trailing 30-day quintile, and `docs/M3_FIDELITY_RESULTS.md` measured what that cost: the
  trailing cut took 2,316 trades against 1,773, **56% of them on bars the fixed cut
  rejects**, dropped net taker bps from **+15.03 to +8.62**, and took the worst window —
  the number M3-1 scores on — from **+0.25 to −8.88**.

  Two consequences that will look like faults and are not:

    * **There is no warmup.** A constant cut needs no population to rank against, so `warm`
      is true from the first bar and stays true. The old ~14-hour wait is gone.
    * **The policy will be silent for long stretches.** August 2026's confidence never
      exceeded 0.569 against a cut of 0.6319, so the rule takes nothing in a calm market —
      by design, since the edge lives in volatile bars. `skips.below_coverage` climbing while
      `decisions` stays empty is the system working.

  `Ledger.rolling_coverage_threshold/3` and `Regime`'s trailing edges still run, reported on
  `/api/health` as drift diagnostics. **Nothing routes either into a decision**, and
  `refresh_rolling_threshold/2` below carries the note about keeping it that way.

  ## The checkpoint-binding guard (2026-09-04, M3_PROTOCOL §9.5)

  Both constants belong to one checkpoint, `Policy.frozen_checkpoint_sha256/0`. Every tick
  asks `ml_inference` for the sha256 of the weights it actually loaded and compares. On a
  mismatch **no bar is entered on either arm** — each is counted under
  `skips.checkpoint_mismatch` — and `/api/health` reports `checkpoint_bound: false` with both
  hashes. If the hash cannot be read at all (inference down) bars are skipped as
  `checkpoint_unverified`; there are no signals in that state anyway. Bars are still
  recorded and due positions still close, so the guard never strands a hold. This is what
  makes "swap `m2_multi.pt` and forget the constants" fail loudly instead of silently — the
  2026-08-31 served-vs-scored defect, closed at the root.

  **The same guard binds the candle interval (2026-09-10).** The hash says which weights
  loaded, not what they were fed: from 2026-08-24 to 09-10 `ml_inference` built the 5m
  checkpoint's features from 1-minute candles (no `CANDLE_INTERVAL` in its environment,
  config default `1m`), the hash matched, and every live confidence sat ~0.05 below what the
  same bars score offline — the forward test took no trades. `/health` now reports
  `candle_interval`; it must equal `Policy.candle_interval/0` or entries are skipped as
  `interval_mismatch` (`interval_unverified` when the field is absent, i.e. an old serve).

  **The guard also requires `closed_bars_only: true`, and the engine decides each bar once
  (2026-09-11).** The forward test's first trade (ZEC, 2026-09-10 16:35) opened on a score
  `policy_bars` never recorded: the engine ticks every 30 s, `serve.py` was scoring the
  still-forming candle, so the same bar was scored 0.627 → 0.637 → 0.627 at three prices and
  the middle draw cleared the cut while the recorded first one did not. Offline, every bar is
  scored once, on closed candles. Now `serve.py` excludes the forming bar and reports it on
  `/health`; a serve that does not is skipped as `forming_bar_unverified`. And a bar is
  offered to the policy only on the tick that put it in `policy_bars` (`Ledger.record_bar/1`
  returns `:new` or `:seen`); every later re-score of the same `(pair, bar_ts)` is counted as
  `bar_already_recorded` and never decided, so the ledger row IS the score the policy acted
  on. See M3_FIDELITY_RESULTS §7.6.

  **The row is keyed on the served bar, and the exit on its bar too (2026-10-21,
  M3_5_INTEGRATION §4.5).** `bar_ts` was the wall clock floored to the grid; `serve.py` scores
  the last *settled* closed bar, so for the first two minutes of every bar the row stamped B
  carried the close of the bar that closed at B − 5 min (99.7 % of 57,515 rows) and the order
  went out ≈ 7 minutes after the price it was booked at (BOOK_WAVE2_PLAN §M1 Result). Now
  `predict.ex` carries `last_closed_bar_open_time` as `bar_open_time`, `to_bar/2` stamps
  `ts` with it, and the row is recorded and decided on the first tick that bar is served —
  settle + one inference cycle + one tick after its close, ≈ 1.5–2 min with the 40 s settle.
  `bar_ts` now equals the dump's `ts` and `candles.open_time`, so `price` is the close AT
  `bar_ts` + 5 min; `exit_after_ts` = `bar_ts` + 240 min is the exit bar's open and the
  position closes on the tick THAT bar is served, at its close (`close_due/3`), which is
  `fwd_ret_240`'s exit — bar for bar. A signal without the stamp is `signal_unusable`; a due
  trade whose exit bar is not yet served is `close_deferred_bar_pending`; after
  `@exit_bar_grace_s` without it the close falls back to the mark as `closed_at_mark`.

  Every opened row is stamped with the checkpoint and the ladder p80 in force
  (`paper_trades.checkpoint`, `.ladder_p80`), so the forward ledger is kept across swaps and
  scored per rule or pooled, instead of being truncated (§9.6).

  ## Coverage lives here, and only here

  §3.1 was an architectural decision and this is where it landed: `serve.py` gates, the app
  used to gate again, and if the policy gated too there would be three gates in series and
  the policy could never *widen* coverage — only ever see bars M2 had already approved.
  **The policy owns coverage.** The serve gate is recorded on every bar as a diagnostic and
  as the control arm's entry condition, and it filters nothing.

  ## The served universe is NOT the collection whitelist

  `Settings.get_whitelist/0` is the list of pairs the **collector** subscribes to. The
  policy's universe is a different thing and is pinned to
  `config :fluxtrader, :trading, served_pairs`. Since 2026-08-29 both hold the same twelve
  pairs, and they are still not the same setting: the whitelist must stay free to be WIDER,
  because collecting a pair costs a REST poll and a few MB a day while *not* collecting it
  is unrecoverable — order-book history begins the day the collector is pointed at a pair
  and never backfills.

  Two distinct things move when the policy's universe changes, and both are why this is a
  deliberate, documented edit rather than a tuning knob:

    * **the coverage cut.** "The top 2%" is a rank over a population, so adding pairs to
      that population changes the rule itself. At a fixed coverage a wider universe takes
      MORE trades, not better ones — T6 measured 3.05/day at twelve against 2.02 at eight.
      Whether the served coverage should instead be tightened to hold the trade count fixed
      (T6's count-matched cut is 0.01288) is a **separate question that needs its own
      pre-registration** under M3_PROTOCOL §0; it was deliberately not bundled into the
      universe change.
    * **the cost charged.** Every served pair must carry its own measured crossing cost, or
      `ExecCost.round_trip_bps/1` falls back to a number pooled over *other* pairs. This is
      what kept the universe at eight until 2026-08-29; M3-4's run had in fact measured all
      twelve, and ADAUSDT at 13.733 bps against the pooled 9.842 shows the fallback was a
      real 3.89 bps error and not a formality.

  🔴 **Do not change `served_pairs` while a forward test is accumulating trades.** It changes
  the rule, so the A/B would span two different policies — the same comparability break
  `docs/M3_4_PROTOCOL.md` §7 records for the trade-tape change. The 2026-08-29 widening was
  done deliberately before the first trade fired.

  🔴 Do not fix a mismatch here by narrowing the collection whitelist. That stops collection
  on the excluded pairs, and the resulting gap cannot be backfilled. (Learned the hard way on
  2026-08-28: narrowing the whitelist to the served eight halted `orderbook_snapshots` on
  ADA/AVAX/LINK/XRP for ~18 minutes before it was caught.)
  """
  use GenServer
  require Logger

  alias FluxTrader.Trading.{ExecCost, Executor, Ledger, LivePilot, Policy, Regime, RiskManager}

  @policy_arm "policy"
  @control_arm "flat_size"
  # Side arms (2026-09-21), outside the registered A/B — see `PaperTrade`. `explore_cov05`
  # is the same rule at the top-5% cut, paper; `live` mirrors each opened policy row on the
  # exchange at a small flat notional when `LivePilot` is enabled.
  @explore_arm "explore_cov05"
  @live_arm LivePilot.arm()
  @tick_ms 30_000
  @prune_every_ticks 2_880
  # A mark older than this is not good enough to close a position against.
  @stale_price_s 600
  # How long after `exit_after_ts` (the exit bar's open) a close waits for that bar to be
  # scored before falling back to the mark: the bar closes at +300 s, settles at
  # +CANDLE_SETTLE_S, and is served within one inference cycle (~90 s) and one tick (30 s).
  @exit_bar_grace_s 900
  # M3_5 §4.4: the arms whose timed exit the hold extension may move — the registered A/B
  # pair (so the two ledgers keep differing in size alone) and the pilot, which mirrors the
  # policy's exit as it mirrors its entry. `explore_cov05` is never extended: it is the arm
  # at the cut the extension itself uses.
  @extended_arms [@policy_arm, @control_arm, @live_arm]

  def start_link(opts), do: GenServer.start_link(__MODULE__, opts, name: __MODULE__)

  @doc "Everything /api/health needs from the policy loop."
  def status do
    GenServer.call(__MODULE__, :status, 10_000)
  catch
    :exit, _ -> %{ok: false, error: "policy engine unavailable"}
  end

  @doc "Run one decision cycle now, instead of waiting for the tick. Used by tests and ops."
  def refresh, do: GenServer.call(__MODULE__, :tick, 60_000)

  @impl true
  def init(opts) do
    Phoenix.PubSub.subscribe(FluxTrader.PubSub, "signals:live")

    # `:autotick` and the two source functions exist so an integration test can drive the
    # whole path — bar to ledger row — without a live inference service and without waiting
    # out the rank-window warmup. In production all three take their defaults.
    if Keyword.get(opts, :autotick, true), do: Process.send_after(self(), :tick, 10_000)

    {:ok,
     %{
       spec: Keyword.get(opts, :spec, Policy.spec()),
       autotick: Keyword.get(opts, :autotick, true),
       signals_fun: Keyword.get(opts, :signals_fun, &__MODULE__.default_signals/0),
       regime_fun: Keyword.get(opts, :regime_fun, &__MODULE__.default_regime/0),
       # Returns the sha256 `ml_inference` reports for the weights it loaded, or nil.
       checkpoint_fun: Keyword.get(opts, :checkpoint_fun, &__MODULE__.default_checkpoint/0),
       # Returns the candle interval `ml_inference` reports it builds features on, or nil.
       interval_fun: Keyword.get(opts, :interval_fun, &__MODULE__.default_interval/0),
       # Returns whether `ml_inference` reports it builds features on CLOSED candles only
       # (`closed_bars_only` on /health), or nil for a serve.py that predates that field.
       closed_bars_fun: Keyword.get(opts, :closed_bars_fun, &__MODULE__.default_closed_bars/0),
       # No entries for this long after boot. The collector backfills its candles pair by
       # pair for the first minutes of an app start, and the 2026-09-20 restart scored 7 of
       # the first tick's 12 bars on stale partial rows (acceptance replay, 2026-09-21).
       # Bars are still recorded; they are just never decided.
       boot_grace_s:
         Keyword.get(opts, :boot_grace_s, Application.get_env(:fluxtrader, :policy_boot_grace_s, 0)),
       started_at: DateTime.utc_now(),
       # M3_5 §4.4's hold extension. Off (the fifth start's rule) until its gate passes and
       # Vadim's word deploys the sixth start with POLICY_HOLD_EXTENSION=true.
       hold_extension:
         Keyword.get(opts, :hold_extension, Application.get_env(:fluxtrader, :policy_hold_extension, false)) == true,
       # M3_5 §4.6's hour filter (`Policy.entry_hours/0` as `ctx.entry_hours` on the A/B pair).
       # Off until its gate passes; `POLICY_HOUR_FILTER=true` only with the sixth start.
       hour_filter:
         Keyword.get(opts, :hour_filter, Application.get_env(:fluxtrader, :policy_hour_filter, false)) == true,
       # M3_5 §4.9's pair filter (`Policy.excluded_pairs/0` as `ctx.excluded_pairs` on the A/B
       # pair). Off until R6 passes at the sixth start's reading #4 and Vadim's word deploys it.
       pair_filter:
         Keyword.get(opts, :pair_filter, Application.get_env(:fluxtrader, :policy_pair_filter, false)) == true,
       checkpoint: nil,
       served_interval: nil,
       served_closed_bars: nil,
       checkpoint_bound: false,
       last_cut_exceeded_at: nil,
       # The oldest bar still retained — the anchor the retrain trigger falls back to when
       # NO bar has ever met the cut. See `retrain_trigger/1`.
       watching_since: nil,
       # The cut in force. A constant since the 2026-08-31 freeze, held in state rather than
       # read at each decision only so `status/0` reports the value this process is actually
       # deciding with, not the one its source says it should be.
       threshold: Policy.frozen_threshold(),
       # DIAGNOSTIC: the trailing-14d rank, which used to BE `threshold`. Never routed into
       # `Policy.decide/3`. See `Ledger.rolling_coverage_threshold/3`.
       rolling_threshold: nil,
       rolling_threshold_bars: 0,
       threshold_at: nil,
       prices: %{},
       decisions: %{},
       skips: %{},
       risk_rejections: %{},
       last_tick_at: nil,
       last_error: nil,
       ticks: 0
     }}
  end

  # A signal arriving between ticks only updates the mark. Decisions are taken on the tick so
  # that the whole bar is scored against one threshold rather than a moving one.
  @impl true
  def handle_info({:signal, %{symbol: sym, price: price}}, state) when is_number(price) do
    Executor.mark(sym, price)
    {:noreply, put_in(state.prices[sym], {price, DateTime.utc_now()})}
  end

  def handle_info({:signal, _}, state), do: {:noreply, state}

  def handle_info(:tick, state) do
    state =
      try do
        run_tick(state)
      rescue
        e ->
          Logger.error("policy tick failed: #{Exception.message(e)}")
          %{state | last_error: Exception.message(e)}
      end

    if state.autotick, do: Process.send_after(self(), :tick, @tick_ms)
    {:noreply, state}
  end

  def handle_info(_msg, state), do: {:noreply, state}

  @impl true
  def handle_call(:tick, _from, state) do
    state = run_tick(state)
    {:reply, :ok, state}
  end

  def handle_call(:status, _from, state) do
    {:reply,
     %{
       ok: state.last_error == nil,
       last_error: state.last_error,
       last_tick_at: state.last_tick_at,
       coverage: state.spec.coverage,
       served_pairs: served_pairs() |> Enum.sort(),
       hold_minutes: state.spec.hold_minutes,
       # The rule in force by name (M3_PROTOCOL §9.6), and §4.4's extension knob: a deployed
       # binary says which exit rule it runs without anyone reading its environment.
       rule:
         Policy.rule_name(
           hold_extension: state.hold_extension,
           hour_filter: state.hour_filter,
           pair_filter: state.pair_filter
         ),
       hold_extension: %{
         enabled: state.hold_extension,
         max_extensions: Policy.hold_extension_max(),
         cut: Policy.explore_threshold(),
         arms: @extended_arms
       },
       hour_filter: %{
         enabled: state.hour_filter,
         hours: Policy.entry_hours(),
         arms: [@policy_arm, @control_arm]
       },
       pair_filter: %{
         enabled: state.pair_filter,
         excluded: Policy.excluded_pairs(),
         arms: [@policy_arm, @control_arm]
       },
       signal_horizon_m: state.spec.signal_horizon_m,
       # The cut in force, and the constant it must equal. Reported separately so a deployed
       # binary can be checked without reading its source.
       confidence_threshold: state.threshold,
       frozen_threshold: Policy.frozen_threshold(),
       # DIAGNOSTIC: what the retired trailing rank would say today. The gap is the drift
       # signal — see `Ledger.rolling_coverage_threshold/3` for how to read it. `nil` while
       # the diagnostic window is thin, which no longer holds anything up.
       rolling_threshold: state.rolling_threshold,
       rank_window_bars: state.rolling_threshold_bars,
       # 🔴 Always true since the freeze: a constant cut has no warmup, so the policy is
       # live from its first bar. Kept in the payload because dashboards and the deploy
       # checklist read it, and a field that vanishes reads as a broken endpoint.
       warm: state.threshold != nil,
       # The checkpoint-binding guard: what inference loaded, what the constants belong to,
       # and whether the policy is therefore allowed to trade.
       checkpoint: state.checkpoint,
       frozen_checkpoint: Policy.frozen_checkpoint_sha256(),
       # ... and the bar size inference builds on, against the grid the policy floors to.
       served_candle_interval: state.served_interval,
       expected_candle_interval: Policy.candle_interval(),
       # ... and whether it scores closed candles only (§7.6). `nil` = a serve.py that does
       # not report the field, which the guard treats as unverified.
       served_closed_bars_only: state.served_closed_bars,
       checkpoint_bound: state.checkpoint_bound,
       # The retrain trigger (§8.6 Q3 (b)): days since a served bar last met the cut,
       # against the calibrated ceiling. `fired: true` means a retrain is due.
       retrain_trigger: retrain_trigger(state),
       # Named skip counts since boot. A policy that is correctly sitting out a calm market
       # and a policy that is broken produce the same silence otherwise (§0.8).
       skips: state.skips,
       risk_rejections: state.risk_rejections,
       decisions: state.decisions
     }, state}
  end

  # ------------------------------------------------------------------ the cycle

  defp run_tick(state) do
    now = DateTime.utc_now()
    regime = state.regime_fun.()
    served = served_pairs()
    state = bind_checkpoint(state)

    # Filtered BEFORE record_bars, not at entry: a bar that reaches policy_bars joins the
    # population the 2% rank is taken over, so an unserved pair recorded here would move the
    # cut even though it could never be traded.
    signals = state.signals_fun.()
    all_bars = Enum.flat_map(signals, &List.wrap(to_bar(&1, regime)))
    {bars, unserved} = Enum.split_with(all_bars, &served?(&1.pair, served))

    state =
      state
      # A signal with no 240m head, no price, or no closed-bar stamp (a serve.py that
      # predates `last_closed_bar_open_time`) is not a bar. Counted, never guessed at: keying
      # it on the wall clock instead would bring the 7-minute clock back silently.
      |> count_skips(:signal_unusable, length(signals) - length(all_bars))
      |> count_skips(:not_served, length(unserved))

    # One decision per bar. `record_bars/2` hands back only the bars THIS tick put on file;
    # a bar already recorded by an earlier tick — the engine ticks every 30 s and inference
    # re-scores the same bar as its inputs move — is counted and never re-decided, so the
    # score in `policy_bars` is the score the policy acted on (M3_FIDELITY_RESULTS §7.6).
    {fresh, seen, unrecorded} = record_bars(state, bars)

    state =
      state
      |> count_skips(:bar_already_recorded, seen)
      |> count_skips(:bar_not_recorded, unrecorded)
      |> refresh_rolling_threshold(now)
      |> refresh_last_cut_exceeded()
      |> close_due(now, all_bars)
      |> open_unless_booting(fresh, now)
      |> maybe_prune(now)


    %{state | last_tick_at: now, ticks: state.ticks + 1, last_error: nil}
  end

  # The guard. Re-read every tick, because a promotion swaps the weights under a running
  # inference service; a one-time check at boot would miss exactly the event it exists for.
  defp bind_checkpoint(state) do
    sha = safe_checkpoint(state.checkpoint_fun)
    interval = safe_checkpoint(state.interval_fun)
    closed = safe_flag(state.closed_bars_fun)
    sha_ok = sha != nil and sha == Policy.frozen_checkpoint_sha256()
    interval_ok = interval != nil and interval == Policy.candle_interval()
    closed_ok = closed == true
    bound = sha_ok and interval_ok and closed_ok

    if sha != nil and not sha_ok and state.checkpoint != sha do
      Logger.error(
        "checkpoint mismatch: ml_inference serves #{sha} but the frozen cut and ladder " <>
          "belong to #{Policy.frozen_checkpoint_sha256()} — the policy will not trade " <>
          "until the constants are re-derived (M3_PROTOCOL §9.5)"
      )
    end

    if interval != nil and not interval_ok and state.served_interval != interval do
      Logger.error(
        "candle interval mismatch: ml_inference builds features on #{interval} candles " <>
          "but the policy and its constants are on #{Policy.candle_interval()} — the " <>
          "policy will not trade on inputs at the wrong scale (M3_FIDELITY_RESULTS §7.5)"
      )
    end

    if not closed_ok and state.served_closed_bars != closed do
      Logger.error(
        "ml_inference does not report closed_bars_only: true (got #{inspect(closed)}) — " <>
          "it is scoring the still-forming candle, or predates the fix; the policy will " <>
          "not trade on a partial bar (M3_FIDELITY_RESULTS §7.6)"
      )
    end

    %{
      state
      | checkpoint: sha,
        served_interval: interval,
        served_closed_bars: closed,
        checkpoint_bound: bound
    }
  end

  defp safe_flag(fun) do
    case fun.() do
      v when is_boolean(v) -> v
      _ -> nil
    end
  rescue
    _ -> nil
  catch
    :exit, _ -> nil
  end


  defp safe_checkpoint(fun) do
    case fun.() do
      sha when is_binary(sha) and sha != "" -> sha
      _ -> nil
    end
  rescue
    _ -> nil
  catch
    :exit, _ -> nil
  end

  @doc false
  def default_checkpoint do
    case FluxTrader.ML.Predict.health() do
      {:ok, %{"checkpoint_sha256" => sha}} -> sha
      _ -> nil
    end
  end

  @doc false
  def default_interval do
    case FluxTrader.ML.Predict.health() do
      {:ok, %{"candle_interval" => interval}} -> interval
      _ -> nil
    end
  end

  @doc false
  def default_closed_bars do
    case FluxTrader.ML.Predict.health() do
      {:ok, %{"closed_bars_only" => v}} when is_boolean(v) -> v
      _ -> nil
    end
  end


  defp refresh_last_cut_exceeded(state) do
    %{
      state
      | last_cut_exceeded_at:
          Ledger.last_cut_exceeded_at(state.threshold, state.spec.signal_horizon_m),
        watching_since: Ledger.oldest_bar_at(state.spec.signal_horizon_m)
    }
  rescue
    _ -> state
  end

  # The trigger counts days since a served bar last met the cut. `last_cut_exceeded_at` is
  # nil in two situations that are NOT the same thing, and conflating them is what kept this
  # trigger silent through an 11-day live dry spell (found 2026-09-09, M3_FIDELITY_RESULTS §7):
  #
  #   * nothing has been recorded at all — genuinely no information, and the honest answer
  #     is nil;
  #   * bars have been recorded continuously and not one of them has ever met the cut — which
  #     is not an absence of information, it is the strongest possible form of the very
  #     observation the trigger watches for.
  #
  # So the count anchors on the last qualifying bar when there is one, and otherwise on the
  # oldest bar we still hold, which is the earliest moment we can honestly claim to have been
  # watching. `anchor` reports which of the two it used, because "43 days since the cut was
  # last met" and "43 days of watching and the cut has never been met" call for different
  # responses even though they carry the same number.
  defp retrain_trigger(state) do
    {anchor_ts, anchor} =
      case {state.last_cut_exceeded_at, Map.get(state, :watching_since)} do
        {nil, nil} -> {nil, :none}
        {nil, since} -> {since, :watch_start_cut_never_met}
        {ts, _} -> {ts, :last_cut_exceeded}
      end

    days =
      case anchor_ts do
        nil -> nil
        ts -> DateTime.diff(DateTime.utc_now(), ts) / 86_400
      end

    %{
      rule: "days without a served bar meeting the cut",
      n_days: Policy.retrain_trigger_days(),
      last_cut_exceeded_at: state.last_cut_exceeded_at,
      watching_since: Map.get(state, :watching_since),
      anchor: anchor,
      days_since: days && Float.round(days, 1),
      fired: days != nil and days >= Policy.retrain_trigger_days()
    }
  end

  @doc false
  def default_signals do
    case FluxTrader.ML.SignalEngine.latest() do
      %{signals: signals} when is_map(signals) -> Map.values(signals)
      _ -> []
    end
  catch
    :exit, _ -> []
  end

  @doc """
  The pairs the policy is allowed to rank and trade over — see the "served universe" note in
  the moduledoc. Defaults to every pair M3-4 measured a crossing cost for, which is the
  invariant that actually matters: a served pair without its own cost is charged a pooled
  number measured on other pairs. The collector's whitelist is a separate setting.
  """
  def served_pairs do
    Application.get_env(:fluxtrader, :trading, [])
    |> Keyword.get(:served_pairs, ExecCost.measured_pairs())
    |> MapSet.new()
  end

  defp served?(pair, served), do: MapSet.member?(served, String.upcase(to_string(pair)))

  @doc false
  def default_regime do
    case Regime.state() do
      {:ok, r} -> r
      {:error, :cold} -> nil
    end
  catch
    :exit, _ -> nil
  end

  # Record every bar, gated or not. Two reasons, and the first outlived the freeze: this is
  # the forward test's raw evidence, and it is the population the drift diagnostic ranks
  # over. That population must be *all* bars, otherwise the diagnostic is the top 2% of the
  # bars M2 already liked and is not comparable to the split the constant came from.
  defp record_bars(state, bars) do
    {fresh, seen, unrecorded} =
      Enum.reduce(bars, {[], 0, 0}, fn bar, {fresh, seen, unrecorded} ->
        recorded =
          Ledger.record_bar(%{
            pair: bar.pair,
            bar_ts: bar.ts,
            horizon_m: state.spec.signal_horizon_m,
            confidence: bar.confidence,
            side: bar.side,
            price: bar.price,
            gated: bar.gated,
            regime: bar.regime
          })

        case recorded do
          {:new, _} -> {[bar | fresh], seen, unrecorded}
          {:seen, _} -> {fresh, seen + 1, unrecorded}
          # A bar the ledger could not take is not decided either: the forward evidence
          # must be able to name every bar the policy acted on.
          {:error, _} -> {fresh, seen, unrecorded + 1}
        end
      end)

    {Enum.reverse(fresh), seen, unrecorded}
  end


  # 🔴 This refreshes the DIAGNOSTIC only. `state.threshold` is the frozen constant and is
  # never written here — if a future change makes this function assign to it, the served rule
  # has silently become the one `docs/M3_FIDELITY_RESULTS.md` measured at -18.43 net bps.
  defp refresh_rolling_threshold(state, now) do
    case Ledger.rolling_coverage_threshold(state.spec.coverage, state.spec.signal_horizon_m, now) do
      {:ok, thr, n} ->
        %{state | rolling_threshold: thr, rolling_threshold_bars: n, threshold_at: now}

      {:error, :cold, n} ->
        # A thin window makes the diagnostic meaningless, not the policy cold. Nothing waits
        # on this.
        %{state | rolling_threshold: nil, rolling_threshold_bars: n, threshold_at: now}
    end
  end

  # The open sets are read once per tick and updated as positions are taken, so a tick that
  # opens on eight pairs costs two queries rather than sixteen. The partial unique index is
  # still the authority — this is a fast path, not the invariant.
  defp open_unless_booting(state, bars, now) do
    if DateTime.diff(now, state.started_at) < state.boot_grace_s,
      do: count_skips(state, :boot_grace, length(bars)),
      else: open_new(state, bars)
  end

  defp open_new(%{checkpoint_bound: false} = state, bars) do
    # The guard: nothing is entered on either arm against constants that belong to a
    # different checkpoint. Due positions were already closed above; only entries stop.
    reason =
      cond do
        state.checkpoint == nil -> :checkpoint_unverified
        state.checkpoint != Policy.frozen_checkpoint_sha256() -> :checkpoint_mismatch
        state.served_interval == nil -> :interval_unverified
        state.served_interval != Policy.candle_interval() -> :interval_mismatch
        true -> :forming_bar_unverified
      end


    count_skips(state, reason, length(bars))
  end

  defp open_new(state, bars) do
    open = %{
      @policy_arm => Ledger.open_pairs(@policy_arm),
      @control_arm => Ledger.open_pairs(@control_arm),
      @explore_arm => Ledger.open_pairs(@explore_arm),
      @live_arm => Ledger.open_pairs(@live_arm)
    }

    {state, _open} =
      Enum.reduce(bars, {state, open}, fn bar, {acc, open} ->
        {acc, open} = try_policy_arm(acc, bar, open)
        {acc, open} = try_control_arm(acc, bar, open)
        try_explore_arm(acc, bar, open)
      end)

    state
  end

  defp try_policy_arm(state, bar, open) do
    ctx = %{
      threshold: state.threshold,
      regime: bar.regime,
      regime_edges: bar.regime_edges,
      open_pairs: open[@policy_arm],
      open_count: MapSet.size(open[@policy_arm]),
      entry_hours: entry_hours(state),
      excluded_pairs: excluded_pairs(state)
    }

    case Policy.decide(state.spec, bar, ctx) do
      {:skip, reason} ->
        {count_skip(state, reason), open}

      {:enter, decision} ->
        decision = stamp_provenance(state, decision)

        risk_request = %{
          symbol: decision.pair,
          side: if(decision.side > 0, do: "BUY", else: "SELL"),
          price: decision.entry_price,
          size: decision.size,
          confidence: decision.confidence
        }

        case RiskManager.check(risk_request) do
          {:ok, order} ->
            decision =
              decision
              |> Map.put(:quantity, order[:quantity])
              |> Map.put(:notional, order[:notional])

            case Executor.open(@policy_arm, decision, order) do
              {:ok, _trade} ->
                open = Map.update!(open, @policy_arm, &MapSet.put(&1, decision.pair))

                state
                |> count_decision(:policy_opened)
                |> mirror_live(decision, open)

              {:error, _} ->
                # The order did not open, so the slot RiskManager just reserved must go back.
                RiskManager.release()
                {count_decision(state, :policy_open_failed), open}
            end

          {:reject, reason} ->
            Logger.info("policy entry on #{decision.pair} refused by RiskManager: #{reason}")
            {%{state | risk_rejections: bump(state.risk_rejections, reason)}, open}
        end
    end
  end

  # 🔴 The ctx here must be the SAME SHAPE as the policy arm's, and for the same reason
  # `Policy.decide_flat/3` delegates rather than restating the rule: the two arms are supposed
  # to differ in size and in nothing else. The one field that legitimately differs is
  # `open_pairs`, which is per-arm — see `decide_flat/3` on how risk refusals can put the two
  # out of step.
  defp try_control_arm(state, bar, open) do
    ctx = %{
      threshold: state.threshold,
      regime: bar.regime,
      regime_edges: bar.regime_edges,
      open_pairs: open[@control_arm],
      open_count: MapSet.size(open[@control_arm]),
      entry_hours: entry_hours(state),
      excluded_pairs: excluded_pairs(state)
    }

    case Policy.decide_flat(state.spec, bar, ctx) do
      {:skip, _reason} ->
        {state, open}

      {:enter, decision} ->
        decision = stamp_provenance(state, decision)

        case Executor.open(@control_arm, decision) do
          {:ok, _} ->
            {count_decision(state, :control_opened),
             Map.update!(open, @control_arm, &MapSet.put(&1, decision.pair))}

          {:error, _} ->
            {state, open}
        end
    end
  end

  # M3_5 §4.6: the hour set the A/B pair is filtered on when the filter is in force; `nil`
  # (every hour) otherwise and always for the explore arm, which stays unfiltered so one arm
  # keeps recording the rule at every hour.
  defp entry_hours(%{hour_filter: true}), do: Policy.entry_hours()
  defp entry_hours(_state), do: nil

  # M3_5 §4.9: the pairs the A/B pair takes no entry on when the filter is in force; `nil`
  # (every pair) otherwise and always for the explore arm, which keeps recording both pairs.
  defp excluded_pairs(%{pair_filter: true}), do: Policy.excluded_pairs()
  defp excluded_pairs(_state), do: nil

  # The exploratory arm: `Policy.decide/3` again with one field of the ctx changed — the cut.
  # Paper, never risk-checked, and its skips are not counted: `skips` on /api/health is the
  # policy's, and a second arm's reasons in the same map would make it unreadable. Never
  # hour-filtered (§4.6).
  defp try_explore_arm(state, bar, open) do
    ctx = %{
      threshold: Policy.explore_threshold(),
      regime: bar.regime,
      regime_edges: bar.regime_edges,
      open_pairs: open[@explore_arm],
      open_count: MapSet.size(open[@explore_arm])
    }

    with {:enter, decision} <- Policy.decide(state.spec, bar, ctx),
         {:ok, _} <- Executor.open(@explore_arm, stamp_provenance(state, decision)) do
      {count_decision(state, :explore_opened),
       Map.update!(open, @explore_arm, &MapSet.put(&1, decision.pair))}
    else
      _ -> {state, open}
    end
  end

  # The micro-pilot mirrors EXECUTIONS of the paper policy arm, at a flat size: its job is to
  # show what a real fill does to a row the paper book also holds, so a policy row that never
  # opened has nothing to mirror. Every refusal is named on /api/health except the resting
  # state of a pilot nobody asked for.
  defp mirror_live(state, decision, open) do
    with false <- MapSet.member?(open[@live_arm], decision.pair),
         {:ok, order} <- LivePilot.check(decision),
         {:ok, _} <- Executor.open(@live_arm, %{decision | size: 1.0}, order) do
      {count_decision(state, :live_opened),
       Map.update!(open, @live_arm, &MapSet.put(&1, decision.pair))}
    else
      true -> {count_decision(state, :live_skipped_position_open), open}
      {:reject, :not_requested} -> {state, open}
      {:reject, reason} -> {count_decision(state, :"live_refused_#{reason}"), open}
      {:error, :foreign_position} -> {count_decision(state, :live_refused_foreign_position), open}
      {:error, _} -> {count_decision(state, :live_open_failed), open}
    end
  end

  # M3_PROTOCOL §9.6: the row records the rule that took it, so the ledger outlives a swap.
  defp stamp_provenance(state, decision) do
    decision
    |> Map.put(:checkpoint, state.checkpoint)
    |> Map.put(:ladder_p80, Policy.frozen_ladder_p80())
  end

  # The exit is keyed on a bar, like the entry. `exit_after_ts` is the OPEN of the 48th bar
  # after the entry bar (`Policy.decide/3`); the position closes on the tick that bar is
  # first served, at its close — `fwd_ret_240`'s exit price, bar for bar. Before that bar is
  # scored the trade is not due, whatever the wall clock says (`close_deferred_bar_pending`).
  # If the bar never comes — the pair dropped from the served set, inference down — the close
  # falls back to the marked price after `@exit_bar_grace_s` and is counted `closed_at_mark`,
  # so a position cannot stay open on a pair nobody scores any more.
  defp close_due(state, now, bars) do
    by_pair = Map.new(bars, &{&1.pair, &1})

    now
    |> Ledger.due_trades()
    |> Enum.reduce(state, fn trade, acc ->
      case exit_for(acc, trade, Map.get(by_pair, trade.pair), now) do
        {:extend, _bar} ->
          extend_hold(acc, trade)

        {:ok, price, how} ->
          case Executor.close(trade, price) do
            {:ok, closed} ->
              RiskManager.record_closed_trade(closed)
              count_decision(acc, how)

            {:resting, _trade} ->
              # The pilot's maker path (M2): the exit is resting on the book and the
              # executor's task books the row when it settles; `due_trades` skips the row
              # until then.
              count_decision(acc, :close_resting)

            {:error, :already_closed} ->
              # A brake filled and the user-data stream booked it between this tick's
              # due-list read and now. Nothing to do.
              acc

            {:error, _} ->
              count_decision(acc, :close_failed)
          end

        {:defer, reason} ->
          # Leave it open and try again next tick. Closing at a stale or invented price
          # would put a fabricated number into the ledger the whole experiment is scored on.
          count_decision(acc, reason)
      end
    end)
  end

  defp exit_for(state, trade, bar, now) do
    cond do
      # M3_5 §4.4, only when in force: the exit bar itself is the bar served now (a later
      # bar means the exit bar was missed — a close, never a wait), the arm is one the
      # extension applies to, and the served model still takes the trade's side above the
      # explore cut with an extension left. Checked before the mark fallback on purpose: a
      # bar that is here decides, whatever the wall clock says.
      state.hold_extension and bar != nil and trade.arm in @extended_arms and
        DateTime.compare(bar.ts, trade.exit_after_ts) == :eq and
          Policy.extend_hold?(trade.side, bar, trade.extensions || 0) ->
        {:extend, bar}

      bar != nil and DateTime.compare(bar.ts, trade.exit_after_ts) != :lt ->
        {:ok, bar.price, :closed}

      DateTime.diff(now, trade.exit_after_ts) >= @exit_bar_grace_s ->
        case exit_price(state, trade.pair) do
          {:ok, price} -> {:ok, price, :closed_at_mark}
          {:error, _} -> {:defer, :close_deferred_no_price}
        end

      true ->
        {:defer, :close_deferred_bar_pending}
    end
  end

  # M3_5 §4.4: push the row's timed exit forward by one hold and count the extension. The row
  # stays open, holds its slot, and is due again at the new bar; `Ledger.close_trade/4` names
  # the eventual timer close `ext<n>_timer`. The pilot's row is a row like any other here —
  # its brakes stay on the exchange, only its timed close moves.
  defp extend_hold(state, trade) do
    n = (trade.extensions || 0) + 1
    new_exit = DateTime.add(trade.exit_after_ts, state.spec.hold_minutes * 60, :second)

    case Ledger.update_trade(trade, %{exit_after_ts: new_exit, extensions: n}) do
      {:ok, _} ->
        Logger.info("hold extended on #{trade.pair} (#{trade.arm}): exit -> #{new_exit}, extension #{n}")
        count_decision(state, :"hold_extended_#{n}")

      {:error, _} ->
        count_decision(state, :hold_extend_failed)
    end
  end

  # ------------------------------------------------------------------ bars and prices

  # Confidence and side come from the 240-minute head, which is the horizon M3-2 searched
  # and selected on. If a served checkpoint does not carry that head there is no policy to
  # run — falling back to another horizon would be running a different, unscored rule.
  #
  # `ts` is the scored bar itself — the open time of the closed bar the features end on,
  # which `serve.py` reports and `predict.ex` carries as `bar_open_time` — NOT the wall clock
  # floored to the grid. Until 2026-10-21 it was the wall clock: in the first two minutes of
  # a bar the served bar was the one that closed five minutes earlier, so the row stamped B
  # carried the B − 10 min close on 99.7 % of rows and the order went out ≈ 7 min after the
  # price it was booked at (BOOK_WAVE2_PLAN §M1 Result). Keyed on the bar, the row is recorded
  # and decided on the first tick the bar is served — settle + one inference cycle + one tick
  # after its close — and `bar_ts` equals the dump's `ts` and `candles.open_time`, so
  # `price` is `candles.close` at `bar_ts`.
  defp to_bar(signal, regime) do
    h = to_string(Policy.signal_horizon_m())

    with %{} = horizons <- Map.get(signal, :horizons),
         %{} = head <- Map.get(horizons, h),
         conf when is_number(conf) <- get_in_any(head, "confidence"),
         dir when is_binary(dir) <- get_in_any(head, "direction"),
         price when is_number(price) <- Map.get(signal, :price),
         %DateTime{} = bar_open <- Map.get(signal, :bar_open_time) do
      %{
        pair: Map.get(signal, :symbol),
        ts: Policy.bar_ts(bar_open),
        confidence: conf * 1.0,
        side: side_of(dir),
        price: price * 1.0,
        gated: get_in_any(head, "gated") == true,
        regime: regime && regime.value,
        regime_edges: regime && regime.edges
      }
    else
      _ -> nil
    end
  end

  defp get_in_any(map, key) do
    Map.get(map, key) || Map.get(map, String.to_existing_atom(key))
  rescue
    ArgumentError -> Map.get(map, key)
  end

  defp side_of("up"), do: 1
  defp side_of("down"), do: -1
  defp side_of(_), do: 0

  defp exit_price(state, pair) do
    case Map.get(state.prices, pair) do
      {price, at} ->
        if DateTime.diff(DateTime.utc_now(), at) <= @stale_price_s,
          do: {:ok, price},
          else: fetch_price(pair)

      nil ->
        fetch_price(pair)
    end
  end

  defp fetch_price(pair) do
    case FluxTrader.Binance.Client.klines(pair, "1m", limit: 1) do
      {:ok, [[_t, _o, _h, _l, close | _] | _]} -> {:ok, to_float(close)}
      other -> {:error, other}
    end
  end

  defp to_float(v) when is_binary(v), do: String.to_float(v)
  defp to_float(v) when is_number(v), do: v * 1.0

  # ------------------------------------------------------------------ bookkeeping

  defp maybe_prune(state, now) do
    if rem(state.ticks, @prune_every_ticks) == 0 and state.ticks > 0 do
      n = Ledger.prune_bars(now)
      if n > 0, do: Logger.info("pruned #{n} policy bars past the retention window")
    end

    state
  end

  defp count_skip(state, reason), do: %{state | skips: bump(state.skips, reason)}

  defp count_skips(state, _reason, 0), do: state
  defp count_skips(state, reason, n), do: %{state | skips: Map.update(state.skips, reason, n, &(&1 + n))}
  defp count_decision(state, key), do: %{state | decisions: bump(state.decisions, key)}
  defp bump(map, key), do: Map.update(map, key, 1, &(&1 + 1))
end
