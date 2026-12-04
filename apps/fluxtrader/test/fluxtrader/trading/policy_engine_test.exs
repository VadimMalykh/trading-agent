defmodule FluxTrader.Trading.PolicyEngineTest do
  @moduledoc """
  The end-to-end wiring, which is the actual deliverable of M3-5: a model output becomes a
  bar, the bar becomes a coverage rank, the rank becomes a decision, the decision passes the
  hard risk limits, and four hours later it becomes a closed row with a P&L booked at the
  measured crossing cost.

  Driven with injected signal and regime sources so the path can be exercised without a live
  inference service. Everything between the injection points is the production code.

  Since the 2026-08-31 freeze the coverage cut is `Policy.frozen_threshold/0`, so a test's
  confidences are compared against **that constant** rather than against whatever the fixture
  bars happened to rank to. `warm_the_rank_window/1` therefore no longer gates anything; it
  survives because the trailing rank is still computed as a drift diagnostic and one test
  reads it.
  """
  use FluxTrader.DataCase, async: false

  alias FluxTrader.Trading.{Executor, Ledger, PaperTrade, Policy, PolicyEngine, RiskManager}

  @horizon 240

  setup do
    prev = Application.get_env(:fluxtrader, :trading, [])
    on_exit(fn -> Application.put_env(:fluxtrader, :trading, prev) end)

    Application.put_env(:fluxtrader, :trading,
      mode: "simulation",
      max_positions: 12,
      max_position_pct: 0.10,
      max_notional_pct: 0.20,
      max_daily_loss_pct: 0.05,
      leverage: 5,
      max_leverage: 10,
      min_confidence: 0.0,
      total_capital: 1000.0
    )

    start_supervised!({Executor, []})
    start_supervised!({RiskManager, []})
    :ok
  end

  # A week of bars spread evenly over 0.40..0.89. Before the freeze this made the engine warm
  # and set the cut near 0.89; now it only populates the DIAGNOSTIC trailing rank, and no
  # test's entry decision depends on it.
  defp fill_the_diagnostic_window(now) do
    rows =
      for i <- 1..(Ledger.min_rank_bars() + 50) do
        %{
          pair: "FILL#{rem(i, 8)}",
          bar_ts: DateTime.add(now, -i * 60, :second) |> DateTime.truncate(:second),
          horizon_m: @horizon,
          confidence: 0.40 + rem(i, 50) / 100.0,
          side: 1,
          price: 1.0,
          gated: false,
          inserted_at: NaiveDateTime.utc_now() |> NaiveDateTime.truncate(:second)
        }
      end

    Repo.insert_all(FluxTrader.Trading.PolicyBar, rows)
  end

  # `ts` stands for the served bar: the engine keys the row on `bar_open_time` (the closed
  # bar the features end on), never on `timestamp` (the wall clock at the poll).
  defp signal(opts) do
    ts = Keyword.get(opts, :ts, DateTime.utc_now())

    %{
      symbol: Keyword.fetch!(opts, :symbol),
      price: Keyword.get(opts, :price, 100_000.0),
      timestamp: DateTime.utc_now(),
      bar_open_time: Keyword.get(opts, :bar, Policy.bar_ts(ts)),
      horizons: %{
        "240" => %{
          "direction" => Keyword.get(opts, :direction, "up"),
          "confidence" => Keyword.fetch!(opts, :confidence),
          "gated" => Keyword.get(opts, :gated, false)
        }
      }
    }
  end

  # The checkpoint-binding guard is satisfied by default: tests inject the frozen hash, the
  # 5m interval and `closed_bars_only: true` as what inference "loaded", exactly as a
  # correctly promoted VM reports.
  defp start_engine(
         signals,
         regime,
         checkpoint \\ Policy.frozen_checkpoint_sha256(),
         interval \\ Policy.candle_interval(),
         closed_bars \\ true
       ) do
    start_supervised!(
      {PolicyEngine,
       [
         autotick: false,
         signals_fun: fn -> signals end,
         regime_fun: fn -> regime end,
         checkpoint_fun: fn -> checkpoint end,
         interval_fun: fn -> interval end,
         closed_bars_fun: fn -> closed_bars end
       ]}
    )
  end

  # Serve one list of signals per tick, in order, then nothing — for tests about what the
  # SECOND tick does with a bar the first one already saw.
  defp start_engine_seq(per_tick, regime, opts \\ []) do
    {:ok, box} = Agent.start_link(fn -> per_tick end)

    start_supervised!(
      {PolicyEngine,
       opts ++
       [
         autotick: false,
         signals_fun: fn ->
           Agent.get_and_update(box, fn
             [h | t] -> {h, t}
             [] -> {[], []}
           end)
         end,
         regime_fun: fn -> regime end,
         checkpoint_fun: fn -> Policy.frozen_checkpoint_sha256() end,
         interval_fun: fn -> Policy.candle_interval() end,
         closed_bars_fun: fn -> true end
       ]}
    )
  end


  # The ladder in force, not an invented one: `Regime.state/0` returns exactly this, so a
  # test that injected round numbers would be sizing against a ladder nothing serves.
  defp regime(value) do
    %{value: value, edges: Policy.frozen_regime_edges(), samples: 8640}
  end

  test "a top-2% bar becomes an approved, risk-checked, correctly sized paper position" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    start_engine([signal(symbol: "BTCUSDT", confidence: 0.95)], regime(0.05))
    :ok = PolicyEngine.refresh()

    status = PolicyEngine.status()
    assert status.warm
    assert status.decisions[:policy_opened] == 1

    assert [trade] = Ledger.open_trades("policy")
    assert trade.pair == "BTCUSDT"
    assert trade.side == 1
    # Regime 0.05 is above the top edge, so the top bucket: 5/3.
    assert_in_delta trade.size, 5 / 3, 1.0e-9
    # The cost stamped on the row is BTC's MEASURED round trip (8.017) plus the 2.0 bps
    # fee-tier correction of 2026-09-10 — not the old 14 bps.
    assert trade.cost_bps == 10.017
    assert trade.fill_source == "paper"
    # The hold is four hours from the bar, set at entry so a restart can still close it.
    assert DateTime.diff(trade.exit_after_ts, trade.entry_ts) == Policy.hold_minutes() * 60
    # It went through the risk manager: that is M3_PLAN §6's last exit criterion.
    assert %{open_positions: 1} = RiskManager.get_stats()
    assert trade.notional
    # Provenance (M3_PROTOCOL §9.6): the row names the rule that took it.
    assert trade.checkpoint == Policy.frozen_checkpoint_sha256()
    assert trade.ladder_p80 == Policy.frozen_ladder_p80()
    assert status.checkpoint_bound
  end

  test "the checkpoint-binding guard: a different checkpoint trades nothing, loudly" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    other = String.duplicate("ab", 32)
    start_engine([signal(symbol: "BTCUSDT", confidence: 0.95)], regime(0.05), other)
    :ok = PolicyEngine.refresh()

    status = PolicyEngine.status()
    refute status.checkpoint_bound
    assert status.checkpoint == other
    assert status.frozen_checkpoint == Policy.frozen_checkpoint_sha256()
    assert status.skips[:checkpoint_mismatch] == 1
    refute Map.has_key?(status.decisions, :policy_opened)
    assert Ledger.open_trades("policy") == []
    assert Ledger.open_trades("flat_size") == []
    # The bar is still recorded: the guard stops entries, not the evidence.
    assert Repo.aggregate(FluxTrader.Trading.PolicyBar, :count) > Ledger.min_rank_bars()
  end

  test "the checkpoint-binding guard: an unreadable checkpoint is unverified, not bound" do
    start_engine([signal(symbol: "BTCUSDT", confidence: 0.95)], regime(0.05), nil)
    :ok = PolicyEngine.refresh()

    status = PolicyEngine.status()
    refute status.checkpoint_bound
    assert status.skips[:checkpoint_unverified] == 1
    assert Ledger.open_trades("policy") == []
  end

  # 2026-09-10: the right weights on the wrong bar size. fluxtrader-1 served the 5m
  # checkpoint from 1m candles for 17 days with the hash matching throughout, so the
  # hash alone is not the binding (M3_FIDELITY_RESULTS §7.5).
  test "the checkpoint-binding guard: the right checkpoint on 1m candles trades nothing" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    start_engine(
      [signal(symbol: "BTCUSDT", confidence: 0.95)],
      regime(0.05),
      Policy.frozen_checkpoint_sha256(),
      "1m"
    )

    :ok = PolicyEngine.refresh()

    status = PolicyEngine.status()
    refute status.checkpoint_bound
    assert status.checkpoint == Policy.frozen_checkpoint_sha256()
    assert status.served_candle_interval == "1m"
    assert status.expected_candle_interval == "5m"
    assert status.skips[:interval_mismatch] == 1
    assert Ledger.open_trades("policy") == []
    assert Ledger.open_trades("flat_size") == []
  end

  test "the checkpoint-binding guard: a serve that does not report its interval is unverified" do
    start_engine(
      [signal(symbol: "BTCUSDT", confidence: 0.95)],
      regime(0.05),
      Policy.frozen_checkpoint_sha256(),
      nil
    )

    :ok = PolicyEngine.refresh()

    status = PolicyEngine.status()
    refute status.checkpoint_bound
    assert status.skips[:interval_unverified] == 1
    assert Ledger.open_trades("policy") == []
  end

  test "the retrain trigger reads the served checkpoint's own arrival record" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    start_engine([signal(symbol: "BTCUSDT", confidence: 0.95)], regime(0.05))
    :ok = PolicyEngine.refresh()

    trig = PolicyEngine.status().retrain_trigger
    assert trig.n_days == Policy.retrain_trigger_days()
    # The 0.95 bar just recorded meets the cut, so the trigger cannot have fired.
    assert trig.last_cut_exceeded_at
    assert trig.days_since < 1
    refute trig.fired
  end

  # --- the 2026-09-09 defect: a dry spell left the trigger silent -----------------------
  #
  # Live, `fluxtrader-1` had recorded 38,388 bars over 11 days without ONE meeting the cut
  # (best confidence 0.5856 against a cut of 0.6296) and reported `days_since: null`,
  # `fired: false`. The trigger's own rule is "days without a served bar meeting the cut",
  # so the one situation it exists to detect was the one it could not see.
  defp bars_below_cut(from, to) do
    cut = Policy.frozen_threshold()
    rows =
      for i <- 0..(DateTime.diff(to, from) |> div(3600)) do
        %{
          pair: "BTCUSDT",
          bar_ts: DateTime.add(from, i * 3600, :second) |> DateTime.truncate(:second),
          horizon_m: @horizon,
          # strictly below the cut, every bar, for the whole span
          confidence: cut - 0.05,
          side: 1,
          price: 1.0,
          gated: false,
          inserted_at: NaiveDateTime.utc_now() |> NaiveDateTime.truncate(:second)
        }
      end

    Repo.insert_all(FluxTrader.Trading.PolicyBar, rows)
  end

  test "the retrain trigger counts a dry spell in which the cut was NEVER met" do
    now = DateTime.utc_now()
    # a continuous record longer than the trigger, with no bar ever meeting the cut
    bars_below_cut(DateTime.add(now, -(Policy.retrain_trigger_days() + 5) * 86_400), now)

    start_engine([], regime(0.05))
    :ok = PolicyEngine.refresh()

    trig = PolicyEngine.status().retrain_trigger
    # nil last-cut is NOT "no information" when bars have been arriving all along
    refute trig.last_cut_exceeded_at
    assert trig.anchor == :watch_start_cut_never_met
    assert trig.days_since >= Policy.retrain_trigger_days()
    assert trig.fired
  end

  test "the retrain trigger reports no information only when nothing has been recorded" do
    start_engine([], regime(0.05))
    :ok = PolicyEngine.refresh()

    trig = PolicyEngine.status().retrain_trigger
    assert trig.anchor == :none
    refute trig.days_since
    refute trig.fired
  end

  test "bar retention outlives the retrain trigger, or the trigger can never fire" do
    # The anchor the trigger counts from lives in policy_bars. If bars are pruned before the
    # trigger's own horizon, the anchor disappears first and the trigger is unconditionally
    # inert — which is what @retain_days 60 against a 65-day trigger did.
    assert Ledger.retain_days() > Policy.retrain_trigger_days()
  end

  test "a pair outside the served universe never reaches policy_bars or a trade" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    # BNBUSDT is neither served nor measured: ExecCost has no crossing cost for it, so it
    # would be charged a number pooled from other pairs. It must not join the ranking
    # population, because "the top 2%" is a rank over that population.
    #
    # (This test used ADAUSDT until 2026-08-29, when ADA became one of the served twelve.)
    start_engine(
      [
        signal(symbol: "BNBUSDT", confidence: 0.99),
        signal(symbol: "BTCUSDT", confidence: 0.95)
      ],
      regime(0.05)
    )

    :ok = PolicyEngine.refresh()
    status = PolicyEngine.status()

    assert status.skips[:not_served] == 1
    refute Enum.any?(Ledger.open_trades("policy"), &(&1.pair == "BNBUSDT"))
    refute Enum.any?(Ledger.open_trades("flat_size"), &(&1.pair == "BNBUSDT"))
    assert Enum.any?(Ledger.open_trades("policy"), &(&1.pair == "BTCUSDT"))

    # And it is absent from the ranking population itself, not merely refused at entry.
    recorded = FluxTrader.Repo.all(FluxTrader.Trading.PolicyBar) |> Enum.map(& &1.pair)
    refute "BNBUSDT" in recorded
    assert "BTCUSDT" in recorded
  end

  test "the served universe is exactly the measured pairs, and none falls back to pooled" do
    served = PolicyEngine.served_pairs()

    assert MapSet.size(served) == 12
    assert MapSet.equal?(served, MapSet.new(FluxTrader.Trading.ExecCost.measured_pairs()))

    # This is the invariant the universe width actually turns on: no served pair may fall
    # back to the pooled cost, because that number is pooled over the OTHER pairs. Both
    # measured tags are acceptable — a pair's own 14-day measurement beats a constant
    # borrowed from eight different pairs — but `:pooled_fallback` is not.
    for pair <- served do
      assert {tag, _} = FluxTrader.Trading.ExecCost.round_trip_bps(pair)
      assert tag in [:measured, :measured_short_window]
    end
  end

  test "the frozen cut has no warmup: the very first bar can trade" do
    # 🔴 This test asserts the OPPOSITE of the one it replaced, and that is the 2026-08-31
    # freeze. A cut re-derived from a trailing rank needs a population to rank against, so
    # the policy used to sit out its first ~14 hours; a constant needs nothing. No bars are
    # seeded here at all.
    start_engine([signal(symbol: "BTCUSDT", confidence: 0.99)], regime(0.05))
    :ok = PolicyEngine.refresh()

    status = PolicyEngine.status()
    assert status.warm
    assert status.confidence_threshold == Policy.frozen_threshold()
    refute Map.has_key?(status.skips, :warming_up)
    assert [%{pair: "BTCUSDT"}] = Ledger.open_trades("policy")
  end

  test "the cut in force is the constant, and the trailing rank is only reported" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    # The seeded bars rank to a cut near 0.89 — far above the frozen 0.6319. If the trailing
    # rank were still deciding, a 0.70 bar would be skipped as `below_coverage`.
    start_engine([signal(symbol: "BTCUSDT", confidence: 0.70)], regime(0.05))
    :ok = PolicyEngine.refresh()

    status = PolicyEngine.status()
    assert status.confidence_threshold == Policy.frozen_threshold()
    assert status.rolling_threshold > 0.80
    assert status.rolling_threshold != status.confidence_threshold
    assert status.rank_window_bars >= Ledger.min_rank_bars()

    # The constant decided, not the window.
    assert [%{pair: "BTCUSDT"}] = Ledger.open_trades("policy")
  end

  test "a thin diagnostic window reports nil and holds nothing up" do
    # Cold used to mean "do not trade". It now means "this one number is not meaningful yet".
    start_engine([signal(symbol: "BTCUSDT", confidence: 0.99)], regime(0.05))
    :ok = PolicyEngine.refresh()

    status = PolicyEngine.status()
    assert status.rolling_threshold == nil
    assert status.warm
    assert length(Ledger.open_trades("policy")) == 1
  end

  test "a calm market is silent, and the silence is legible as correct" do
    # M3_PLAN §0.8's distinction, restated for the frozen rule. August 2026's confidence
    # never exceeded 0.569 against a cut of 0.6319, so the validated policy takes NOTHING all
    # month. That must not look like a broken engine: the bar is recorded, the skip is named
    # and counted, and the endpoint still reports the cut being applied.
    start_engine([signal(symbol: "BTCUSDT", confidence: 0.5616)], regime(0.05))
    :ok = PolicyEngine.refresh()

    status = PolicyEngine.status()
    assert status.skips[:below_coverage] == 1
    assert status.warm
    assert status.confidence_threshold == Policy.frozen_threshold()
    assert Ledger.open_trades("policy") == []

    # 0.5616 is the highest confidence the live ledger's first twelve trades entered on. Every
    # one of them was below the fixed cut, which is what made them trades of a different rule.
    assert 0.5616 < Policy.frozen_threshold()
  end

  test "an unremarkable bar is recorded but not traded" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    start_engine([signal(symbol: "BTCUSDT", confidence: 0.42)], regime(0.05))
    :ok = PolicyEngine.refresh()

    assert PolicyEngine.status().skips[:below_coverage] == 1
    assert Ledger.open_trades("policy") == []
    # It still enters the ranking population — "the top 2%" has to be over ALL bars.
    assert Repo.aggregate(
             from(b in FluxTrader.Trading.PolicyBar, where: b.pair == "BTCUSDT"),
             :count
           ) == 1
  end

  test "the two arms take the same bars and differ only in size" do
    # 🔴 The re-registered A/B, end to end. This test replaces one that asserted each arm
    # took bars the other refused — which was the OLD control, keyed off M2's gate. That arm
    # could not produce data (nothing gated in 8,184 bars), so the comparison it defined was
    # never going to happen. The control now answers the question the policy actually claims
    # to answer: is the regime ladder worth anything?
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    signals = [
      # Above the frozen cut. M2's gate is OFF on both, which used to mean the control took
      # neither; now the gate is irrelevant to entry and both arms take both.
      signal(symbol: "BTCUSDT", confidence: 0.97, gated: false),
      signal(symbol: "ETHUSDT", confidence: 0.70, gated: false),
      # Below the cut. Neither arm may take it — a control that took this would be trading
      # bars the policy rejects, and the ledgers would stop being comparable.
      signal(symbol: "SOLUSDT", confidence: 0.50, gated: true)
    ]

    start_engine(signals, regime(0.025))
    :ok = PolicyEngine.refresh()

    both = MapSet.new(["BTCUSDT", "ETHUSDT"])
    assert Ledger.open_pairs("policy") == both
    assert Ledger.open_pairs("flat_size") == both

    # The control is flat by definition; the policy is regime-sized. regime 0.025 sits in the
    # frozen ladder's fourth bucket, just below the 0.0252 top edge.
    for t <- Ledger.open_trades("flat_size"), do: assert(t.size == 1.0)
    for t <- Ledger.open_trades("policy"), do: assert_in_delta(t.size, 4 / 3, 1.0e-9)

    # Same entries, right down to the price and the exit deadline: size is the ONLY thing
    # that may differ, and asserting it field by field is what keeps this a one-variable
    # comparison as the code changes around it.
    p = Ledger.open_trades("policy") |> Enum.sort_by(& &1.pair)
    c = Ledger.open_trades("flat_size") |> Enum.sort_by(& &1.pair)

    for {a, b} <- Enum.zip(p, c) do
      assert a.pair == b.pair
      assert a.side == b.side
      assert a.entry_price == b.entry_price
      assert a.entry_ts == b.entry_ts
      assert a.exit_after_ts == b.exit_after_ts
      assert a.confidence == b.confidence
      refute a.size == b.size
    end
  end

  test "the control arm never consumes risk budget" do
    # It is a measurement arm. A control that could be refused for lack of a slot would
    # flatter the policy by throttling only its competitor, so the control must open its
    # position even when every slot is gone.
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    Application.put_env(
      :fluxtrader,
      :trading,
      Keyword.put(Application.get_env(:fluxtrader, :trading), :max_positions, 0)
    )

    stop_supervised!(RiskManager)
    start_supervised!({RiskManager, []})

    start_engine([signal(symbol: "BTCUSDT", confidence: 0.97)], regime(0.05))
    :ok = PolicyEngine.refresh()

    assert PolicyEngine.status().risk_rejections[:max_positions] == 1
    assert Ledger.open_trades("policy") == []
    # ...and the control took it anyway.
    assert [c] = Ledger.open_trades("flat_size")
    assert c.size == 1.0
    assert %{open_positions: 0} = RiskManager.get_stats()
  end

  test "a second bar on an open pair is ignored — no overlapping 4h holds" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    # The next bar on the grid, not a re-score of the same one (that is the test below).
    start_engine_seq(
      [
        [signal(symbol: "BTCUSDT", confidence: 0.95, ts: now)],
        [signal(symbol: "BTCUSDT", confidence: 0.95, ts: DateTime.add(now, 300, :second))]
      ],
      regime(0.05)
    )

    :ok = PolicyEngine.refresh()
    :ok = PolicyEngine.refresh()

    assert length(Ledger.open_trades("policy")) == 1
    assert PolicyEngine.status().skips[:position_open] >= 1
  end

  test "a bar re-scored on a later tick is never re-decided: the recorded score is the one that counts" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    # Tick 1 sees the bar at 0.50 (below the frozen cut) and records it. Tick 2 sees
    # the SAME bar_ts re-scored at 0.95 — the 2026-09-10 16:35 ZEC shape, where inference
    # re-scored the forming candle at a lower price and the re-score cleared the cut.
    start_engine_seq(
      [
        [signal(symbol: "BTCUSDT", confidence: 0.50, ts: now)],
        [signal(symbol: "BTCUSDT", confidence: 0.95, ts: now)]
      ],
      regime(0.05)
    )

    :ok = PolicyEngine.refresh()
    :ok = PolicyEngine.refresh()

    status = PolicyEngine.status()
    assert Ledger.open_trades("policy") == []
    assert status.decisions[:policy_opened] == nil
    assert status.skips[:below_coverage] == 1
    assert status.skips[:bar_already_recorded] == 1

    # The ledger holds the first score, and only one row for the bar.
    import Ecto.Query, only: [from: 2]
    assert [row] = Repo.all(from(b in FluxTrader.Trading.PolicyBar, where: b.pair == "BTCUSDT"))
    assert row.confidence == 0.50
    refute row.gated
  end

  test "the next bar on the grid is a new decision, even on a pair whose previous bar was re-scored" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    start_engine_seq(
      [
        [signal(symbol: "BTCUSDT", confidence: 0.50, ts: now)],
        [signal(symbol: "BTCUSDT", confidence: 0.95, ts: now)],
        [signal(symbol: "BTCUSDT", confidence: 0.95, ts: DateTime.add(now, 300, :second))]
      ],
      regime(0.05)
    )

    :ok = PolicyEngine.refresh()
    :ok = PolicyEngine.refresh()
    :ok = PolicyEngine.refresh()

    assert [trade] = Ledger.open_trades("policy")
    assert trade.confidence == 0.95
    assert PolicyEngine.status().decisions[:policy_opened] == 1
    import Ecto.Query, only: [from: 2]
    assert Repo.aggregate(from(b in FluxTrader.Trading.PolicyBar, where: b.pair == "BTCUSDT"), :count) == 2
  end

  test "the checkpoint-binding guard: a serve that still scores the forming candle trades nothing" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    # A different pair per case: the same (pair, bar_ts) would be `bar_already_recorded` on
    # the second engine, which is the other rule, not the guard.
    for {reported, pair} <- [{nil, "BTCUSDT"}, {false, "ETHUSDT"}] do
      start_engine(
        [signal(symbol: pair, confidence: 0.95)],
        regime(0.05),
        Policy.frozen_checkpoint_sha256(),
        Policy.candle_interval(),
        reported
      )

      :ok = PolicyEngine.refresh()

      status = PolicyEngine.status()
      refute status.checkpoint_bound
      assert status.served_closed_bars_only == reported
      assert status.skips[:forming_bar_unverified] == 1
      assert Ledger.open_trades("policy") == []
      # The bar is still recorded: the guard stops entries, not evidence.
      assert Repo.aggregate(FluxTrader.Trading.PolicyBar, :count) >= 1

      stop_supervised!(PolicyEngine)
    end
  end



  # Entry on the bar two back, `exit_after_ts` brought forward to the bar one back, so the
  # exit bar is in the past and can be served by a later tick. Returns the open trade.
  defp open_then_bring_the_hold_forward(exit_bar) do
    :ok = PolicyEngine.refresh()
    assert [trade] = Ledger.open_trades("policy")
    assert %{open_positions: 1} = RiskManager.get_stats()

    trade
    |> Ecto.Changeset.change(exit_after_ts: exit_bar)
    |> Repo.update!()

    trade
  end

  test "the hold expires on its exit BAR: the position closes at that bar's close, and the slot comes back" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)
    entry_bar = Policy.bar_ts(DateTime.add(now, -600, :second))
    exit_bar = DateTime.add(entry_bar, 300, :second)

    # Tick 1 serves the entry bar; tick 2 serves the exit bar 30 bps higher. (Re-entering on
    # the exit bar is what `backtest.py` does — it retires expired positions before
    # considering entries — but it would obscure what this test is checking.)
    start_engine_seq(
      [
        [signal(symbol: "BTCUSDT", confidence: 0.95, bar: entry_bar)],
        [signal(symbol: "BTCUSDT", confidence: 0.50, bar: exit_bar, price: 100_000.0 * 1.003)]
      ],
      regime(0.05)
    )

    trade = open_then_bring_the_hold_forward(exit_bar)
    assert trade.entry_ts == entry_bar

    :ok = PolicyEngine.refresh()

    assert Ledger.open_trades("policy") == []
    closed = Repo.get!(PaperTrade, trade.id)
    assert closed.status == "closed"
    # The exit price is the exit bar's close, not a mark read at the tick.
    assert closed.exit_price == 100_000.0 * 1.003
    # gross - cost x size, exactly as metrics.summarise books it.
    assert_in_delta closed.gross_bps, 30.0 * 5 / 3, 1.0e-3
    assert_in_delta closed.net_bps, 30.0 * 5 / 3 - 10.017 * 5 / 3, 1.0e-3
    # The slot went back to the risk manager and the P&L was booked against the daily limit.
    assert %{open_positions: 0} = RiskManager.get_stats()
    assert RiskManager.get_stats().daily_pnl > 0.0
    assert PolicyEngine.status().decisions[:closed] == 1
  end

  test "a due trade whose exit bar is not yet served stays open, and is counted" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)
    entry_bar = Policy.bar_ts(DateTime.add(now, -600, :second))
    exit_bar = DateTime.add(entry_bar, 300, :second)

    # Tick 2 still serves the ENTRY bar (inference has not reached the exit bar yet); the wall
    # clock is past `exit_after_ts`, which is not enough. Tick 3 serves the exit bar.
    start_engine_seq(
      [
        [signal(symbol: "BTCUSDT", confidence: 0.95, bar: entry_bar)],
        [signal(symbol: "BTCUSDT", confidence: 0.95, bar: entry_bar, price: 90_000.0)],
        [signal(symbol: "BTCUSDT", confidence: 0.50, bar: exit_bar, price: 101_000.0)]
      ],
      regime(0.05)
    )

    trade = open_then_bring_the_hold_forward(exit_bar)

    :ok = PolicyEngine.refresh()
    assert [_still_open] = Ledger.open_trades("policy")
    assert PolicyEngine.status().decisions[:close_deferred_bar_pending] == 1

    :ok = PolicyEngine.refresh()
    assert Ledger.open_trades("policy") == []
    assert Repo.get!(PaperTrade, trade.id).exit_price == 101_000.0
  end

  test "an exit bar that never comes: the close falls back to the mark after the grace, and says so" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)
    entry_bar = Policy.bar_ts(DateTime.add(now, -3600, :second))
    # The exit bar's open is more than the grace (900 s) ago and nobody serves it.
    exit_bar = DateTime.add(entry_bar, 300, :second)

    {:ok, box} = Agent.start_link(fn -> [signal(symbol: "BTCUSDT", confidence: 0.95, bar: entry_bar)] end)

    pid =
      start_supervised!(
        {PolicyEngine,
         [
           autotick: false,
           signals_fun: fn -> Agent.get_and_update(box, fn s -> {s, []} end) end,
           regime_fun: fn -> regime(0.05) end,
           checkpoint_fun: fn -> Policy.frozen_checkpoint_sha256() end,
           interval_fun: fn -> Policy.candle_interval() end,
           closed_bars_fun: fn -> true end
         ]}
      )

    trade = open_then_bring_the_hold_forward(exit_bar)

    # The mark, the way a live signal broadcast would set it.
    send(pid, {:signal, %{symbol: "BTCUSDT", price: 100_000.0 * 1.003}})
    :ok = PolicyEngine.refresh()

    assert Ledger.open_trades("policy") == []
    closed = Repo.get!(PaperTrade, trade.id)
    assert closed.exit_price == 100_000.0 * 1.003
    assert PolicyEngine.status().decisions[:closed_at_mark] == 1
    assert PolicyEngine.status().decisions[:closed] == nil
  end

  test "the row is keyed on the served bar, not on the wall clock at the poll" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)
    bar = Policy.bar_ts(DateTime.add(now, -900, :second))

    # Two polls a bar apart on the wall clock, the same served bar: one row, at the bar.
    tick1 = Map.put(signal(symbol: "BTCUSDT", confidence: 0.50, bar: bar), :timestamp, now)
    tick2 = Map.put(signal(symbol: "BTCUSDT", confidence: 0.95, bar: bar), :timestamp, DateTime.add(now, 300, :second))
    start_engine_seq([[tick1], [tick2]], regime(0.05))
    :ok = PolicyEngine.refresh()
    :ok = PolicyEngine.refresh()

    import Ecto.Query, only: [from: 2]
    assert [row] = Repo.all(from(b in FluxTrader.Trading.PolicyBar, where: b.pair == "BTCUSDT"))
    assert row.bar_ts == bar
    assert row.confidence == 0.50
    assert PolicyEngine.status().skips[:bar_already_recorded] == 1
  end

  test "a signal without a closed-bar stamp is not a bar: dropped and counted, never keyed on the clock" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    old_serve = signal(symbol: "BTCUSDT", confidence: 0.95) |> Map.delete(:bar_open_time)
    start_engine([old_serve], regime(0.05))
    :ok = PolicyEngine.refresh()

    assert Ledger.open_trades("policy") == []
    assert PolicyEngine.status().skips[:signal_unusable] == 1
    import Ecto.Query, only: [from: 2]
    assert Repo.aggregate(from(b in FluxTrader.Trading.PolicyBar, where: b.pair == "BTCUSDT"), :count) == 0
  end

  test "when the risk manager refuses, nothing is opened and the refusal is counted" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    Application.put_env(
      :fluxtrader,
      :trading,
      Keyword.put(Application.get_env(:fluxtrader, :trading), :max_positions, 0)
    )

    stop_supervised!(RiskManager)
    start_supervised!({RiskManager, []})

    start_engine([signal(symbol: "BTCUSDT", confidence: 0.95)], regime(0.05))
    :ok = PolicyEngine.refresh()

    assert Ledger.open_trades("policy") == []
    assert PolicyEngine.status().risk_rejections[:max_positions] == 1
  end

  test "a bar with no 240-minute head is dropped rather than run on another horizon" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    wrong_horizon = %{
      symbol: "BTCUSDT",
      price: 100_000.0,
      timestamp: DateTime.utc_now(),
      horizons: %{"60" => %{"direction" => "up", "confidence" => 0.99, "gated" => true}}
    }

    start_engine([wrong_horizon], regime(0.05))
    :ok = PolicyEngine.refresh()

    # Falling back to another head would be running a different, unscored rule.
    assert Ledger.open_trades("policy") == []

    assert Repo.aggregate(
             from(b in FluxTrader.Trading.PolicyBar, where: b.pair == "BTCUSDT"),
             :count
           ) == 0
  end

  test "the policy will not size on a cold regime" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)

    start_engine([signal(symbol: "BTCUSDT", confidence: 0.95)], nil)
    :ok = PolicyEngine.refresh()

    assert PolicyEngine.status().skips[:no_regime] == 1
    assert Ledger.open_trades("policy") == []
  end

  # ------------------------------------------------------------ M3_5 §4.4: the hold extension
  #
  # Built 2026-11-09 (BACKLOG E8 (c)), NOT in force: `hold_extension: true` here is what the
  # sixth start would run; the default is the fifth start's timer. The rule is the one
  # `forward.py:reading_extension` reconstructs as R5 — same side, confidence >= the explore
  # cut at the exit bar, at most two extensions — so the two are one rule (§4.4's parity).
  #
  # Entry 250 min ago, exit bar 5 min later, so an extended exit (exit bar + 240 min) is
  # already due at the third tick without touching the clock.

  defp extension_bars(now) do
    entry_bar = Policy.bar_ts(DateTime.add(now, -250 * 60, :second))
    exit_bar = DateTime.add(entry_bar, 300, :second)
    {entry_bar, exit_bar, DateTime.add(exit_bar, Policy.hold_minutes() * 60, :second)}
  end

  defp persisting_conf, do: Policy.explore_threshold() + 0.01

  test "§4.4 on: the exit bar persisting on the side above the explore cut extends the hold by one hold, on the A/B pair and not the explore arm" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)
    {entry_bar, exit_bar, ext_exit} = extension_bars(now)

    start_engine_seq(
      [
        [signal(symbol: "BTCUSDT", confidence: 0.95, bar: entry_bar)],
        [signal(symbol: "BTCUSDT", confidence: persisting_conf(), bar: exit_bar, price: 100_300.0)]
      ],
      regime(0.05),
      hold_extension: true
    )

    trade = open_then_bring_the_hold_forward(exit_bar)
    [flat] = Ledger.open_trades("flat_size")
    [explore] = Ledger.open_trades("explore_cov05")
    for t <- [flat, explore], do: t |> Ecto.Changeset.change(exit_after_ts: exit_bar) |> Repo.update!()

    :ok = PolicyEngine.refresh()

    # The policy and flat rows are still open, due one hold later, one extension each.
    for id <- [trade.id, flat.id] do
      row = Repo.get!(PaperTrade, id)
      assert row.status == "open"
      assert row.extensions == 1
      assert DateTime.compare(row.exit_after_ts, ext_exit) == :eq
    end

    # The explore arm closed on its timer at the exit bar's close, as today.
    assert Repo.get!(PaperTrade, explore.id).status == "closed"
    assert Repo.get!(PaperTrade, explore.id).exit_price == 100_300.0
    assert Repo.get!(PaperTrade, explore.id).extensions == 0

    # The slot is still held; the extension is counted by name.
    assert %{open_positions: 1} = RiskManager.get_stats()
    assert PolicyEngine.status().decisions[:hold_extended_1] == 2
    assert PolicyEngine.status().decisions[:closed] == 1
    assert PolicyEngine.status().rule == "cov0.02_hold240_ext2_rqnone_mcnone_SIZED"
    assert PolicyEngine.status().hold_extension.enabled == true
  end

  test "§4.4 on: the extended hold closes at ITS exit bar's close when the signal is gone, named ext1_timer" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)
    {entry_bar, exit_bar, ext_exit} = extension_bars(now)

    start_engine_seq(
      [
        [signal(symbol: "BTCUSDT", confidence: 0.95, bar: entry_bar)],
        [signal(symbol: "BTCUSDT", confidence: persisting_conf(), bar: exit_bar, price: 100_300.0)],
        [signal(symbol: "BTCUSDT", confidence: 0.50, bar: ext_exit, price: 100_500.0)]
      ],
      regime(0.05),
      hold_extension: true
    )

    trade = open_then_bring_the_hold_forward(exit_bar)
    :ok = PolicyEngine.refresh()
    assert Repo.get!(PaperTrade, trade.id).status == "open"

    :ok = PolicyEngine.refresh()
    closed = Repo.get!(PaperTrade, trade.id)
    assert closed.status == "closed"
    assert closed.exit_reason == "ext1_timer"
    assert closed.extensions == 1
    # Priced at the extended exit bar, booked as every timer close is: size x (raw - cost).
    assert closed.exit_price == 100_500.0
    assert_in_delta closed.gross_bps, 50.0 * 5 / 3, 1.0e-3
    assert_in_delta closed.net_bps, (50.0 - 10.017) * 5 / 3, 1.0e-3
    assert %{open_positions: 0} = RiskManager.get_stats()
  end

  test "§4.4 on: the third due is a close even when the signal persists — at most two extensions" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)
    {entry_bar, exit_bar, _} = extension_bars(now)

    start_engine_seq(
      [
        [signal(symbol: "BTCUSDT", confidence: 0.95, bar: entry_bar)],
        [signal(symbol: "BTCUSDT", confidence: 0.99, bar: exit_bar, price: 100_300.0)]
      ],
      regime(0.05),
      hold_extension: true
    )

    trade = open_then_bring_the_hold_forward(exit_bar)
    trade |> Ecto.Changeset.change(extensions: Policy.hold_extension_max()) |> Repo.update!()

    :ok = PolicyEngine.refresh()
    closed = Repo.get!(PaperTrade, trade.id)
    assert closed.status == "closed"
    assert closed.exit_reason == "ext2_timer"
    assert closed.exit_price == 100_300.0
    assert PolicyEngine.status().decisions[:hold_extended_3] == nil
  end

  test "§4.4 on: a later bar than the exit bar closes — a missing exit bar is never a wait or an extension" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)
    {entry_bar, exit_bar, _} = extension_bars(now)
    later_bar = DateTime.add(exit_bar, 300, :second)

    start_engine_seq(
      [
        [signal(symbol: "BTCUSDT", confidence: 0.95, bar: entry_bar)],
        [signal(symbol: "BTCUSDT", confidence: 0.99, bar: later_bar, price: 100_300.0)]
      ],
      regime(0.05),
      hold_extension: true
    )

    trade = open_then_bring_the_hold_forward(exit_bar)
    :ok = PolicyEngine.refresh()
    closed = Repo.get!(PaperTrade, trade.id)
    assert closed.status == "closed"
    assert closed.extensions == 0
    assert closed.exit_reason == "timer"
    assert closed.exit_price == 100_300.0
  end

  test "§4.4 off (the default, the fifth start): a persisting exit bar closes on the timer and the rule's name says so" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)
    {entry_bar, exit_bar, _} = extension_bars(now)

    start_engine_seq(
      [
        [signal(symbol: "BTCUSDT", confidence: 0.95, bar: entry_bar)],
        [signal(symbol: "BTCUSDT", confidence: 0.99, bar: exit_bar, price: 100_300.0)]
      ],
      regime(0.05)
    )

    trade = open_then_bring_the_hold_forward(exit_bar)
    :ok = PolicyEngine.refresh()
    closed = Repo.get!(PaperTrade, trade.id)
    assert closed.status == "closed"
    assert closed.extensions == 0
    assert closed.exit_reason == "timer"
    assert PolicyEngine.status().rule == "cov0.02_hold240_rqnone_mcnone_SIZED"
    assert PolicyEngine.status().hold_extension.enabled == false
    assert PolicyEngine.status().decisions[:hold_extended_1] == nil
  end

  # ------------------------------------------------------------ M3_5 §4.6: the hour filter
  #
  # Built 2026-11-09 (BACKLOG E9), NOT in force: `hour_filter: true` is the sixth start's
  # entry rule. The bar's hour is its own (`bar_ts`), so the test picks the most recent past
  # bar whose hour is in / out of the set rather than depending on the wall clock.

  defp recent_bar_with_hour(now, pred) do
    Enum.find_value(1..48, fn k ->
      ts = Policy.bar_ts(DateTime.add(now, -k * 3600, :second))
      if pred.(ts.hour), do: ts
    end)
  end

  test "§4.6 on: a top-2% bar at an excluded hour is skipped as :hour_excluded on the A/B pair and taken by the explore arm" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)
    bar = recent_bar_with_hour(now, &(&1 not in Policy.entry_hours()))

    start_engine_seq([[signal(symbol: "BTCUSDT", confidence: 0.95, bar: bar)]], regime(0.05), hour_filter: true)
    :ok = PolicyEngine.refresh()

    assert Ledger.open_trades("policy") == []
    assert Ledger.open_trades("flat_size") == []
    assert [_explore] = Ledger.open_trades("explore_cov05")
    assert PolicyEngine.status().skips[:hour_excluded] == 1
    assert %{open_positions: 0} = RiskManager.get_stats()
    assert PolicyEngine.status().rule == "cov0.02_hold240_rqnone_mcnone_SIZED_hours16"
    assert PolicyEngine.status().hour_filter.enabled == true
  end

  test "§4.6 on: the same bar at an in-set hour trades on both arms as today" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)
    bar = recent_bar_with_hour(now, &(&1 in Policy.entry_hours()))

    start_engine_seq([[signal(symbol: "BTCUSDT", confidence: 0.95, bar: bar)]], regime(0.05), hour_filter: true)
    :ok = PolicyEngine.refresh()

    assert [_] = Ledger.open_trades("policy")
    assert [_] = Ledger.open_trades("flat_size")
    assert PolicyEngine.status().skips[:hour_excluded] == nil
  end

  test "§4.6 off (the default): an excluded-hour bar trades, and the rule's name has no hours" do
    now = DateTime.utc_now()
    fill_the_diagnostic_window(now)
    bar = recent_bar_with_hour(now, &(&1 not in Policy.entry_hours()))

    start_engine_seq([[signal(symbol: "BTCUSDT", confidence: 0.95, bar: bar)]], regime(0.05))
    :ok = PolicyEngine.refresh()

    assert [_] = Ledger.open_trades("policy")
    assert PolicyEngine.status().skips[:hour_excluded] == nil
    assert PolicyEngine.status().rule == "cov0.02_hold240_rqnone_mcnone_SIZED"
    assert PolicyEngine.status().hour_filter.enabled == false
  end

  # ------------------------------------------------------------ M3_5 §4.9: the pair filter
  #
  # Built 2026-12-04 (BACKLOG E13), NOT in force: `pair_filter: true` is deployed only after
  # R6 passes at the sixth start's reading #4, on Vadim's word.

  test "§4.9 on: a top-2% BTC bar is skipped as :pair_excluded on the A/B pair and the pilot's source, and taken by the explore arm" do
    fill_the_diagnostic_window(DateTime.utc_now())

    start_engine_seq([[signal(symbol: "BTCUSDT", confidence: 0.95), signal(symbol: "ETHUSDT", confidence: 0.95)]], regime(0.05),
      pair_filter: true
    )

    :ok = PolicyEngine.refresh()

    assert Ledger.open_trades("policy") == []
    assert Ledger.open_trades("flat_size") == []
    assert Ledger.open_trades("live") == []
    assert length(Ledger.open_trades("explore_cov05")) == 2
    assert PolicyEngine.status().skips[:pair_excluded] == 2
    assert %{open_positions: 0} = RiskManager.get_stats()
    assert PolicyEngine.status().rule == "cov0.02_hold240_rqnone_mcnone_SIZED_excl2"
    assert PolicyEngine.status().pair_filter == %{enabled: true, excluded: ["BTCUSDT", "ETHUSDT"], arms: ["policy", "flat_size"]}
  end

  test "§4.9 on: the same bar on another pair trades on both arms as today" do
    fill_the_diagnostic_window(DateTime.utc_now())
    start_engine_seq([[signal(symbol: "SOLUSDT", confidence: 0.95)]], regime(0.05), pair_filter: true)
    :ok = PolicyEngine.refresh()

    assert [_] = Ledger.open_trades("policy")
    assert [_] = Ledger.open_trades("flat_size")
    assert PolicyEngine.status().skips[:pair_excluded] == nil
  end

  test "§4.9 off (the default): a BTC bar trades, and the rule's name has no exclusion" do
    fill_the_diagnostic_window(DateTime.utc_now())
    start_engine_seq([[signal(symbol: "BTCUSDT", confidence: 0.95)]], regime(0.05))
    :ok = PolicyEngine.refresh()

    assert [_] = Ledger.open_trades("policy")
    assert PolicyEngine.status().skips[:pair_excluded] == nil
    assert PolicyEngine.status().rule == "cov0.02_hold240_rqnone_mcnone_SIZED"
    assert PolicyEngine.status().pair_filter.enabled == false
  end
end
