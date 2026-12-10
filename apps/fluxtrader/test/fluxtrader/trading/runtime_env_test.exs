defmodule FluxTrader.Trading.RuntimeEnvTest do
  @moduledoc """
  `config/runtime.exs` read the way the VM reads it: under MIX_ENV=dev.

  The sixth start's first deploy (2026-12-10 19:25 UTC) set `MAX_DAILY_LOSS_PCT=off` in the
  VM's `.env` and came up with `risk.daily_loss_limit: -50.0`: the switch (M3_5 §4.7, built
  2026-11-09) was read inside the `:prod` block only, and `RiskManager`'s own test passed
  `max_daily_loss_pct: nil` directly, so nothing exercised the path from the variable to the
  config in the environment that is actually deployed. This module is that path.

  Synchronous: it sets a process-wide environment variable.
  """
  use ExUnit.Case, async: false

  @runtime Path.expand("../../../../../config/runtime.exs", __DIR__)
  @var "MAX_DAILY_LOSS_PCT"

  defp read(value, env) do
    old = System.get_env(@var)
    if value, do: System.put_env(@var, value), else: System.delete_env(@var)

    try do
      Config.Reader.read!(@runtime, env: env)
    after
      if old, do: System.put_env(@var, old), else: System.delete_env(@var)
    end
  end

  defp trading(cfg), do: cfg |> Keyword.get(:fluxtrader, []) |> Keyword.get(:trading)

  test "MAX_DAILY_LOSS_PCT=off reaches the dev environment the VM runs, as nil" do
    cfg = read("off", :dev)
    assert Keyword.fetch!(trading(cfg), :max_daily_loss_pct) == nil

    # ...and survives the merge over config.exs's 0.05 without touching its neighbours
    base = [fluxtrader: [trading: [max_positions: 12, max_daily_loss_pct: 0.05]]]
    merged = Config.Reader.merge(base, cfg)
    assert Keyword.fetch!(merged[:fluxtrader][:trading], :max_daily_loss_pct) == nil
    assert merged[:fluxtrader][:trading][:max_positions] == 12
  end

  test "a number is the limit, in dev as in prod" do
    assert Keyword.fetch!(trading(read("0.07", :dev)), :max_daily_loss_pct) == 0.07
  end

  test "unset leaves config.exs's limit alone in dev" do
    # (the dev block sets other :trading keys, e.g. the mode — only this key must be absent)
    refute Keyword.has_key?(trading(read(nil, :dev)) || [], :max_daily_loss_pct)
    refute Keyword.has_key?(trading(read("", :dev)) || [], :max_daily_loss_pct)
  end

  test "what config.exs ships is still the fifth start's 5 %" do
    assert Application.get_env(:fluxtrader, :trading)[:max_daily_loss_pct] == 0.05
  end
end
